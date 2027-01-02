"""Intent parser — the first node of the LangGraph.

Keywords first (fast), then a small local transformer that compares meanings (``understanding``), and Gemini
only when neither can tell what is asked.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from typing import Any

from app.agent import audience, checks, guard, indic, rewrite
from app.agent.prompts import INTENT_PROMPT
from app.agent.state import AgentState
from app.agent import emergency, places
from app.agent.translations import translate
from app.agent.understanding import ANSWERS, answer_text, understand
from ml_engine.cities import ALIASES, city_bbox, list_cities
from ml_engine.env import offline

log = logging.getLogger("agent.parser")

IST = timezone(timedelta(hours=5, minutes=30))  # "today" is the day in India; until 05:30 the UTC day is still yesterday

# ── Well-known Indian city bounding boxes ────────────────────────────────────
CITY_BBOXES: dict[str, dict[str, Any]] = {
    "mumbai":    {"bbox": "72.77,18.88,73.12,19.32", "lat": 19.076, "lon": 72.8777},
    "shivaji park": {"bbox": "72.825,19.015,72.850,19.038", "lat": 19.0269, "lon": 72.8378},
    "dadar":        {"bbox": "72.825,19.015,72.850,19.038", "lat": 19.0269, "lon": 72.8378},
    "delhi":     {"bbox": "76.84,28.40,77.35,28.88", "lat": 28.6139, "lon": 77.2090},
    "bangalore": {"bbox": "77.46,12.83,77.78,13.14", "lat": 12.9716, "lon": 77.5946},
    "bengaluru": {"bbox": "77.46,12.83,77.78,13.14", "lat": 12.9716, "lon": 77.5946},
    "chennai":   {"bbox": "80.15,12.90,80.32,13.22", "lat": 13.0827, "lon": 80.2707},
    "hyderabad": {"bbox": "78.30,17.30,78.60,17.55", "lat": 17.3850, "lon": 78.4867},
    "kolkata":   {"bbox": "88.25,22.45,88.48,22.65", "lat": 22.5726, "lon": 88.3639},
    "pune":      {"bbox": "73.75,18.43,73.99,18.63", "lat": 18.5204, "lon": 73.8567},
    "ahmedabad": {"bbox": "72.50,22.95,72.70,23.12", "lat": 23.0225, "lon": 72.5714},
    "jaipur":    {"bbox": "75.70,26.80,75.92,27.00", "lat": 26.9124, "lon": 75.7873},
    "lucknow":   {"bbox": "80.85,26.77,81.05,26.95", "lat": 26.8467, "lon": 80.9462},
    "nagpur":    {"bbox": "79.00,21.08,79.18,21.22", "lat": 21.1458, "lon": 79.0882},
    "surat":     {"bbox": "72.75,21.12,72.92,21.25", "lat": 21.1702, "lon": 72.8311},
    "thane":     {"bbox": "72.94,19.14,73.08,19.30", "lat": 19.2183, "lon": 72.9781},
    "patna":     {"bbox": "85.07,25.57,85.25,25.67", "lat": 25.6093, "lon": 85.1376},
    "bhopal":    {"bbox": "77.30,23.17,77.50,23.32", "lat": 23.2599, "lon": 77.4126},
    "chandigarh":{"bbox": "76.72,30.68,76.82,30.78", "lat": 30.7333, "lon": 76.7794},
    "indore":    {"bbox": "75.80,22.65,75.95,22.78", "lat": 22.7196, "lon": 75.8577},
    "varanasi":  {"bbox": "82.95,25.27,83.05,25.37", "lat": 25.3176, "lon": 82.9739},
}

# ── Intent keyword mapping ───────────────────────────────────────────────────
INTENT_KEYWORDS: dict[str, list[str]] = {
    "downscale":  ["downscale", "downscaling", "map", "no2 map", "no₂ map", "satellite", "heatmap", "air quality map"],
    "forecast":   ["forecast", "predict", "prediction", "future", "trend", "upcoming", "next hour", "next day"],
    "report":     ["report", "pdf", "generate report", "analysis report", "document"],
    "hotspot":    ["hotspot", "source", "pinpoint", "attribution", "pollution source", "factory", "industrial"],
    "analysis":   ["analysis", "analyse", "analyze", "compare", "standard", "naaqs", "who standard",
                   "what if", "what-if", "simulat", "scenario"],
    "greeting":   ["hello", "hi", "hey", "good morning", "good afternoon", "good evening", "namaste"],
    "help":       ["help", "what can you do", "capabilities", "features", "how to use"],
}

# Intents answered directly, without a location, date or tool
CONVERSATIONAL = ("greeting", "help", "general_question", "knowledge", "off_topic")
MIN_FAQ_SCORE = 0.55  # a general question must be this clear to win over a keyword such as "forecast"

# ── Duration parsing ─────────────────────────────────────────────────────────
HOUR_PATTERN = re.compile(
    r"(?:for\s+)?(\d+)\s*(?:hours?|hrs?|h)\b", re.IGNORECASE
)
DAY_PATTERN = re.compile(
    r"(?:for\s+)?(\d+)\s*(?:days?|d)\b", re.IGNORECASE
)


def _detect_city(text: str) -> dict[str, Any] | None:
    """The first of our cities named in the text, as a whole word; else a Mumbai neighbourhood; else any city with a
    CPCB station. In that order: "Pali Hill, Mumbai" is not Pali and "Worli ... ho gaya" (has become) is not Gaya."""
    # shortcut: "gaya" in small letters is read as the Hindi word; the city needs its capital letter
    found = [re.sub(r"\s+", " ", m.group().lower()) for m in _city_pattern().finditer(text) if m.group() != "gaya"]
    name = next((n for n in found if n in CITY_BBOXES), None)
    if not name and (named := places.find(text)):
        return places.area(named[0])
    if not name and not found:
        return None
    name = name or found[0]
    if name in CITY_BBOXES:
        return {"location": name.title(), **CITY_BBOXES[name]}
    west, south, east, north = city_bbox(name)
    return {"location": name.title(), "bbox": ",".join(f"{v:.3f}" for v in (west, south, east, north)),
            "lat": round((south + north) / 2, 4), "lon": round((west + east) / 2, 4)}


@lru_cache(maxsize=1)
def _city_pattern() -> re.Pattern:
    names = {*CITY_BBOXES, *list_cities(), *ALIASES}
    # longest first: "Navi Mumbai" is not Mumbai
    return re.compile(r"\b(?:" + "|".join(re.escape(n).replace(r"\ ", r"\s+") for n in sorted(names, key=len, reverse=True))
                      + r")\b", re.IGNORECASE)


ACTION_TASKS = ("downscale", "forecast", "hotspot", "analysis", "report")


def _keyword_scores(text: str) -> dict[str, int]:
    lower = text.lower()
    scores: dict[str, int] = {}
    for intent, keywords in INTENT_KEYWORDS.items():
        for kw in keywords:
            if re.search(rf"\b{re.escape(kw)}" + (r"\b" if intent == "greeting" else ""), lower):  # not "hi" in "delhi"
                scores[intent] = scores.get(intent, 0) + 1
    return scores


def _detect_intent(text: str) -> str:
    """Keyword-based intent detection — fast path."""
    scores = _keyword_scores(text)
    if not scores:
        return "general_question"

    # Action tasks take priority over conversational intents
    action_tasks = [t for t in ACTION_TASKS if t in scores]
    if set(action_tasks) == {"hotspot", "analysis"}:  # "what if we shut industrial plants": the analysis lists hotspots
        return "analysis"
    if set(action_tasks) == {"hotspot", "report"}:  # "a report on the sources of pollution": the report lists hotspots
        return "report"
    if len(action_tasks) > 1:
        return "multi_task"
    if len(action_tasks) == 1:
        return action_tasks[0]

    # Non-action conversational intents
    if "help" in scores:
        return "help"
    if "greeting" in scores and len(text.split()) <= 4:  # not "hey, can you tell me..."
        return "greeting"

    return "general_question"


_NUMBERS = {w: i for i, w in enumerate("one two three four five six seven eight nine ten eleven twelve".split(), 1)}


def _detect_hours(text: str) -> int | None:
    m = HOUR_PATTERN.search(text)
    if m:
        return int(m.group(1))
    m = DAY_PATTERN.search(text)
    if m:
        return int(m.group(1)) * 24
    # Natural language shortcuts
    lower = text.lower()
    if m := re.search(rf"\b({'|'.join(_NUMBERS)})\s+(hour|day)s?\b", lower):
        return _NUMBERS[m[1]] * (24 if m[2] == "day" else 1)
    if "half day" in lower or "half a day" in lower:
        return 12
    if "one day" in lower or "24 hour" in lower or "a day" in lower:
        return 24
    return None


_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_MONTH = (r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|"
          r"nov(?:ember)?|dec(?:ember)?)\b\.?")
_NAMED_DATES = (  # "23 nov 2025", "23rd of November", "Nov 23, 2025"
    re.compile(rf"\b(?P<d>\d{{1,2}})(?:st|nd|rd|th)?[\s-]*(?:of\s+)?(?P<m>{_MONTH})(?:[\s,'-]*(?P<y>\d{{4}}))?", re.IGNORECASE),
    re.compile(rf"\b(?P<m>{_MONTH})\s*(?P<d>\d{{1,2}})(?:st|nd|rd|th)?\b(?:[\s,'-]*(?P<y>\d{{4}}))?", re.IGNORECASE),
)


def _named_date(text: str) -> str | None:
    """A date with the month in words; without a year, the latest one that is not more than a week ahead."""
    for pattern in _NAMED_DATES:
        if m := pattern.search(text):
            today = datetime.now(IST).date()
            month, day = _MONTHS.index(m["m"][:3].lower()) + 1, int(m["d"])
            for year in [int(m["y"])] if m["y"] else [today.year + 1, today.year, today.year - 1]:
                try:
                    found = date(year, month, day)
                except ValueError:  # 31 November, or 29 February in another year
                    continue
                if m["y"] or found <= today + timedelta(days=7):
                    return found.isoformat()
    return None


def impossible_date(text: str) -> bool:
    """A date that no calendar has: "31 February", "31/11/2025"."""
    text = indic.to_english(text)
    if iso := re.search(r"\b\d{1,2}[/.-]\d{1,2}[/.-]\d{4}\b|\b\d{4}-\d{2}-\d{2}\b", text) and _detect_date(text):
        try:
            date.fromisoformat(iso)
        except ValueError:
            return True
    m = next((m for p in _NAMED_DATES if (m := p.search(text))), None)
    return bool(m) and not 1 <= int(m["d"]) <= (29 if m["m"][:3].lower() == "feb" else 30 if m["m"][:3].lower() in ("apr", "jun", "sep", "nov") else 31)


def _detect_date(text: str) -> str | None:
    text = indic.to_english(text)
    # ISO date YYYY-MM-DD
    m = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", text)
    if m:
        return m.group(1)
    # DD/MM/YYYY or DD-MM-YYYY
    m = re.search(r"\b(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})\b", text)
    if m:
        p1, p2, yr = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if p1 > 12:  # Day first (e.g. 25/11/2025)
            return f"{yr:04d}-{p2:02d}-{p1:02d}"
        # Standard Indian date format DD/MM/YYYY
        return f"{yr:04d}-{p2:02d}-{p1:02d}"
    if m := re.search(r"\b(\d{1,2})[/.-](\d{1,2})[/.-](\d{2})\b", text):  # 23/11/25
        return f"20{m[3]}-{int(m[2]):02d}-{int(m[1]):02d}"
    if named := _named_date(text):
        return named
    lower = text.lower()
    today = datetime.now(IST)
    if "day after tomorrow" in lower:
        return (today + timedelta(days=2)).strftime("%Y-%m-%d")
    if "day before yesterday" in lower:
        return (today - timedelta(days=2)).strftime("%Y-%m-%d")
    if "today" in lower:
        return today.strftime("%Y-%m-%d")
    if "yesterday" in lower:
        return (today - timedelta(days=1)).strftime("%Y-%m-%d")
    if "tomorrow" in lower:
        return (today + timedelta(days=1)).strftime("%Y-%m-%d")
    return None


_NEXT_DAYS = re.compile(r"(?:next|coming|अगले|पुढील|पुढचे|पुढच्या) (?:(\d{1,2}) (?:days?|दिन|दिवस)|week|हफ़्ते|हफ्ते|सप्ताह|आठवड)", re.IGNORECASE)


def asked_until(text: str) -> str | None:
    """The last day a forecast question is about: "tomorrow", a date, "next 3 days", "next week"."""
    if m := _NEXT_DAYS.search(indic.to_english(text)):
        return (datetime.now(IST) + timedelta(days=int(m[1] or 7))).strftime("%Y-%m-%d")
    return _detect_date(text)


_POLLUTANTS = {"pm25": r"(?i:pm|पीएम)[ ._]*2[. ]?5", "pm10": r"(?i:pm|पीएम)[ ._]*10\b", "so2": r"(?i:\bso[2₂]|sul(ph|f)ur|सल्फर)",
               "o3": r"(?i:\bo[3₃]\b|\bozone|ओज़ोन|ओज़ोन|ओझोन)", "co": r"\bCO\b|(?i:carbon monoxide|कार्बन मोनो)"}


def detect_pollutant(text: str) -> str:
    """The pollutant a question names; NO2, which all maps and analyses are about, when it names none."""
    text = indic.to_english(text)
    if re.search(r"(?i:\bno[2₂]|nitrogen)", text):
        return "no2"
    return next((key for key, words in _POLLUTANTS.items() if re.search(words, text)), "no2")


_DRONE = re.compile(r"\b(?:drones?|uavs?)\b|ड्रोन", re.IGNORECASE)


def asks_for_drone(text: str) -> bool:
    return bool(_DRONE.search(text)) and not text.startswith("Request Form Submission")


# "where do we need a drone": a search of the city, not of the neighbourhood the chat was about before; "where in this area" stays there
_SEARCH = re.compile(r"\bwhere\b|\bwhich (?:place|area|site|location|part|neighbou?rhood)|\b(?:find|any|list|show)\b.{0,20}\b(?:places?|areas?|sites?|locations?)\b|कहाँ|कहां|कुठे|कोठे",
                     re.IGNORECASE)
_HERE = re.compile(r"\b(?:here|there|(?:this|that|same) (?:place|area|site|location|neighbou?rhood))\b|यहाँ|यहां|वहाँ|इथे|येथे|तिथे", re.IGNORECASE)


_SHARES = re.compile(r"\bcontribut(?:e|es|ion|ions|ing)\b|\bhow much (?:of the |air )*(?:no2|pollution)\b.{0,20}\b(?:from|by|due to)\b|(?:ट्रैफिक|यातायात|वाहन\w*|गाड़ियों|उद्योग\w*) से कितना|(?:वाहतुकीमुळे|वाहनांमुळे|उद्योगांमुळे) किती|\bshare of\b|\bsources? of (?:the |air )*(?:no2|no₂|nox|pollution)|योगदान|हिस्सा कितना|कितना हिस्सा|वाटा किती|किती वाटा|(?:प्रदूषण|no2).{0,12}(?:स्रोत|स्त्रोत)",
                     re.IGNORECASE)


_CASE = re.compile(r"\bcase (?:banao|bana do|banva|tayar kar\w*)\b|\bcase[ -]?files?\b|\b(?:build|make|prepare|open|create)\b.{0,20}\bcase\b|केस\s*(?:फ़ाइल|फाइल|फाईल|बना|तैयार|तयार)", re.IGNORECASE)
_CHECK_FIRST = re.compile(r"\b(?:where|what|which (?:places?|sites?|spots?|sources?|areas?))\b.{0,60}\b(?:check|inspect|look|investigate|go|visit|start)\b.{0,60}\b(?:first|1st)\b"
                          r"|\b(?:where|which (?:places?|sites?|spots?))\b.{0,40}\b(?:send|inspect\w*)\b"
                          r"|\b(?:pehle|pahle|aadhi|adhi)\b.{0,20}\b(?:kahan|kaha|kidhar|kuthe)\b|\b(?:kahan|kaha|kidhar|kuthe)\b.{0,20}\b(?:pehle|pahle|aadhi|adhi)\b"
                          r"|(?:पहले|आधी|प्रथम).{0,15}(?:कहाँ|कहां|कुठे)|(?:कहाँ|कहां|कुठे).{0,15}(?:पहले|आधी|प्रथम)", re.IGNORECASE)
WHICH_PLACE = {
    "en": "A case file is about **one neighbourhood**. Which one? I know: {places}.\n\nFor example: *\"Build a case for Andheri East on 23 Nov 2025\"*",
    "hi": "केस फ़ाइल **एक इलाके** के लिए होती है। कौन सा? मैं ये जानता हूँ: {places}।",
    "mr": "केस फाइल **एका भागासाठी** असते. कोणता? मला हे माहीत आहेत: {places}.",
}


def asks_for_case(text: str) -> bool:
    return bool(_CASE.search(text))


def asks_where_first(query: str, parsed: dict[str, Any], named: list[str], state: AgentState) -> bool:
    """"Where should I check first near Worli": for one neighbourhood, named now or before, the case file lists the places."""
    before = "location" not in parsed and state.get("location") in places.PLACES
    return bool(_CHECK_FIRST.search(query)) and (len(named) == 1 or (not named and before)) and "forecast_hours" not in parsed \
        and detect_pollutant(query) == "no2" and not (asks_for_drone(query) or _HEALTH.search(query) or _NOW.search(query))


def asks_for_shares(text: str) -> bool:
    """"How much does traffic contribute": NO2 only, the one gas with a published split for Mumbai here."""
    return bool(_SHARES.search(text)) and detect_pollutant(text) == "no2" and not text.startswith("Request Form Submission")


def _detect_language(text: str) -> str:
    lower = text.lower()
    if any(w in lower for w in ("hindi", "हिन्दी", "हिंदी")):
        return "hi"
    if any(w in lower for w in ("marathi", "मराठी")):
        return "mr"
    if "in english" in lower:
        return "en"
    return indic.language(text)


def rule_based_parse(user_message: str, history: list[dict[str, str]] | None = None) -> dict[str, Any]:
    """Fast, deterministic extraction — no LLM call."""
    language = _detect_language(user_message)
    user_message = indic.to_english(user_message)
    result: dict[str, Any] = {"intent": _detect_intent(user_message), "language": language}
    if result["intent"] == "multi_task":  # "map and report": both have to run
        scores = _keyword_scores(user_message)
        result["tasks"] = [t for t in ACTION_TASKS if t in scores]

    city = _detect_city(user_message)
    if city:
        result["location"] = city["location"]
        result["bbox"] = city["bbox"]
        result["lat"] = city["lat"]
        result["lon"] = city["lon"]
        result["region_name"] = city["location"]

    hours = _detect_hours(user_message)
    if hours:
        result["forecast_hours"] = hours

    date = _detect_date(user_message)
    if date:
        result["observation_date"] = date
        result["end_date"] = date

    return result


async def gemini_parse(user_message: str, history: list[dict[str, str]] | None = None) -> dict[str, Any]:
    """Fallback: call Gemini to extract structured params from ambiguous input."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    from app.core.config import settings

    if offline() or not settings.GEMINI_API_KEY:  # inside the chat's guard: the question stays on this server
        log.warning("No GEMINI_API_KEY — returning rule-based parse only")
        return rule_based_parse(user_message, history)

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.8-flash",
        google_api_key=settings.GEMINI_API_KEY,
        temperature=0,
    )

    prompt_text = INTENT_PROMPT.format(
        user_message=user_message,
        history=json.dumps(history or [], ensure_ascii=False),
    )

    try:
        resp = await llm.ainvoke(prompt_text)
        raw = resp.content if hasattr(resp, "content") else str(resp)
        if isinstance(raw, list):
            content = "".join(
                item.get("text", "") if isinstance(item, dict) else getattr(item, "text", str(item))
                for item in raw
            )
        else:
            content = str(raw)
        # Strip markdown code fences if present
        content = re.sub(r"```json\s*", "", content)
        content = re.sub(r"```\s*$", "", content)
        parsed = json.loads(content.strip())
        return {k: v for k, v in parsed.items() if v is not None}
    except Exception as exc:  # noqa: BLE001
        log.error("Gemini parse failed: %s — falling back to rules", exc)
        return rule_based_parse(user_message, history)


def _without_details(text: str) -> str:
    """The question with cities as "the city" and without dates, so that only what is asked remains."""
    text = indic.to_english(text)
    text = re.sub(r"\b(\d{4}-\d{2}-\d{2}|\d{1,2}[/.-]\d{1,2}[/.-]\d{4})\b", " ", text)
    for pattern in _NAMED_DATES:
        text = pattern.sub(" ", text)
    text = _city_pattern().sub("the city", text)
    names = "|".join(sorted((re.escape(p) for p in places.PLACES), key=len, reverse=True))
    text = re.sub(rf"\b({names})\b", "the city", text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", re.sub(r"\babt\b", "about", text, flags=re.IGNORECASE)).strip(" ,.")


# "what about Delhi?", "use 5 Nov": only a new place or date, for the same task as before
_SAME_TASK = re.compile(r"^(?:(?:what|how|about|use|try|and|or|for|on|in|at|the|city|date|now|same|please|ok|instead|then|"
                        r"also|with|do|it|is|today|yesterday|tomorrow|hindi|marathi|english|और|का|की|के|में|को|क्या|लिए|आणि|काय|साठी|मध्ये)"
                        r"(?![\w\u0900-\u097F])[\s,.?!।]*)*$", re.IGNORECASE)


_OFTEN, _OVER = r"(?:most often|how often|how many days|(?:the )?most days|most frequently)", r"(?:limit|above|over|exceed\w*|cross\w*|breach\w*|80)"
_HOW_OFTEN = re.compile(rf"\b{_OFTEN}\b.*\b{_OVER}\b|\b{_OVER}\b.*\b{_OFTEN}\b", re.IGNORECASE)
_WHAT_IF = re.compile(r"\d ?(?:%|प्रतिशत|टक्के).{0,12}(?:कम|घट|बढ़|वाढ)|\b(?:cut|increas\w*|rais\w*|down|up|reduc\w*|lower\w*|less|fewer|drop\w*|shut\w*|clos\w*|ban\w*)\b.*\d ?(?:%|percent)|\d ?(?:%|percent) (?:less|fewer|cut|reduction|drop)", re.IGNORECASE)
_POLICY = re.compile(r"\b(?:ban(?:ned|ning)?|restrict\w*|trucks?|odd.even|low.emission|no.entry)\b", re.IGNORECASE)
_LASTING = re.compile(r"\b(?:dirt\w*|clean\w*|two years|clear days|regularly|usually|always)\b", re.IGNORECASE)
_OTHER_POLLUTANT = re.compile(r"\b(?:pm ?2\.?5|pm ?10|ozone|o3|so2|co)\b", re.IGNORECASE)
ONLY_NO2 = {
    "en": "You asked about **{p}**. I have this answer for **NO₂ only**:\n\n",
    "hi": "आपने **{p}** के बारे में पूछा। यह जवाब मेरे पास **केवल NO₂** के लिए है:\n\n",
    "mr": "तुम्ही **{p}** बद्दल विचारले. हे उत्तर माझ्याकडे **फक्त NO₂ साठी** आहे:\n\n",
}
ONE_DAY = {
    "en": "I answer for **one day at a time**, and your question names more than one. Ask for one of them, for example *\"Mumbai on 23 Nov 2025\"*.\n\nFor all days together, ask *\"which stations are most often above the limit\"* or open `/accuracy`.",
    "hi": "मैं **एक बार में एक दिन** का जवाब देता हूँ, और आपके सवाल में एक से ज़्यादा तारीख़ें हैं। कृपया एक तारीख़ चुनें। सभी दिनों के लिए `/accuracy` खोलें।",
    "mr": "मी **एका वेळी एका दिवसाचे** उत्तर देतो, आणि तुमच्या प्रश्नात एकापेक्षा जास्त तारखा आहेत. कृपया एक तारीख निवडा. सर्व दिवसांसाठी `/accuracy` उघडा.",
}


ONLY_MUMBAI = {
    "en": "I can answer this for **Mumbai only**; I have no such data for {city}. For the hours ahead in Delhi, ask *\"NO2 forecast for Delhi\"*.",
    "hi": "यह जवाब मेरे पास **केवल मुंबई** के लिए है; {city} के लिए ऐसा डेटा नहीं है।",
    "mr": "हे उत्तर माझ्याकडे **फक्त मुंबईसाठी** आहे; {city} साठी असा डेटा नाही.",
}
MUMBAI_ANSWERS = ("faq:rank", "faq:priority", "faq:wards", "faq:measures", "faq:years", "faq:exposed")  # their figures are Mumbai's
IN_MUMBAI = ("Mumbai", "Dadar", "Shivaji Park", *places.PLACES)


NO_SUCH_DAY = {
    "en": "That date does not exist in the calendar. Which day do you mean? I have maps for Mumbai from 1 November to 31 December 2025 and from 1 November to 20 December 2026.",
    "hi": "यह तारीख़ कैलेंडर में नहीं है। आप कौन सा दिन पूछना चाहते हैं? मुंबई के नक्शे 1 नवंबर से 31 दिसंबर 2025 और 1 नवंबर से 20 दिसंबर 2026 तक के हैं।",
    "mr": "ही तारीख कॅलेंडरमध्ये नाही. तुम्हाला कोणता दिवस हवा आहे? मुंबईचे नकाशे 1 नोव्हेंबर ते 31 डिसेंबर 2025 आणि 1 नोव्हेंबर ते 20 डिसेंबर 2026 पर्यंतचे आहेत.",
}
WELCOME = {"en": "You're welcome. Ask me whenever you need more.", "hi": "आपका स्वागत है। और कुछ चाहिए तो पूछें।", "mr": "तुमचे स्वागत आहे. आणखी काही हवे असल्यास विचारा."}
_THANKS = re.compile(r"^\W*(?:(?:ok|okay|great|good|nice|cool|got it|fine|so much|a lot|very much|thanks|thank you|thx|bye|धन्यवाद|शुक्रिया|आभार|आभारी आहे)\W*)+$", re.IGNORECASE)
_WHY = re.compile(r"^\W*(?:(?:but|and|ok|so)\W+)*(?:why|how come|क्यों|का)(?: (?:is|was|it|that|this|so|high|low|bad))*\W*$", re.IGNORECASE)
_COMPARE = re.compile(r"\b(?:compare\w*|versus|vs|than|better|worse|cleaner|dirtier)\b", re.IGNORECASE)
_LIMIT_ASKED = re.compile(r"\b(?:above|over|exceed\w*|cross\w*|breach\w*|limits?)\b", re.IGNORECASE)
_NOW = re.compile(r"\b(?:today|right now|currently|at the moment|at present|now)\b" + checks.NOT_LIVING + r"|अभी|इस समय|आत्ता|सध्या", re.IGNORECASE)
_NOW_HERE = re.compile(_NOW.pattern + "|" + checks.LIVE + "|आज", re.IGNORECASE)
_ORDER = re.compile(r"\b(?:make|give|create|generate|prepare|download|build|need|want|get|print)\b", re.IGNORECASE)
_DRONE_NEEDED = re.compile(r"\b(?:need\w*|requir\w*|should|where|deploy\w*|recon|survey|send|bhej\w*|uda\w*|chahiye|when)\b|कहाँ|ज़रूरत|जरूरत|गरज", re.IGNORECASE)
NO_LIVE_NOW = {"en": "I have no live CPCB readings right now. For a stored day, ask *\"Mumbai on 23 Nov 2025\"*.",
               "hi": "अभी CPCB की लाइव रीडिंग नहीं मिल रही। किसी सहेजे हुए दिन के लिए पूछें: *\"मुंबई 23 नवंबर 2025\"*।",
               "mr": "सध्या CPCB चे लाइव्ह रीडिंग मिळत नाही. साठवलेल्या दिवसासाठी विचारा: *\"मुंबई 23 नोव्हेंबर 2025\"*."}


CUT_UNCLEAR = {
    "en": "I am not sure which cut you mean, and I do not want to calculate the wrong one. Please name each one with its own percentage, for example *\"What if we cut traffic by 30% and industry by 20%?\"*",
    "hi": "मुझे साफ़ नहीं है कि आप कौन सी कटौती चाहते हैं। कृपया हर एक का प्रतिशत लिखें, जैसे *\"यातायात 30% कम और उद्योग 20% कम\"*।",
    "mr": "तुम्हाला कोणती कपात हवी आहे ते मला स्पष्ट झाले नाही. कृपया प्रत्येकाची टक्केवारी लिहा, उदा. *\"वाहतूक 30% कमी आणि उद्योग 20% कमी\"*.",
}


def _all_dates(text: str) -> set[str]:
    text = indic.to_english(text)
    named = {f"{m['d'].zfill(2)} {m['m'][:3].lower()} {m['y'] or ''}" for m in _NAMED_DATES[0].finditer(text)}
    return named | set(re.findall(r"\b\d{4}-\d{2}-\d{2}\b", text))


def _faq(label: str, parsed: dict[str, Any]) -> str:
    text = indic.ANSWERS.get(parsed["language"], ANSWERS).get(label, ANSWERS[label])
    city = parsed.get("location", "")
    if label in MUMBAI_ANSWERS and city and city not in IN_MUMBAI:
        now = answer_text("{no2_now}", parsed["language"], city) if label == "faq:priority" else ""
        return now + ONLY_MUMBAI[parsed["language"]].format(city=city)
    return answer_text(text, parsed["language"], "Mumbai" if city in IN_MUMBAI else city)


def _instant(part: str, parsed: dict[str, Any], location: str | None) -> str | None:
    """The stored answer to one half of a double question; None when that half needs a map or a calculation."""
    if found := audience.answer(part, parsed["language"], location) or guard.contact(part, parsed["language"]):
        return found
    if asks_for_shares(part):
        return _faq("faq:shares", parsed)
    label, score = understand(re.sub(r"\b(?:it|this|that)\b", "no2 in the city", _without_details(part), flags=re.IGNORECASE), "location" in parsed)
    return _faq(label, parsed) if label in ANSWERS and score >= MIN_FAQ_SCORE else None


def _both(query: str, parsed: dict[str, Any], location: str | None) -> str | None:
    """"How much does traffic contribute and how do we reduce it?": both answers, when each half has a stored one."""
    parts = [p for p in re.split(r"[?।]\s+|\s(?:and|और|आणि)\s", query) if len(p.split()) >= 3]
    if len(parts) != 2 or places.find(query) or re.search(r"\d ?%", query) or "observation_date" in parsed or asks_for_drone(query):
        return None
    found = [_instant(p, parsed, location) for p in parts]
    return "\n\n---\n\n".join(found) if all(found) and found[0] != found[1] else None


def _why(state: AgentState, language: str) -> str | None:
    """What moved NO2 in the highest cells of the answer before."""
    from app.services.reports_service import hotspot_lines

    if not (state.get("bbox") and state.get("observation_date")):
        return None
    lines = hotspot_lines(state["bbox"], state["observation_date"][:10], language)
    return "\n".join([f"**{state.get('location', '')}, {state['observation_date'][:10]}**", "", *lines]) if lines else None


def _case(state: AgentState, query: str, parsed: dict[str, Any], named: list[str]) -> AgentState:
    """A case file needs one neighbourhood and a stored day."""
    from app.agent.specialists import NO_MAP
    from app.services import upload_data

    form = query.startswith("Request Form Submission")  # the form has its own choice of language
    language = state.get("language", "en") if form else parsed["language"]
    named = named or [p for p in [state.get("location")] if p in places.PLACES]
    date = parsed.get("observation_date") or state.get("observation_date", "")
    base = {**state, "language": language, "requested_tasks": [], "sources_asked": False, "drone_asked": False, "pollutant": "no2",
            "status": "thinking"}
    if len(named) != 1:
        return {**base, "intent": "knowledge", "response": WHICH_PLACE[language].format(places=", ".join(places.PLACES))}
    if date and date not in upload_data.available_dates():
        return {**base, "intent": "knowledge", "response": translate(NO_MAP, language)}
    area = places.area(named[0])
    return {**base, "intent": "report", "requested_tasks": ["report"], "case_asked": True, "location": area["location"],
            "bbox": area["bbox"], "observation_date": date}


_AIR = re.compile(r"\b(?:air|aqi|pollut\w*|no[2x₂]|pm ?\d+|hawa|hava|pradushan|smog|smoke|dust|haze|emission\w*|nitrogen|ozone|traffic|industr\w*|drones?|maps?|reports?|forecast\w*|cases?|cpcb|limits?|breath\w*|asthma|"
                  r"satellite|hotspots?|exposure|µg|ug|safe|dirt\w*|clean\w*|data|model|paper\w*|laws?)\b|[\u0900-\u097F]", re.IGNORECASE)
# shortcut: a list of everyday topics, because the meaning model hears only "the city" in them; replace it once a stronger model reads the question
_ELSEWHERE = re.compile(r"\b(?:ipl|cricket|football|world cup|vada ?pav|biryani|restaurants?|cafes?|food|recipe|hotels?|movies?|films?|songs?|lyrics|(?:train|bus|metro) (?:timings?|routes?|tickets?|schedule)|"
                        r"(?:flats?|house) (?:for )?rent|rent|mayor|election\w*|stocks?|shares? price|loan|job vacanc\w*|homework|horoscope|lottery)\b", re.IGNORECASE)
_HEALTH = re.compile(r"\b(?:asthma\w*|copd|jog\w*|kids?|child\w*|school|cough\w*|daughter|son|baby|pregnan\w*|elderly|exercise|play|walk|outside|breathing)\b|खांसी|खाँसी|खोकला|बच्च|मुल|बाहर|अस्थमा|दमा", re.IGNORECASE)
_WHY_THERE = re.compile(r"\bwhy\b|क्यों|का आहे|कशामुळे", re.IGNORECASE)
_CLOSE = re.compile(r"\b(?:what if|if|suppose|imagine)\b.{0,60}\b(?:shuts?|clos\w*|stop\w*|off|band|bandh|halt\w*)\b", re.IGNORECASE)
_BIG_SOURCE = re.compile(r"\bpower ?(?:plants?|stations?)\b|\bfactor(?:y|ies)\b|\bindustr\w*", re.IGNORECASE)
_PERCENT_NAMED = re.compile(r"\d ?%|\bper ?cent\b", re.IGNORECASE)
# shortcut: the larger areas in and around Mumbai without an entry in ``places``; add one there when it gets its own data
_NOT_KNOWN = re.compile(r"\b(airoli|belapur|bhayandar|bhiwandi|chandivali|dahisar|dombivli|ghansoli|girgaon|jogeshwari|juhu|kalyan|kanjurmarg|khar|kharghar|mahim|marol|matunga|nerul|panvel|parel|"
                        r"sakinaka|sanpada|santacruz|turbhe|ulhasnagar|vasai|vashi|versova|virar|wadala)\b", re.IGNORECASE)
_UNKNOWN_PLACE = re.compile(r"\b(?:of|in|at|for|near) (?:the )?\w+ (?:nagar|wadi|colony|chowk|pada|gaon|township)\b", re.IGNORECASE)
_SURE = re.compile(r"^\W*(?:(?:but|and|so|ok)\W+)*how (?:sure|confident|certain|reliable|accurate) (?:are|r|is)\b", re.IGNORECASE)
_FILES = re.compile(r"\b(?:csv|geotiff|netcdf|raw data|download)\b", re.IGNORECASE)


_GRAP = re.compile(r"\bgrap\b|graded response|ग्रैप|ग्रॅप", re.IGNORECASE)
_MADE = re.compile(r"^(?!.*\bhow (?:high|low|much|many|bad|good|dirty|clean)\b).*\b(?:how|explain|kaise|what way)\b.{0,50}(?:\b(?:satellites?|downscal\w*|street.level|ground.level|250 ?m)\b.{0,50})?\b(?:map (?:is |was )?(?:made|built|created|calculated|work\w*)|maps (?:are )?(?:made|built|work)|from (?:a |the )?satellites?|downscal\w*)", re.IGNORECASE)


_UNIT = re.compile(r"\b(?:mobile|own) (?:sensors?|unit|rig)\b|\bsensor (?:unit|drives?|survey|rig)\b|\b(?:drive|road) survey\b|\bsensors? on (?:a |the )?(?:bus\w*|cars?|vehicles?)\b"
                   r"|मोबाइल सेंसर|मोबाईल सेन्सर|सेंसर ड्राइव|सेन्सर ड्राइव्ह", re.IGNORECASE)
_NO_LIST = re.compile(r"\b(?:which|what|list|name|how many)\b.{0,20}\b(?:schools?|hospitals?|colleges?|anganwadis?)\b|(?:कौन|किन|किती|कितने|कोणत्या|कोणती).{0,15}(?:स्कूल|शाळा|अस्पताल|रुग्णालय)", re.IGNORECASE)
_DID_BAN = re.compile(r"\b(?:did|has|have)\b.{0,40}\b(?:ban\w*|restrict\w*|odd.even|lockdown)\b.{0,80}\b(?:reduc\w*|lower\w*|help\w*|work\w*|improv\w*|cut|chang\w*)", re.IGNORECASE)
_WHICH_CAUSE = re.compile(r"\bwhich (?:one )?of (?:those|these|the)\b.{0,20}\b(?:causes?|sources?|sites?|places?)\b.{0,20}\b(?:likel\w*|probabl\w*|main|biggest|strongest)|\bmost (?:likely|probable) (?:cause|source|site)\b", re.IGNORECASE)
NOT_STORED = {
    "schools": {
        "en": "**I have no list of schools or hospitals**, so I cannot say which ones are exposed. What the stations and the satellite show near a place is below; a school close to it breathes similar air, but traffic at its gate can make a big difference.",
        "hi": "**मेरे पास स्कूलों या अस्पतालों की सूची नहीं है**, इसलिए मैं नहीं बता सकता कि कौन से प्रभावित हैं। किसी जगह के पास स्टेशन और उपग्रह जो दिखाते हैं, वह नीचे है।",
        "mr": "**माझ्याकडे शाळा किंवा रुग्णालयांची यादी नाही**, म्हणून कोणत्या प्रभावित आहेत ते सांगू शकत नाही. एखाद्या ठिकाणाजवळ स्टेशन आणि उपग्रह काय दाखवतात ते खाली आहे.",
    },
    "ban": {
        "en": "**I cannot confirm that.** I have no record of such a ban, and my readings cover only November and December of 2025 and 2026, so I cannot compare before and after it. Weather alone also changes NO₂ from month to month.\n\n"
              "I can estimate what a cut in traffic would change on a stored day: *\"What if traffic is cut by 20% in Mumbai on 23 Nov 2025?\"*",
        "hi": "**मैं इसकी पुष्टि नहीं कर सकता।** मेरे पास ऐसे प्रतिबंध का कोई रिकॉर्ड नहीं है, और मेरी रीडिंग केवल 2025 और 2026 के नवंबर-दिसंबर की हैं, इसलिए पहले और बाद की तुलना नहीं हो सकती।",
        "mr": "**मी याची खात्री देऊ शकत नाही.** माझ्याकडे अशा बंदीची नोंद नाही, आणि माझी रीडिंग फक्त 2025 आणि 2026 च्या नोव्हेंबर-डिसेंबरची आहेत, म्हणून आधी आणि नंतरची तुलना करता येत नाही.",
    },
}


def _checked(query: str, parsed: dict[str, Any], named: list[str], state: AgentState) -> tuple[str, str] | None:
    """(intent, answer) for what the default analysis of a day would answer wrongly: see ``checks``."""
    from app.agent.specialists import _percent_per_sector

    if query.startswith("Request Form Submission"):
        return None
    language, day, city = parsed["language"], parsed.get("observation_date"), parsed.get("location")
    pollutant, what_if = detect_pollutant(query), bool(_WHAT_IF.search(indic.to_english(query)))
    drone, case = asks_for_drone(query), asks_for_case(query)
    asked = _without_details(query)
    if _GRAP.search(query) and not (drone or case):
        return "knowledge", _faq("faq:grap", parsed)
    if _UNIT.search(query) and not drone:
        return "knowledge", _faq("faq:unit", parsed)
    if _DID_BAN.search(query) and not what_if:
        return "knowledge", NOT_STORED["ban"][language]
    if _MADE.search(query) and not (city or day or case):
        return "knowledge", _faq("faq:method", parsed)
    no_air = not (_AIR.search(query) or _HEALTH.search(query) or _SAME_TASK.match(asked))
    if no_air and (_ELSEWHERE.search(query) or understand(asked)[0] == "off_topic"):
        return "off_topic", guard.refuse("other", language)
    if _CLOSE.search(query) and _BIG_SOURCE.search(query) and not _PERCENT_NAMED.search(query) and not (drone or case) \
            or (_PERCENT_NAMED.search(query) and re.search(r"\bhalf (?:that|it|of (?:that|it))\b", query, re.IGNORECASE)) \
            or (len(_percent_per_sector(query.lower())) > 1 and re.search(r"\b(?:compare|vs|versus)\b|\bwhich\b.{0,30}\b(?:more|better|best|bigger)\b", query, re.IGNORECASE)):
        return "knowledge", CUT_UNCLEAR[language]  # a preset or one joint cut would answer another question
    if found := checks.value(query, pollutant, language):
        return "knowledge", found
    if not (city or day) and (found := checks.two_pollutants(query, language)):
        return "knowledge", found
    if _SURE.match(query):
        return "knowledge", _faq("faq:accuracy", parsed)
    if (city or "Mumbai") not in IN_MUMBAI:
        return None
    if not named and not _HEALTH.search(query) and (unknown := _NOT_KNOWN.search(query)):
        return "knowledge", UNKNOWN_PLACE[language].format(place=unknown[0].title(), known=", ".join(places.PLACES))
    if _NO_LIST.search(query) and not (drone or case):
        return "knowledge", "\n\n".join([NOT_STORED["schools"][language], places.answer(named, language) if named else _faq("faq:exposed", parsed)])
    compared, often = len(named) == 2 and bool(_COMPARE.search(query)), bool(_HOW_OFTEN.search(query))

    def each(answer, *more) -> str | None:
        """One answer for each neighbourhood named: one average over two places says nothing about either."""
        return "\n\n".join(dict.fromkeys(a for n in named or [None] if (a := answer(query, [n] if n else [], language, pollutant, *more)))) or None

    plain = not (drone or case or what_if or _FILES.search(query) or parsed["intent"] in ("forecast", "report"))
    if named and plain and not often and day in (None, _today()) and _NOW_HERE.search(query) and pollutant in checks.LIMITS:
        named_gas = pollutant != "no2" or re.search(r"\bno[2₂]\b|nitrogen|नाइट्रोजन|नायट्रोजन", query, re.IGNORECASE)
        live = places.now(named, [pollutant] if named_gas else ["no2", "pm25"], language) or NO_LIVE_NOW[language]
        return "knowledge", f"{live}\n\n{_faq('faq:personal', parsed)}" if _HEALTH.search(query) else live
    if plain and day and day < _today() and pollutant == "pm25" and len(_all_dates(query)) < 2 and (found := each(checks.period, day)):
        return "knowledge", found
    if day and day < _today() and parsed["intent"] != "forecast" and len(_all_dates(query)) < 2 and not _HOW_OFTEN.search(query) and (found := checks.missing_day(day, language)):
        return "knowledge", found
    if day or drone or case or what_if:
        return None
    if not (drone or case or what_if or _FILES.search(query) or parsed["intent"] == "report" or compared) and (found := each(checks.trend)):
        return "knowledge", found
    if not _FILES.search(query) and not compared and (plain and not _HEALTH.search(query) if pollutant != "no2" else not often) \
            and (found := each(checks.period, None, often)):
        return "knowledge", found
    pair = named if len(named) == 2 else state["last_places"] if not named and re.search(r"\b(?:two|both|which (?:one|of|is)|them)\b", query, re.IGNORECASE) else []
    if len(pair) == 2 and _COMPARE.search(query):
        return "knowledge", checks.verdict(pair, language, pollutant, query) + (f"\n\n{places.answer(pair, language)}" if pollutant == "no2" else "")  # the rest is about NO2
    if named and _HEALTH.search(query):
        return "knowledge", f"{_faq('faq:personal', parsed)}\n\n{places.answer(named, language)}"
    if named and _WHY_THERE.search(query) and not audience.asks_for_research(query, state.get("audience")):
        return "knowledge", f"{places.answer(named, language)}\n\n{_faq('faq:shares', parsed)}"
    return None


UNKNOWN_PLACE = {
    "en": "**I do not know {place}**, so I will not give you another place's numbers for it. These Mumbai areas I know: {known}.\n\nName the nearest one, or ask for all of Mumbai.",
    "hi": "**मैं {place} को नहीं जानता**, इसलिए किसी और जगह के आँकड़े नहीं दूँगा। मुंबई के ये इलाके मुझे पता हैं: {known}.\n\nसबसे पास वाला इलाका बताएँ, या पूरी मुंबई के लिए पूछें।",
    "mr": "**मला {place} माहीत नाही**, म्हणून दुसऱ्या ठिकाणचे आकडे देणार नाही. मुंबईतील हे भाग मला माहीत आहेत: {known}.\n\nसर्वात जवळचा भाग सांगा, किंवा संपूर्ण मुंबईसाठी विचारा.",
}


def _today() -> str:
    return _detect_date("today")


async def parse_intent(state: AgentState) -> AgentState:
    """LangGraph node: parse user intent from the query.

    Keywords, then the local transformer, then Gemini (when a key is available).
    """
    from app.agent.specialists import _percent_per_sector, cut_unclear

    query = await asyncio.to_thread(rewrite.spelling, state.get("user_query", ""))
    query = rewrite.cut_words(rewrite.festival(rewrite.follow_up(query, state)))
    named = places.find(query)
    state = {**state, "user_query": query, "last_query": query, "place_assumed": False,
             "last_places": [*[p for p in state.get("last_places") or [] if p not in named], *named][-2:]}  # the specialists read the same question
    history = state.get("history", [])

    parsed = rule_based_parse(query, history)
    both = None if emergency.answer(query, parsed["language"]) or guard.refusal(query, parsed["language"]) \
        else await asyncio.to_thread(_both, query, parsed, state.get("location"))
    contact = guard.contact(query, parsed["language"])
    if contact and named:
        contact = f"{places.answer(named, parsed['language'])}\n\n{contact}"  # "is it bad in Kurla, and where do I complain?"
    if direct := both or emergency.answer(query, parsed["language"]) or contact \
            or audience.answer(query, parsed["language"], state.get("location")):
        return {**state, "intent": "knowledge", "response": direct, "language": parsed["language"], "requested_tasks": [],
                "sources_asked": False, "drone_asked": False, "pollutant": "no2", "status": "thinking"}
    if refused := guard.refusal(query, parsed["language"]):
        return {**state, "intent": "off_topic", "response": refused, "language": parsed["language"], "requested_tasks": [],
                "sources_asked": False, "drone_asked": False, "pollutant": "no2", "status": "thinking"}
    if audience.wants_report(query) and parsed["intent"] in ("general_question", "analysis", "help"):
        parsed["intent"] = "report"
    drone = asks_for_drone(query)
    if asks_where_first(query, parsed, named, state) or (_WHICH_CAUSE.search(query) and state.get("intent") == "report" and state.get("location") in places.PLACES and not named):
        return _case(state, query, parsed, named)
    if checked := await asyncio.to_thread(_checked, query, parsed, named, state):
        intent, text = checked
        place = {"location": parsed["location"], "bbox": parsed["bbox"]} if "location" in parsed else {}
        return {**state, **place, "intent": intent, "response": text, "language": parsed["language"], "requested_tasks": [],
                "sources_asked": False, "drone_asked": False, "pollutant": "no2", "status": "thinking"}
    quick = WELCOME if _THANKS.match(query) else NO_SUCH_DAY if impossible_date(query) else None
    if why := quick[parsed["language"]] if quick else _WHY.match(query) and await asyncio.to_thread(_why, state, parsed["language"]):
        return {**state, "intent": "knowledge", "response": why, "language": parsed["language"], "requested_tasks": [],
                "sources_asked": False, "drone_asked": False, "pollutant": "no2", "status": "thinking"}
    if audience.asks_for_research(query, state.get("audience")) and parsed.get("location", "Mumbai") in IN_MUMBAI and not drone:
        from app.services.upload_data import default_date

        area = places.area(named[0]) if named else {"location": "Mumbai", "bbox": CITY_BBOXES["mumbai"]["bbox"]} if "location" in parsed or state.get("location") not in IN_MUMBAI \
            else {"location": state["location"], "bbox": state["bbox"]}
        day = parsed.get("observation_date") or (state.get("observation_date") or "")[:10] or default_date()
        if start := await asyncio.to_thread(audience.research, area["location"], area["bbox"], day, parsed["language"], query):
            return {**state, **area, "observation_date": day, "intent": "knowledge", "response": start, "language": parsed["language"], "requested_tasks": [],
                    "sources_asked": False, "drone_asked": False, "pollutant": "no2", "status": "thinking"}
    if len(named) == 1 and _COMPARE.search(query) and state.get("location") in places.PLACES and state["location"] != named[0]:
        named = [state["location"], *named]  # "compare it with Byculla"
        if "observation_date" not in parsed and state.get("observation_date"):
            parsed["observation_date"] = state["observation_date"]
    if "case" in (state.get("requested_tasks") or []) or asks_for_case(query):
        return _case(state, query, parsed, named)
    if drone and "location" not in parsed and state.get("location") in places.PLACES and _SEARCH.search(query) and not _HERE.search(query):
        parsed["location"], parsed["bbox"] = "Mumbai", CITY_BBOXES["mumbai"]["bbox"]
    in_mumbai = parsed.get("location", "Mumbai") in IN_MUMBAI
    if drone and parsed["intent"] in ("general_question", "hotspot") and (parsed.get("observation_date") or named):
        parsed["intent"] = "analysis"  # "where was a drone needed on 23 Nov": answered from that day's map
    elif drone and parsed["intent"] == "general_question" and _DRONE_NEEDED.search(query):
        parsed["intent"] = "analysis"  # "do we need a drone": for the latest stored day

    details = any(k in parsed for k in ("location", "observation_date", "forecast_hours"))
    asked = _without_details(query)
    prev_intent = state.get("intent", "")
    answer = None
    if asks_for_shares(query) and not drone and "observation_date" not in parsed and in_mumbai and parsed["intent"] != "report":
        parsed["intent"], answer = "knowledge", indic.ANSWERS.get(parsed["language"], ANSWERS).get("faq:shares", ANSWERS["faq:shares"])
    elif _HOW_OFTEN.search(query) and in_mumbai and not named:  # a count over all days, whatever dates it names
        parsed["intent"], answer = "knowledge", _faq("faq:priority", parsed)
    elif parsed["intent"] != "report" and not query.startswith("Request Form Submission") and len(_all_dates(query)) > 1:
        parsed["intent"], answer = "knowledge", ONE_DAY[parsed["language"]]
    elif parsed["intent"] == "general_question" and details and prev_intent not in ("", *CONVERSATIONAL) \
            and _SAME_TASK.match(asked):
        parsed["intent"] = prev_intent
    elif (len(named) > 1 or (named and _LIMIT_ASKED.search(query) and not drone)) and "observation_date" in parsed and parsed["intent"] in ("general_question", "analysis", "hotspot", "downscale"):
        parsed["intent"], answer = "knowledge", places.on_day(named, parsed["observation_date"], parsed["language"])
    elif parsed["intent"] in ("general_question", "analysis", "hotspot", "forecast") and cut_unclear(query.lower()):
        parsed["intent"], answer = "knowledge", CUT_UNCLEAR[parsed["language"]]
    elif _WHAT_IF.search(indic.to_english(query)) and parsed["intent"] in ("general_question", "analysis", "hotspot", "forecast"):
        parsed["intent"] = "analysis"  # the simulator runs beside the analysis of a day
    elif _NOW.search(query) and not named and parsed.get("observation_date", _today()) == _today() and parsed["intent"] in ("general_question", "analysis", "hotspot") and not drone:
        about = re.sub(r"\b(?:it|this)\b", "the air in the city", asked, flags=re.IGNORECASE)  # "how bad is it today"
        label, _ = await asyncio.to_thread(understand, about, "location" in parsed)
        if label in ANSWERS:
            parsed["intent"], answer = "knowledge", _faq(label, parsed)
        elif label in ("analysis", "hotspot", "forecast", "downscale") or (label is None and _AIR.search(query)):  # the maps are older than now, the stations are not
            city = "Delhi" if parsed.get("location") == "Delhi" else "Mumbai" if in_mumbai else parsed["location"]
            parts = {p: await asyncio.to_thread(answer_text, f"{{{p}_now}}", parsed["language"], city) for p in ("no2", "pm25")}
            live = "".join(said or places.no_feed(p, parsed["language"]) + "\n\n" for p, said in parts.items()) if any(parts.values()) else ""
            parsed["intent"], answer = "knowledge", live or (await asyncio.to_thread(places.city_now, parsed["language"]) if in_mumbai else None) or NO_LIVE_NOW[parsed["language"]]
    elif parsed["intent"] == "report" and _ORDER.search(query):
        pass  # "make a report" asks for one, not how reports are made
    elif named and _LASTING.search(query) and "observation_date" not in parsed and parsed["intent"] not in ("report", "forecast"):
        parsed["intent"], answer = "knowledge", places.answer(named, parsed["language"])
    elif named and _POLICY.search(query) and "observation_date" not in parsed and parsed["intent"] != "report":
        parsed["intent"], answer = "knowledge", places.answer(named, parsed["language"]) + "\n\n" + _faq("faq:measures", parsed)
    elif _POLICY.search(query) and not drone and "observation_date" not in parsed and parsed["intent"] in ("general_question", "analysis", "hotspot") \
            and not re.search(r"ward|\d ?%", query, re.IGNORECASE) and re.search(r"\bban\w*|restrict\w*|no.entry|odd.even", query, re.IGNORECASE):
        parsed["intent"], answer = "knowledge", _faq("faq:measures", parsed)  # no slider for a ban at night or of one vehicle type
    elif parsed["intent"] == "general_question" or not details or (
            "observation_date" not in parsed and parsed["intent"] in ("analysis", "hotspot", "downscale")):  # before asking for a date
        label, score = await asyncio.to_thread(
            understand, asked, "location" in parsed)
        if label == "faq:rank" and "observation_date" in parsed:  # one day's map can be asked about
            label = "hotspot" if re.search(r"which|where|dirt|worst", query, re.IGNORECASE) else "analysis"
        if label in ANSWERS and (parsed["intent"] == "general_question" or score >= MIN_FAQ_SCORE):
            of_place = named and label in ("faq:priority", "faq:exposed")  # these answers list all of Mumbai
            parsed["intent"], answer = "knowledge", places.answer(named, parsed["language"]) if of_place else _faq(label, parsed)
        elif parsed["intent"] == "general_question" and label == "off_topic":
            parsed["intent"], answer = "off_topic", guard.refuse("other", parsed["language"])
        elif named and not drone and "observation_date" not in parsed and "forecast_hours" not in parsed and label != "forecast" \
                and parsed["intent"] != "downscale" \
                and not re.search(r"what.?if|simulat|scenario|\d ?%", query, re.IGNORECASE):
            parsed["intent"], answer = "knowledge", places.answer(named, parsed["language"])
        elif parsed["intent"] == "general_question" and label:
            day = parsed.get("observation_date")
            today = datetime.now(IST).strftime("%Y-%m-%d")
            past = day and day < today
            if label == "forecast" and past:
                label = "analysis"  # "Mumbai air on 1 Nov": how it was
            elif label in ("analysis", "downscale") and not past and (
                    "forecast_hours" in parsed or (day and day > today) or indic.is_future(query)):
                label = "forecast"  # "NO2 over the next 12 hours"
            parsed["intent"] = label
        elif parsed["intent"] == "general_question":
            parsed = {**parsed, **await gemini_parse(query, history)}

    if not answer and not in_mumbai and parsed["location"] != "Delhi" and parsed["intent"] in ("analysis", "hotspot", "downscale", "report") \
            and not (parsed.get("observation_date") or state.get("observation_date") or query.startswith("Request Form Submission")):
        parsed["intent"], answer = "knowledge", ONLY_MUMBAI[parsed["language"]].format(city=parsed["location"])

    other = _OTHER_POLLUTANT.search(query)
    if answer and other and "NO₂" in answer and "PM2.5" not in answer:
        answer = ONLY_NO2[parsed["language"]].format(p=other[0].upper()) + answer

    # Merge parsed fields into state
    updates: dict[str, Any] = {"intent": parsed.get("intent", "general_question")}
    if answer:
        updates["response"] = answer

    if "location" in parsed:
        updates["location"] = parsed["location"]
    if "bbox" in parsed:
        updates["bbox"] = parsed["bbox"]
    if "observation_date" in parsed or "end_date" in parsed:
        updates["observation_date"] = parsed.get("observation_date") or parsed.get("end_date", "")
    if "forecast_hours" in parsed:
        updates["forecast_duration"] = parsed["forecast_hours"]
    if "language" in parsed and not query.startswith("Request Form Submission"):  # the form has its own choice
        updates["language"] = parsed["language"]
    if "region_name" in parsed:
        updates["location"] = parsed["region_name"]
    if "organization" in parsed:
        updates["organization"] = parsed["organization"]
    if "role" in parsed:
        updates["role"] = parsed["role"]
    if "additional_notes" in parsed:
        updates["additional_notes"] = parsed["additional_notes"]
    if parsed.get("tasks"):
        updates["requested_tasks"] = parsed["tasks"]
    elif parsed.get("intent") not in CONVERSATIONAL:
        updates["requested_tasks"] = [parsed["intent"]]

    if updates["intent"] not in CONVERSATIONAL and not (updates.get("location") or state.get("location") or state.get("bbox")) \
            and not re.search(r"\b(?:in|at|for|near|around|of) (?!(?:Nov|Dec|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct)[a-z]*\b)[A-Z][a-z]{3,}", query):
        updates.update(location="Mumbai", bbox=CITY_BBOXES["mumbai"]["bbox"], place_assumed=True)  # the answer says so
    if updates.get("location") == "Mumbai" and not named and _UNKNOWN_PLACE.search(query):
        updates["place_assumed"] = True
    if cuts := _percent_per_sector(query.lower()):
        percent, more = next(iter(cuts.values()))
        updates["last_cut"] = f"{'increase' if more else 'cut'} {' and '.join(s.replace('_', ' ') for s in cuts)} by {{percent}}%"

    updates["sources_asked"] = updates["intent"] == "report" and not drone and asks_for_shares(query) \
        and (updates.get("location") or state.get("location")) == "Mumbai"  # the shares are of Mumbai
    updates["drone_asked"] = drone and updates["intent"] not in CONVERSATIONAL
    updates["pollutant"] = "no2"  # what the maps hold; only a live forecast can be about another one (forecast_agent)
    updates["status"] = "thinking"

    return {**state, **updates}
