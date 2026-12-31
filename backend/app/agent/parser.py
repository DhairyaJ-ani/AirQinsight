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

from app.agent import guard, indic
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
    """The first city named in the text, as a whole word: one of ours, or any city with a CPCB station; else a
    Mumbai neighbourhood."""
    found = _city_pattern().search(text)
    if not found:
        named = places.find(text)
        return places.area(named[0]) if named else None
    name = re.sub(r"\s+", " ", found.group().lower())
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


_SHARES = re.compile(r"\bcontribut(?:e|es|ion|ions|ing)\b|\bshare of\b|\bsources? of (?:the |air )*(?:no2|no₂|nox|pollution)|योगदान|हिस्सा कितना|कितना हिस्सा|वाटा किती|किती वाटा|(?:प्रदूषण|no2).{0,12}(?:स्रोत|स्त्रोत)",
                     re.IGNORECASE)


_CASE = re.compile(r"\bcase[ -]?files?\b|\b(?:build|make|prepare|open|create)\b.{0,20}\bcase\b|केस\s*(?:फ़ाइल|फाइल|फाईल|बना|तैयार|तयार)", re.IGNORECASE)
WHICH_PLACE = {
    "en": "A case file is about **one neighbourhood**. Which one? I know: {places}.\n\nFor example: *\"Build a case for Andheri East on 23 Nov 2025\"*",
    "hi": "केस फ़ाइल **एक इलाके** के लिए होती है। कौन सा? मैं ये जानता हूँ: {places}।",
    "mr": "केस फाइल **एका भागासाठी** असते. कोणता? मला हे माहीत आहेत: {places}.",
}


def asks_for_case(text: str) -> bool:
    return bool(_CASE.search(text))


def asks_for_shares(text: str) -> bool:
    """"How much does traffic contribute": NO2 only, the one gas with a published split for Mumbai here."""
    return bool(_SHARES.search(text)) and detect_pollutant(text) == "no2" and not text.startswith("Request Form Submission")


def _detect_language(text: str) -> str:
    lower = text.lower()
    if any(w in lower for w in ("hindi", "हिन्दी", "हिंदी")):
        return "hi"
    if any(w in lower for w in ("marathi", "मराठी")):
        return "mr"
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
                        r"also|with|do|it|is|today|yesterday|tomorrow|और|का|की|के|में|को|क्या|लिए|आणि|काय|साठी|मध्ये)"
                        r"(?![\w\u0900-\u097F])[\s,.?!।]*)*$", re.IGNORECASE)


_OFTEN, _OVER = r"(?:most often|how often|how many days|(?:the )?most days|most frequently)", r"(?:limit|above|over|exceed\w*|cross\w*|breach\w*|80)"
_HOW_OFTEN = re.compile(rf"\b{_OFTEN}\b.*\b{_OVER}\b|\b{_OVER}\b.*\b{_OFTEN}\b", re.IGNORECASE)
_WHAT_IF = re.compile(r"\b(?:cut|reduc\w*|lower\w*|less|fewer|drop\w*|shut\w*|clos\w*|ban\w*)\b.*\d ?(?:%|percent)|\d ?(?:%|percent) (?:less|fewer|cut|reduction|drop)", re.IGNORECASE)
_POLICY = re.compile(r"\b(?:ban|restrict\w*|trucks?|odd.even|low.emission|no.entry)\b", re.IGNORECASE)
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
MUMBAI_ANSWERS = ("faq:priority", "faq:wards", "faq:measures", "faq:years", "faq:exposed")  # their figures are Mumbai's
IN_MUMBAI = ("Mumbai", "Dadar", "Shivaji Park", *places.PLACES)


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


async def parse_intent(state: AgentState) -> AgentState:
    """LangGraph node: parse user intent from the query.

    Keywords, then the local transformer, then Gemini (when a key is available).
    """
    from app.agent.specialists import cut_unclear

    query = state.get("user_query", "")
    history = state.get("history", [])

    parsed = rule_based_parse(query, history)
    if direct := emergency.answer(query, parsed["language"]) or guard.contact(query, parsed["language"]):
        return {**state, "intent": "knowledge", "response": direct, "language": parsed["language"], "requested_tasks": [],
                "sources_asked": False, "drone_asked": False, "pollutant": "no2", "status": "thinking"}
    if refused := guard.refusal(query, parsed["language"]):
        return {**state, "intent": "off_topic", "response": refused, "language": parsed["language"], "requested_tasks": [],
                "sources_asked": False, "drone_asked": False, "pollutant": "no2", "status": "thinking"}
    drone = asks_for_drone(query)
    named = places.find(query)
    if "case" in (state.get("requested_tasks") or []) or asks_for_case(query):
        return _case(state, query, parsed, named)
    if drone and "location" not in parsed and state.get("location") in places.PLACES and _SEARCH.search(query) and not _HERE.search(query):
        parsed["location"], parsed["bbox"] = "Mumbai", CITY_BBOXES["mumbai"]["bbox"]
    in_mumbai = parsed.get("location", "Mumbai") in IN_MUMBAI
    if drone and parsed["intent"] in ("general_question", "hotspot") and (parsed.get("observation_date") or named):
        parsed["intent"] = "analysis"  # "where was a drone needed on 23 Nov": answered from that day's map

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
    elif len(named) > 1 and "observation_date" in parsed and parsed["intent"] in ("general_question", "analysis", "hotspot", "downscale"):
        parsed["intent"], answer = "knowledge", places.on_day(named, parsed["observation_date"], parsed["language"])
    elif parsed["intent"] in ("general_question", "analysis", "hotspot", "forecast") and cut_unclear(query.lower()):
        parsed["intent"], answer = "knowledge", CUT_UNCLEAR[parsed["language"]]
    elif _WHAT_IF.search(query) and parsed["intent"] in ("general_question", "analysis", "hotspot", "forecast"):
        parsed["intent"] = "analysis"  # the simulator runs beside the analysis of a day
    elif named and _LASTING.search(query) and "observation_date" not in parsed and parsed["intent"] not in ("report", "forecast"):
        parsed["intent"], answer = "knowledge", places.answer(named, parsed["language"])
    elif named and _POLICY.search(query) and "observation_date" not in parsed and parsed["intent"] != "report":
        parsed["intent"], answer = "knowledge", places.answer(named, parsed["language"]) + "\n\n" + _faq("faq:measures", parsed)
    elif parsed["intent"] == "general_question" or not details or (
            "observation_date" not in parsed and parsed["intent"] in ("analysis", "hotspot", "downscale")):  # before asking for a date
        label, score = await asyncio.to_thread(
            understand, asked, "location" in parsed)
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

    updates["sources_asked"] = updates["intent"] == "report" and not drone and asks_for_shares(query) \
        and (updates.get("location") or state.get("location")) == "Mumbai"  # the shares are of Mumbai
    updates["drone_asked"] = drone and updates["intent"] not in CONVERSATIONAL
    updates["pollutant"] = "no2"  # what the maps hold; only a live forecast can be about another one (forecast_agent)
    updates["status"] = "thinking"

    return {**state, **updates}
