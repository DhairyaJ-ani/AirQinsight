"""Turns a messy question into one that the parser's rules can read: spelling, cuts in words, and short follow-ups.

Every function returns the text unchanged when it is not sure.
"""

from __future__ import annotations

import re
from datetime import date, timedelta
from difflib import get_close_matches
from functools import lru_cache
from typing import Any

from app.agent import indic

_TERMS = ("forecast report pollution polluted traffic industry industrial factory factories limit tomorrow yesterday today station compare percent reduce "
          "vehicles trucks neighbourhood breathe breathing asthma complaint accuracy satellite sources analysis nitrogen dioxide construction "
          "january february march april june july august september october november december").split()


@lru_cache(maxsize=1)
def _english() -> frozenset[str]:
    """The words the language model knows; empty when the model is missing, and then no spelling is changed."""
    from app.agent.understanding import _loading, _model

    with _loading:
        loaded = _model()
    return frozenset(loaded[0].tokenizer.get_vocab()) if loaded else frozenset()


@lru_cache(maxsize=1)
def _places() -> tuple[str, ...]:
    from app.agent.parser import CITY_BBOXES
    from app.agent.places import PLACES

    return tuple({w for name in (*CITY_BBOXES, *PLACES) for w in name.lower().split() if len(w) >= 5})


def spelling(text: str) -> str:
    """"trafic in mumbay" -> "traffic in mumbai": only words that English does not have, and only to a term or place known here."""
    known = _english()
    if not known or text.startswith("Request Form Submission"):
        return text

    def fix(m: re.Match) -> str:
        word = m[0].lower()
        if word in known or word in indic._ROMAN or word in _places() or word in _TERMS:
            return m[0]
        near = get_close_matches(word, _TERMS, 1, 0.8) or get_close_matches(word, _places(), 1, 0.83)
        return near[0] if near and near[0][0] == word[0] else m[0]

    return re.sub(r"\b[A-Za-z]{4,}\b", fix, text)


_SECTOR = {"traffic": r"traffic|vehicles?|cars?|trucks?", "industry": r"industr\w+|factor(?:y|ies)", "power plant": r"power ?(?:plant|station)s?",
           "construction": r"construction"}
_ANY_SECTOR = "|".join(_SECTOR.values())
_PARTS_OF = (("50", r"half"), ("33", r"(?:a|one) third"), ("25", r"(?:a|one) quarter"))
_EFFECT = re.compile(r"\b(?:what|how|if|happens?|changes?|effect|impact|difference|suppose|imagine|farak|fark|hoga|toh?)\b", re.IGNORECASE)
_STOP = r"(?:no|zero|without(?: any)?|(?:remove|ban|stop|close|shut)(?: down)?(?: all)?)"


_DIWALI = re.compile(r"\b(?:diwali|deepavali|deepawali)\b|दिवाली|दीवाली|दिवाळी", re.IGNORECASE)
_DIWALI_DAY = {"2025": "2025-10-20", "2026": "2026-11-08"}


def festival(text: str) -> str:
    """"on diwali 2026" -> "on 2026-11-08": the one festival people ask about; the latest when no year is named."""
    year = re.search(r"\b20\d\d\b", text)
    if not _DIWALI.search(text) or re.search(r"\d[ -](?:oct|nov)|\d-\d", text, re.IGNORECASE) or (year and year[0] not in _DIWALI_DAY):
        return text
    return _DIWALI.sub(_DIWALI_DAY[year[0] if year else "2026"], re.sub(r" ?\b20\d\d\b", "", text), count=1)


def cut_words(text: str) -> str:
    """Cuts without a number: "by half" -> "by 50%", "what if there were no cars" -> "..., cut traffic by 100%"."""
    if "%" in text or re.search(r"\bper ?cent\b", text, re.IGNORECASE) or not re.search(_ANY_SECTOR, text, re.IGNORECASE):
        return text
    for number, words in _PARTS_OF:
        text = re.sub(rf"\b(?:by|in) (?:a )?{words}\b", f"by {number}%", text, flags=re.IGNORECASE)
        text = re.sub(rf"\b{words} (?:of )?(?:the |all |our )*(?={_ANY_SECTOR})", f"{number}% less ", text, flags=re.IGNORECASE)
    if "%" in text or not _EFFECT.search(text):
        return text
    for sector, words in _SECTOR.items():
        words = words.replace("|trucks?", "")  # no trucks is not no traffic
        if re.search(rf"\b{_STOP}\b(?: [\w-]+){{0,2}}? (?:{words})\b|\b(?:{words})\b(?: [\w-]+){{0,4}}? (?:closed?|closes|shuts?|stops?|stopped|banned|band|bandh)\b", text, re.IGNORECASE):
            text += f", cut {sector} by 100%"
    return text


_DAY_BEFORE = re.compile(r"\b(?:the )?(?:day before|previous day|day earlier|day prior)\b(?! yesterday)", re.IGNORECASE)
_DAY_AFTER = re.compile(r"\b(?:the )?(?:next day|day after|following day|day later)\b(?! tomorrow)", re.IGNORECASE)
_AHEAD = re.compile(r"\b(?:forecast|predict\w*|will|expect\w*)\b", re.IGNORECASE)
_ONLY_PERCENT = re.compile(r"^\W*(?:(?:and|or|ok|now|then|but|what|how|about|if|with|at|by|it|is|was|make|try|instead|और|आणि)\W+)*(\d{1,3}) ?(?:%|per ?cent)\W*(?:instead|then|now)?\W*$",
                           re.IGNORECASE)
_LANGUAGE = {"hindi": "hindi", "hindi me": "hindi", "हिंदी": "hindi", "हिन्दी": "hindi", "marathi": "marathi", "मराठी": "marathi", "english": "english"}
_ONLY_LANGUAGE = re.compile(r"^\W*(?:(?:now|ok|please|same|say|tell|give|show|me|it|that|this|in|into|to|the|answer|reply|can|could|you|translate|again|and)\W+)*"
                            r"(hindi|marathi|english|हिंदी|हिन्दी|मराठी)(?:\W+(?:please|me|mein|madhe|batao|sanga|में|मध्ये|बताओ|सांगा))*\W*$", re.IGNORECASE)


_MORE = re.compile(r"^\W*(?:(?:and|but|ok|so|then)\W+)*(?:and|what about|how about|same for|और|आणि)\b", re.IGNORECASE)
_PAIR = re.compile(r"\b(?:the two|both|which one|of them)\b", re.IGNORECASE)
_LAST_YEAR = re.compile(r"\b(?:last|previous) year\b", re.IGNORECASE)


def _same_subject(text: str, last: str) -> str:
    """"and in December?" after "PM2.5 in Worli in November 2026": what the message leaves out is taken from the question before."""
    from app.agent import checks, places
    from app.agent.parser import detect_pollutant

    def month(s: str):
        m = checks._MONTH.search(s)
        return m if m and m["m"].lower() != "may" else None

    if not last or len(text.split()) > 8 or not (_MORE.search(text) or _PAIR.search(text)):
        return text
    if _PAIR.search(text):  # the parser knows which two; only the pollutant is missing
        return text if (p := detect_pollutant(last)) == "no2" or detect_pollutant(text) != "no2" else f"{text} {checks.NAMES[p]}"
    pollutant, then, now, known = detect_pollutant(last), month(last), month(text), places.find(text)
    if not (now or _LAST_YEAR.search(text)) and (pollutant == "no2" and not then or not known):
        return text
    added = [] if detect_pollutant(text) != "no2" or re.search(r"\bno[2₂]\b", text, re.IGNORECASE) else [checks.NAMES[pollutant]]
    if not known and (before := places.find(last)):
        added.append("in " + " and ".join(before))
    if _LAST_YEAR.search(text):
        if then and then["y"]:
            text, now = _LAST_YEAR.sub(f"{then['m']} {int(then['y']) - 1}", text), then
        else:
            added.append("compared")
    elif now and not now["y"] and then and then["y"]:
        text = f"{text[:now.end('m')]} {then['y']}{text[now.end('m'):]}"
    if not now and then and "compared" not in added:
        added.append(f"in {then['m']} {then['y'] or ''}".strip())
    elif not now and (day := re.search(r"\b20\d\d-\d\d-\d\d\b|\b\d{1,2} [A-Za-z]{3,9} 20\d\d\b", last)) and "compared" not in added:
        added.append(f"on {day[0]}")
    return " ".join([text, *added])


def follow_up(text: str, state: dict[str, Any]) -> str:
    """A short message that only makes sense after the one before: "in hindi", "and 50%?", "the day before"."""
    if (m := _ONLY_LANGUAGE.match(text)) and state.get("last_query"):
        return f"{re.sub(r'(?: in (?:hindi|marathi|english))+$', '', state['last_query'])} in {_LANGUAGE[m[1].lower()]}"
    if (m := _ONLY_PERCENT.match(text)) and state.get("last_cut"):
        return state["last_cut"].format(percent=m[1])
    day = state.get("observation_date")
    if day and not _AHEAD.search(text) and not re.search(r"\d", text):
        for pattern, step in ((_DAY_BEFORE, -1), (_DAY_AFTER, 1)):
            if pattern.search(text):
                return pattern.sub(f"on {date.fromisoformat(day) + timedelta(days=step)}", text)
    return _same_subject(text, state.get("last_query") or "")
