"""Freely worded chat questions: dates in words, and what is asked for by meaning."""

from datetime import UTC, datetime, timedelta

import pytest

from app.agent.parser import IST, _detect_date, _detect_hours, _detect_intent, parse_intent
from app.agent.understanding import MULTILINGUAL_MODEL, _model

# None of these sentences is an example in understanding.EXAMPLES
QUESTIONS = {
    "analysis": ["tell me abt stats on mumbai, at 23 nov 2025", "tell me abt stats on mumbai, at 23 nov 2025 abt no2",
                 "how bad was the pollution in Mumbai on 5 November 2025?", "mumbai no2 numbers 12 dec 2025 pls",
                 "hey can u tell me the pollution reading of mumbai for 14 nov 2025", "is the no2 in delhi above the legal limit",
                 "was the air clean in mumbai on Nov 20, 2025"],
    "knowledge": ["can my kids play outside in Mumbai today?"],  # health advice, led by today's PM2.5
    "forecast": ["will the air get better in Delhi tomorrow?", "what's the no2 going to be tonight in mumbai"],
    "hotspot": ["which part of Mumbai had the dirtiest air on 5 nov 2025", "what's making the air in mumbai so bad"],
    "report": ["i want an official document to send to the municipality about mumbai"],
    "knowledge": ["is nitrogen dioxide dangerous for kids?", "what's the legal limit of NO2 in India", "how does the forecast work?",
                  "do masks help against no2", "what is downscaling?", "for which days do you have data"],
    "off_topic": ["tell me something funny", "who won the world cup", "write me an essay on shakespeare"],
    "help": ["what are the things you can help me with"],
}


@pytest.mark.parametrize(("text", "expected"), [
    ("stats at 23 nov 2025", "2025-11-23"), ("on Nov 5, 2025", "2025-11-05"), ("the 3rd of December 2025", "2025-12-03"),
    ("23-Nov-2025", "2025-11-23"), ("31 november 2025", None), ("in nov 2025", None), ("5/11/2025", "2025-11-05"),
])
def test_dates_in_words(text, expected):
    assert _detect_date(text) == expected


def test_date_without_a_year_is_the_latest_one():
    past = datetime.now(UTC) - timedelta(days=40)
    assert _detect_date(f"mumbai on {past.day} {past:%B}") == past.strftime("%Y-%m-%d")


def test_keywords_match_whole_words():
    assert _detect_intent("Delhi") == "general_question"  # contains "hi"
    assert _detect_intent("hi") == "greeting"
    assert _detect_hours("Mumbai for 6 hours") == 6


@pytest.mark.parametrize(("expected", "question"), [(k, q) for k, qs in QUESTIONS.items() for q in qs])
@pytest.mark.asyncio
async def test_understands_free_wording(expected, question):
    if _model() is None:
        pytest.skip("language model not available")
    assert (await parse_intent({"user_query": question}))["intent"] == expected


@pytest.mark.asyncio
async def test_follow_ups_keep_the_task():
    after = {"intent": "forecast", "location": "Mumbai"}
    assert (await parse_intent({**after, "user_query": "what about Delhi?"}))["intent"] == "forecast"
    if _model() is not None:
        assert (await parse_intent({**after, "user_query": "tell me a joke"}))["intent"] == "off_topic"


INDIC_QUESTIONS = [  # question, intent, language, place, date
    ("23 नवंबर 2025 को मुंबई की हवा कैसी थी?", "analysis", "hi", "Mumbai", "2025-11-23"),
    ("मुंबई के आंकड़े बताओ २३ नवंबर २०२५", "analysis", "hi", "Mumbai", "2025-11-23"),
    ("23 नोव्हेंबर 2025 रोजी मुंबईची हवा कशी होती?", "analysis", "mr", "Mumbai", "2025-11-23"),
    ("अगले 6 घंटों में मुंबई का no2 कितना होगा", "forecast", "hi", "Mumbai", None),
    ("मुंबई में इतना प्रदूषण क्यों है", "hotspot", "hi", "Mumbai", None),
    ("मुंबईचा अहवाल तयार करा", "report", "mr", "Mumbai", None),
    ("क्या no2 सेहत के लिए खराब है", "knowledge", "hi", None, None),
    ("no2 म्हणजे काय", "knowledge", "mr", None, None),
    ("मुझे एक चुटकुला सुनाओ", "off_topic", "hi", None, None),
    ("mumbai ka no2 kitna tha 23 nov 2025", "analysis", "en", "Mumbai", "2025-11-23"),  # typed in English letters
    ("agle 6 ghante me mumbai ka no2 kitna hoga", "forecast", "en", "Mumbai", None),
    ("mumbai madhe sarvat jast pradushan kuthe aahe", "hotspot", "en", "Mumbai", None),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("question", "intent", "language", "place", "day"), INDIC_QUESTIONS)
async def test_understands_hindi_and_marathi(question, intent, language, place, day):
    if _model(MULTILINGUAL_MODEL) is None:
        pytest.skip("multilingual model not available")
    state = await parse_intent({"user_query": question})
    assert (state["intent"], state["language"], state.get("location"), state.get("observation_date")) == (intent, language, place, day)
    if intent in ("knowledge", "off_topic"):
        assert any("\u0900" <= c <= "\u097f" for c in state["response"])


def test_hindi_kal_is_yesterday_or_tomorrow():
    today = datetime.now(IST)
    assert _detect_date("कल दिल्ली की हवा कैसी थी") == (today - timedelta(days=1)).strftime("%Y-%m-%d")
    assert _detect_date("कल दिल्ली की हवा कैसी रहेगी") == (today + timedelta(days=1)).strftime("%Y-%m-%d")


def test_every_answer_is_translated():
    from app.agent import guard, indic
    from app.agent.understanding import ANSWERS

    for language in ("hi", "mr"):
        assert {*ANSWERS, "general_question"} <= set(indic.ANSWERS[language]) and language in guard.CAN


def test_english_is_not_taken_for_hindi_in_english_letters():
    from app.agent.indic import from_roman

    for text in ("show me the main map for Mumbai", "log the par value", "tell me about the air in Delhi"):
        assert from_roman(text) == text
