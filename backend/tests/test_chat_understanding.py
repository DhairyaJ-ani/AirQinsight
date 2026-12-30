"""Freely worded chat questions: dates in words, and what is asked for by meaning."""

from datetime import UTC, datetime, timedelta

import pytest

from app.agent.parser import _detect_date, _detect_hours, _detect_intent, parse_intent
from app.agent.understanding import _model

# None of these sentences is an example in understanding.EXAMPLES
QUESTIONS = {
    "analysis": ["tell me abt stats on mumbai, at 23 nov 2025", "tell me abt stats on mumbai, at 23 nov 2025 abt no2",
                 "how bad was the pollution in Mumbai on 5 November 2025?", "mumbai no2 numbers 12 dec 2025 pls",
                 "hey can u tell me the pollution reading of mumbai for 14 nov 2025", "is the no2 in delhi above the legal limit",
                 "was the air clean in mumbai on Nov 20, 2025", "can my kids play outside in Mumbai today?"],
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
