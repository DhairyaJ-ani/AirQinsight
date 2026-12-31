"""What a freely worded question asks for, by meaning rather than keywords.

A small sentence transformer (all-MiniLM-L6-v2, English, ~90 MB, runs on the CPU without a key) turns the question
and the EXAMPLES below into vectors; the closest examples decide. To teach it something new, add an example.
Hindi and Marathi questions use a multilingual model (~470 MB, loaded at the first such question) with the same examples.
"""

from __future__ import annotations

import logging
import threading
from functools import lru_cache

import numpy as np

from app.agent.indic import is_indic

log = logging.getLogger("agent.understanding")
_loading = threading.Lock()  # two first questions at once must not both load the model

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MULTILINGUAL_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MIN_SCORE = 0.45  # below this the question is not close to anything known

# Cities are replaced by "the city" and dates are removed before comparing, so examples hold neither.
EXAMPLES: dict[str, list[str]] = {
    "analysis": [
        "tell me the stats for the city", "give me the numbers for the city", "how is the air quality in the city",
        "how polluted is the city", "what was the no2 level in the city", "summary of air pollution in the city",
        "is the air bad in the city", "what is the average no2", "how much no2 was there", "is the city within the limit",
        "is it safe to go outside in the city", "can I go jogging in the city", "details about the city",
        "how many people breathe polluted air in the city", "why is no2 high in the city", "status of the city",
        "the city air", "tell me the pollution reading of the city", "no2 in the city", "nitrogen dioxide values in the city", "was it a bad air day in the city",
        "how much no2 was in the city", "check the city for me", "did the city cross the limit", "the city pollution data",
        "is the city polluted", "can children or old people go outside in the city", "how does the city compare with the limits",
        "what was the aqi in the city", "explain the pollution in the city", "how clean was the air",
    ],
    "forecast": [
        "what will the air be like tomorrow in the city", "will pollution get worse in the city",
        "how will no2 change in the coming hours", "is the air going to improve", "expected no2 tonight",
        "will it be safe to go out tomorrow morning", "what should we expect next week",
        "no2 over the next hours in the city", "is the city air going to get cleaner in the next few hours",
        "the coming day in the city", "how will the air look later today",
    ],
    "hotspot": [
        "which area is the most polluted in the city", "where is the worst air in the city",
        "what is causing the pollution in the city", "who is responsible for the pollution",
        "which places have the highest no2", "where does the no2 come from in the city",
        "where is no2 highest in the city", "dirtiest neighbourhoods of the city", "worst affected localities",
        "who is polluting the city", "who emits the most in the city", "top worst spots in the city",
        "which neighbourhood should I avoid in the city",
        "what makes the air so bad in the city",
    ],
    "downscale": [
        "show me the city", "show no2 across the city as a picture", "I want to see the pollution over the city",
        "visualise the air quality of the city", "display the no2 layer",
        "draw a picture of no2 over the city", "let me see the pollution in the city", "picture of the city pollution",
    ],
    "report": [
        "I need something official to submit to the government", "give me a file I can download and share",
        "prepare a write-up for the city", "make a printable summary",
        "paperwork for the pollution board about the city", "a document I can print for the city", "official letter about the city",
    ],
    "help": ["what can you do", "how do I use this", "what can I ask you", "what are you for", "who are you", "I am new here", "how do I start"],
    "greeting": ["hello there", "good to see you", "what's up", "how are you", "thank you", "thanks a lot", "bye"],
    "off_topic": [
        "tell me a joke", "who won the cricket match", "write a poem", "what is the capital of france",
        "give me a recipe", "write python code", "recommend a movie", "what is the stock price", "do my homework",
        "who is the prime minister", "translate this sentence", "book a flight", "what is the time",
        "tell me something funny", "who won the world cup", "write an essay about a famous author", "who is this actor",
        "how do I cook rice", "solve this maths problem", "fix my computer",
        "who is this famous person", "sing me a song", "what is two plus two", "best restaurants nearby", "book me a cab",
        "tell me about a celebrity", "latest news", "play music",
    ],
    "faq:no2": ["what is no2", "what is nitrogen dioxide", "tell me about nitrogen dioxide gas", "where does no2 come from in general"],
    "faq:health": [
        "is no2 harmful", "what does no2 do to your health", "health effects of nitrogen dioxide",
        "who is most at risk from air pollution", "does no2 cause asthma", "can pollution damage the lungs",
    ],
    "faq:protect": ["how can I protect myself from pollution", "should I wear a mask", "tips to reduce exposure to bad air"],
    "faq:limits": [
        "what is the safe limit for no2", "what is the cpcb limit", "what does the who recommend for no2",
        "what is naaqs", "how much no2 is allowed",
    ],
    "faq:method": [
        "how does this work", "how do you calculate these numbers", "what is downscaling", "what model do you use",
        "how does the forecast work", "where do you get the data from", "which satellite is used", "how accurate is this",
        "how accurate are the maps", "how is the report made", "can I trust these values",
    ],
    "faq:dates": ["which dates do you have data for", "what cities do you cover", "what data is available", "how recent is the data"],
    "faq:accuracy": [
        "how accurate is the map",
        "what is the uncertainty of the map and how was it validated",
        "can I trust differences between neighbourhoods",
        "how reliable are these numbers",
        "what is the error of the model against ground stations",
        "how was the model validated",
    ],
    "faq:papers": [
        "which published papers is this based on",
        "how do I cite this data",
        "what are the data sources and licences",
        "references for the method",
        "where does the data come from",
    ],
    "faq:csv": [
        "export the data as csv with sources",
        "download the data for my research",
        "can I get the raw data as geotiff or netcdf",
        "is there an api",
        "give me a csv of station readings and map values",
    ],
    "faq:priority": [
        "I am a ward officer, which places should we inspect first",
        "where should we send inspectors first",
        "which wards need action first",
        "which stations exceed the limit most often",
        "list priority places for the municipal corporation",
    ],
    "faq:personal": [
        "I have asthma, can I go outside",
        "is it safe for copd patients today",
        "should children play outside when pollution is high",
        "advice for pregnant women and pollution",
        "what should heart patients do on bad air days",
        "health advice for my elderly parents",
    ],
}

ALSO_ABOUT_A_PLACE = {"faq:accuracy", "faq:papers", "faq:csv", "faq:priority", "faq:personal"}  # "which wards of Mumbai first?"

# Wordings the multilingual model does not match to the English examples well enough
INDIC_EXAMPLES: dict[str, list[str]] = {
    "hotspot": [
        "the city में प्रदूषण कौन फैलाता है", "the city में प्रदूषण का कारण क्या है", "सबसे गंदी हवा कहाँ है",
        "the city सर्वात जास्त प्रदूषण कुठे आहे", "the city प्रदूषणाचे कारण काय आहे", "सर्वात खराब हवा असलेला भाग",
        "the city में प्रदूषण किसकी वजह से है",
    ],
    "faq:protect": ["प्रदूषण से बचने का तरीका", "प्रदूषण से कैसे बचें", "मास्क पहनना चाहिए क्या"],
    "help": ["मैं क्या पूछ सकता हूं", "आप क्या कर सकते हैं"],
    "off_topic": ["तुम्हारा नाम क्या है", "आज मैच कौन जीता", "खाना कैसे बनाएं"],
    "analysis": ["the city में कितना प्रदूषण है", "the city की हवा कैसी है", "the city हवा कशी आहे", "the city किती प्रदूषण आहे"],
}

ANSWERS: dict[str, str] = {
    "faq:shares": (  # numbers: site_evidence.CITY_SHARES
        "**Where Mumbai city's NOₓ (NO₂ and NO) is emitted**\n"
        "- Power plant, Trombay: **34.8%**\n- Vehicles: **28.2%** (heavy diesel vehicles alone 16.1%)\n- Cooking fuel in homes: **18.5%**\n"
        "- Refineries, chemical and fertiliser plants: **15.3%**\n- Smaller industry and other: **3.2%**\n\n"
        "These are shares of what is **emitted**. In the air people breathe, vehicles count most: in the study's model they alone reach 215 µg/m³ of NOₓ "
        "at their worst spot, large industry 63, homes and other small sources 54. These peaks are at different spots, so they do not add up.\n\n"
        "Source: [NEERI and IIT Bombay for MPCB](https://www.mpcb.gov.in/sites/default/files/inline-files/Final_SA%20%26%20EI%20Report_Mumbai.pdf), final report, December 2023, Tables 3.36 and 5.5. It covers Mumbai city only.\n\n"
        "For one place, pin it on the map: the panel shows how much NO₂ there rises with the wind from each listed site."
    ),
    "faq:no2": (
        "**Nitrogen dioxide (NO₂)** is a reddish-brown gas made mostly when fuel is burned: vehicles, power plants, "
        "factories and diesel generators. It lasts only a few hours in the air, so it stays close to its source, which "
        "makes it a good sign of traffic and industrial pollution.\n\nAsk *\"stats for Mumbai on 23 Nov 2025\"* to see real values."
    ),
    "faq:health": (
        "NO₂ irritates the airways. High levels can cause coughing and trigger **asthma** attacks, and long exposure is "
        "linked to weaker lungs and more chest infections. **Children, older people, and anyone with asthma, COPD or "
        "heart disease** are most at risk.\n\nThis is general information, not medical advice."
    ),
    "faq:protect": (
        "On high-NO₂ days:\n- Stay away from busy roads, and exercise in parks or side streets.\n"
        "- Avoid being outdoors in the morning and evening rush hours.\n- Keep windows facing traffic closed at those times.\n"
        "- If you have asthma, keep your inhaler with you.\n\nOrdinary dust masks and N95s do **not** stop NO₂, because it is a gas; "
        "they only help with particles."
    ),
    "faq:limits": (
        "Limits for NO₂ in outdoor air:\n- **India (CPCB / NAAQS):** 80 µg/m³ over 24 hours, 40 µg/m³ over a year\n"
        "- **WHO (2021):** 25 µg/m³ over 24 hours, 10 µg/m³ over a year\n\nAsk about a city and a date and I'll compare it with both."
    ),
    "faq:method": (
        "1. **Satellite:** Sentinel-5P measures NO₂ in the whole air column, in cells of several kilometres.\n"
        "2. **Cloud gaps:** hidden cells are filled with an estimate.\n"
        "3. **Downscaling:** a machine-learning model adds weather, roads, buildings, night lights and power plants to "
        "estimate ground-level NO₂ on a finer grid, adjusted to CPCB stations.\n"
        "4. **Forecast:** Mumbai and Delhi have live forecasts from station readings; past days use a wind-drift model.\n\n"
        "The maps are **model estimates**, not measurements at every street."
    ),
    "faq:dates": (
        "Ready to use now: **Mumbai, 1 November to 31 December 2025 and 1 November to 20 December 2026**. Live station forecasts cover **Mumbai and Delhi**.\n\n"
        "Other cities and dates can be requested, but their satellite data has to be downloaded first, which can take several "
        "minutes and may not be available."
    ),
    "faq:accuracy": (
        "**How far you can trust the map**\n{accuracy}\n\n"
        "It is useful for comparing days. It is **not** reliable for comparing neighbourhoods or for declaring an area safe; use a CPCB "
        "station or an on-site measurement for that. The ~250 m is the size of a map cell, not its accuracy.\n\nAll pairs of station and map values: `/accuracy`."
    ),
    "faq:papers": (
        "**Data sources**\n- Satellite NO₂: Copernicus Sentinel-5P TROPOMI, product `COPERNICUS/S5P/OFFL/L3_NO2` (Google Earth Engine).\n"
        "- Station readings: CPCB and state boards, through OpenAQ.\n- Weather: ERA5-Land (ECMWF / Copernicus).\n- Other pollutants: CAMS, through Open-Meteo.\n\n"
        "**This tool itself has no published paper.** Sources, licences and how to cite it are in `DATASET_CARD.md`."
    ),
    "faq:csv": (
        "You can download:\n- **CSV** of every station day: CPCB value, map value, error, source and run: open `/accuracy` and press *Download evidence*, "
        "or call `/api/v1/evidence/csv`.\n- **GeoTIFF** of any day: `/api/v1/historical/{{dataset}}/{{pollutant}}/{{date}}/geotiff`.\n- **All API calls**: `/docs` on the backend."
    ),
    "faq:priority": (
        "**Where to look first** (CPCB stations in Mumbai with the most days above the 24-hour NO₂ limit of 80 µg/m³)\n{priorities}\n\n"
        "These are measurements, not the map. A high station does not prove which site causes it, and places without a station are not in this list. "
        "For today, ask *\"NO2 forecast for Mumbai\"*."
    ),
    "faq:personal": (
        "**First check fine dust (PM2.5):** it matters most for asthma, COPD, heart disease, children, pregnancy and older people. Ask *\"PM2.5 forecast for Mumbai\"* for recent readings.\n\n"
        "**Average of the last 24 hours**\n- **Up to 15 µg/m³** (WHO guideline): normal activity.\n- **15 to 60 µg/m³** (above WHO, within the CPCB limit): people at risk should do less hard exercise near traffic and watch for symptoms.\n"
        "- **Above 60 µg/m³** (above the CPCB limit): people at risk should stay indoors when possible; children should play inside; a well-fitting N95 helps against dust, not against gases.\n\n"
        "Keep prescribed medicine or an inhaler with you. **Trouble breathing, chest pain or blue lips: call 108 or go to a hospital now.**\n\n"
        "This is general information, not reviewed by a doctor yet, and does not replace your own doctor's advice."
    ),
}


def answer_text(answer: str) -> str:
    """Fill in the numbers, which come from the stored station readings and never from the text."""
    from ml_engine.report import accuracy

    if "{" not in answer:
        return answer
    return answer.format(accuracy=accuracy.as_text(), priorities=accuracy.priorities_text())


@lru_cache(maxsize=2)
def _model(name: str = MODEL):
    """(encoder, example labels, example vectors), or None when the model cannot be loaded: keywords still work."""
    try:
        import torch
        from sentence_transformers import SentenceTransformer

        # PyTorch and scikit-learn / XGBoost ship separate OpenMP libraries; on macOS a multi-threaded PyTorch next to
        # them crashes the whole server (segmentation fault)
        torch.set_num_threads(1)

        try:
            encoder = SentenceTransformer(name, device="cpu", local_files_only=True)
        except Exception:  # noqa: BLE001 - not on this computer yet
            log.info("Downloading %s (once)", name)
            encoder = SentenceTransformer(name, device="cpu")
        examples = [(label, text) for source in (EXAMPLES, INDIC_EXAMPLES if name == MULTILINGUAL_MODEL else {})
                    for label, texts in source.items() for text in texts]
        labels = [label for label, _ in examples]
        vectors = encoder.encode([text for _, text in examples], normalize_embeddings=True)
        return encoder, labels, vectors
    except Exception:  # noqa: BLE001
        log.warning("Language model unavailable; the chat understands keywords only", exc_info=True)
        return None


def understand(question: str, about_a_place: bool = False) -> tuple[str | None, float]:
    """(label, score) of the closest meaning; label None when nothing is close or the model is missing.

    ``about_a_place``: the question names a city, so it asks for data, not for general knowledge."""
    with _loading:
        loaded = _model(MULTILINGUAL_MODEL if is_indic(question) else MODEL)
    if loaded is None or not question.strip():
        return None, 0.0
    encoder, labels, vectors = loaded
    similarity = vectors @ encoder.encode(question, normalize_embeddings=True)
    scores = {}
    for label in EXAMPLES:
        if about_a_place and label not in ALSO_ABOUT_A_PLACE and (label.startswith("faq:") or label in ("help", "greeting")):
            continue
        # the best example, steadied by the second best
        first, second = np.sort(similarity[[x == label for x in labels]])[::-1][:2]
        scores[label] = float(0.7 * first + 0.3 * second)
    best = max(scores, key=scores.get)
    return (best if scores[best] >= MIN_SCORE else None), scores[best]
