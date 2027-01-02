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
        "details about the city",
        "how many people breathe polluted air in the city", "why is no2 high in the city", "status of the city",
        "the city air", "tell me the pollution reading of the city", "no2 in the city", "nitrogen dioxide values in the city", "was it a bad air day in the city",
        "how much no2 was in the city", "check the city for me", "did the city cross the limit", "the city pollution data",
        "is the city polluted", "how does the city compare with the limits",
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
        "who is this famous person", "sing me a song", "what is two plus two", "best restaurants nearby", "who will win the ipl", "which day of the week was it", "book me a cab",
        "tell me about a celebrity", "latest news", "play music",
    ],
    "faq:about": ["who made this", "why does this project matter", "what is airq insight", "what problem does this solve", "which sustainable development goals does this support", "which sdgs does this project support", "un sdg goals",
                  "who is this for", "how is this different from other air quality apps", "what is the social impact of this project"],
    "faq:no2": ["what is no2", "what is nitrogen dioxide", "difference between no2 and nox", "tell me about nitrogen dioxide gas", "where does no2 come from in general"],
    "faq:health": [
        "is no2 harmful", "what does no2 do to your health", "health effects of nitrogen dioxide",
        "who is most at risk from air pollution", "does no2 cause asthma", "can pollution damage the lungs",
        "is chest pain a symptom of pollution exposure", "does pollution cause breathing trouble", "my eyes are burning, is it the pollution", "is the smog giving me a headache",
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
        "how was the model validated", "what is the rmse and correlation with cpcb stations", "how good is the satellite map", "is the map proof that my area is safe",
    ],
    "faq:papers": [
        "which published papers is this based on",
        "how do I cite this data", "is this peer reviewed", "what licence does the data have",
        "what are the data sources and licences",
        "references for the method",
        "where does the data come from",
    ],
    "faq:grap": ["what is GRAP", "what is banned under GRAP stage 4", "is the graded response action plan active"],
    "faq:years": [
        "is the air better than last year", "compare 2025 and 2026 in the city", "did no2 go up or down since last year",
        "has pollution in the city improved over the years",
    ],
    "faq:exposed": [
        "which communities are most exposed", "where are the most exposed people in the city", "which neighbourhoods suffer the most from no2",
        "who breathes the worst air in the city", "which vulnerable groups live in polluted areas",
    ],
    "faq:rank": [
        "which is the cleanest neighbourhood in the city", "which part of the city has the best air", "safest area to live in the city",
        "where is the cleanest air in the city",
    ],
    "faq:rain": ["does rain reduce pollution", "is the air cleaner in the monsoon", "does rain wash no2 out of the air"],
    "faq:night": [
        "why is the pollution worse at night", "why is the air bad in the evening", "why is pollution higher in winter",
        "at what time of day is pollution highest",
    ],
    "faq:unknown": [
        "how many people died from pollution in the city", "how many asthma deaths did no2 cause", "how many children got sick from the air",
        "how many people died because of no2 in the city", "prove that this company is guilty", "prove that the power plant is guilty", "is this factory breaking the law",
        "how many years of life are lost to pollution in the city", "which company broke the law",
    ],
    "faq:csv": [
        "where can I get air quality data", "how do I get the air quality data", "I want air quality data for my thesis",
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
        "where should we inspect today in the city",
    ],
    "faq:wards": [
        "which ward has the most traffic pollution", "which ward should get truck checks first", "ward wise vehicle emissions", "which wards have the most truck pollution",
        "traffic emissions by ward in the city", "compare the wards by nox emissions",
    ],
    "faq:measures": [
        "what can the municipal corporation do to reduce no2", "what can the bmc do to reduce no2", "which measure reduces pollution the most",
        "does cutting traffic help more than closing the power plant", "how can the city lower its no2 levels",
        "what policies would clean the air in the city", "best way to reduce pollution in the city",
    ],
    "faq:personal": [
        "is it safe to go outside in the city", "can I go jogging in the city", "is it safe to go for a run in the city today",
        "can children play outside in the city", "is it safe for kids to play outside today", "can old people go outside in the city",
        "I have asthma, can I go outside", "I am pregnant and live in the city, is the air safe for me", "is the air safe for my baby",
        "is it safe for copd patients today",
        "should children play outside when pollution is high",
        "advice for pregnant women and pollution",
        "what should heart patients do on bad air days",
        "health advice for my elderly parents",
    ],
}

ALSO_ABOUT_A_PLACE = {"faq:rain", "faq:rank", "faq:night", "faq:accuracy", "faq:papers", "faq:csv", "faq:priority", "faq:personal", "faq:wards", "faq:measures", "faq:years", "faq:unknown", "faq:exposed"}  # "which wards of Mumbai first?"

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
    "faq:shares": (  # numbers: ml_engine/simulator/scenarios.py SECTOR_SHARES
        "**Where Mumbai city's NOₓ (NO₂ and NO) is emitted**\n"
        "- Power plant, Trombay: **33.4%**\n- Vehicles: **27.1%** (heavy diesel vehicles alone 15.5%)\n- Cooking fuel in homes: **17.8%**\n"
        "- Refineries, chemical and fertiliser plants: **14.7%**\n- Aircraft: **3.9%** (our correction)\n- Smaller industry and other: **3.1%**\n\n"
        "These are shares of what is **emitted**. In the air people breathe, vehicles count most: in the study's model they alone reach 215 µg/m³ of NOₓ "
        "at their worst spot, large industry 63, homes and other small sources 54. These peaks are at different spots, so they do not add up.\n\n"
        "Source: [NEERI and IIT Bombay for MPCB](https://www.mpcb.gov.in/sites/default/files/inline-files/Final_SA%20%26%20EI%20Report_Mumbai.pdf), final report, December 2023, Tables 3.36 and 5.5. It covers Mumbai city only. **Our correction:** the study's total leaves out aircraft, and its aircraft table swaps international and domestic flights. We counted them again with the [Airports Authority of India's flight numbers](https://www.aai.aero/sites/default/files/traffic-news/Mar2K19Annex2.pdf), about 5,800 kg a day, so these shares differ a little from the printed ones (power plant 34.8%, vehicles 28.2%).\n\n"
        "For one place, pin it on the map: the panel shows what moves NO₂ in that 250 m cell."
    ),
    "faq:about": (
        "**AirQ Insight turns satellite maps and station readings into evidence that a person can act on.**\n\n"
        "**The problem:** most places have no air monitor. Of the 25 Mumbai neighbourhoods I know, 9 have no CPCB station with usable NO₂ readings within 2 km. An officer still has to decide where to look first.\n\n"
        "**What is different:** other tools mostly show how bad the air is. I put together a case file for one place and day: what was measured, which sites to check, what speaks against them, "
        "what a cut would change, and a note that an officer can sign. I also say when I do not know.\n\n"
        "**UN goals:** [11.6](https://sdgs.un.org/goals/goal11), cleaner air in cities, and [3.9](https://sdgs.un.org/goals/goal3), fewer illnesses and deaths from polluted air.\n\n"
        "**Not proven yet:** no office uses it so far, so I cannot claim that it has improved the air or anyone's health.\n\n"
        "Made by team Poyon Oil from Maharashtra for Hack for Social Cause, VBYLD 2027."
    ),
    "faq:no2": (
        "**Nitrogen dioxide (NO₂)** is a reddish-brown gas made mostly when fuel is burned: vehicles, power plants, "
        "factories and diesel generators. It lasts only a few hours in the air, so it stays close to its source, which "
        "makes it a good sign of traffic and industrial pollution.\n\n**NOₓ** is NO₂ together with nitric oxide (NO). Engines and chimneys emit mostly NO, which turns into NO₂ in the air. "
        "So emissions are counted as NOₓ, while the health limits are for NO₂.\n\nAsk *\"stats for Mumbai on 23 Nov 2025\"* to see real values."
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
        "estimate ground-level NO₂ on a grid of about 250 m, adjusted to CPCB stations.\n"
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
        "- Station readings: CPCB and state boards, through OpenAQ.\n- Weather: ERA5-Land (ECMWF / Copernicus).\n- Other pollutants: CAMS, through Open-Meteo.\n- Weather forecasts for Delhi's PM2.5 forecast: Open-Meteo (DWD ICON).\n\n"
        "**This tool itself has no published paper.** Sources, licences and how to cite it are in `DATASET_CARD.md`."
    ),
    "faq:grap": (
        "**GRAP's fixed stages 1 to 4 belong to Delhi and the area around it.** The Commission for Air Quality Management decides them there. I found no \"stage 3\" for Mumbai.\n\n"
        "**In Mumbai the BMC acts area by area.** From press reports of November and December 2025:\n"
        "- The commissioner said that not all GRAP-4 measures apply to Mumbai.\n"
        "- **First:** water misting, deep cleaning of roads, and action against polluting bakeries, units and building sites that break the rules.\n"
        "- **If the AQI stays above 200:** building work stops in the worst areas. In December 2024 that was Borivali East and Byculla, for about a week.\n"
        "- The reports name no ban on cars and no closed schools in Mumbai.\n\n"
        "**I cannot see what is in force today.** Ask the BMC before you act on this. The AQI is also not the same number as the µg/m³ in my answers.\n\n"
        "Sources: [Free Press Journal, 24 Nov 2025](https://www.freepressjournal.in/mumbai/mumbai-news-mazgaon-records-aqi-above-300-bmc-likely-to-implement-complete-ban-on-construction-activities-under-grap-iv), "
        "[News On AIR on Delhi, 12 Nov 2025](https://www.newsonair.gov.in/delhi-enters-severe-pollution-stage-caqm-imposes-strict-stage-iii-grap-measures)"
    ),
    "faq:years": (
        "**Mumbai, this year against last year** (1 November to 20 December, the {years_n} CPCB stations that measured in both)\n"
        "- 2025: **{years_before:.0f} µg/m³** of NO₂ on average\n- 2026: **{years_after:.0f} µg/m³**\n\n"
        "Two seasons are too few to call it a trend; weather alone can cause this. Do not use the map for this question: "
        "it went from {years_map_before:.0f} to {years_map_after:.0f} over the same days and stations."
    ),
    "faq:exposed": (
        "**Where measured NO₂ was high most often** (CPCB stations in Mumbai, days above the 24-hour limit of 80 µg/m³)\n{priorities}\n\n"
        "People who live, work or go to school near these stations are the ones we can show to be exposed. Three limits:\n"
        "- Places without a station are not in this list, and our map cannot rank neighbourhoods.\n- We have no data on income, housing or health, so we cannot say which community is hurt most.\n"
        "- For the number of residents above the limits on one day, add a date: *\"Mumbai on 23 Nov 2025\"*."
    ),
    "faq:unknown": (
        "**I cannot know this.** This tool holds air measurements, satellite maps and model estimates. It has no hospital, death or legal records, "
        "and a map cannot prove what made one person ill or who broke a rule. For health figures, ask the city's health department or see published health studies."
    ),
    "faq:csv": (
        "You can download:\n- **CSV** of every station day: CPCB value, map value, error, source and run: open `/accuracy` and press *Download evidence*, "
        "or call `/api/v1/evidence/csv`.\n- **GeoTIFF** of the ground-level map with its typical error: `/api/v1/evidence/geotiff?date=2026-12-19`.\n- **GeoTIFF** of the satellite column: `/api/v1/historical/{{dataset}}/{{pollutant}}/{{date}}/geotiff`.\n- **All API calls**: `/docs` on the backend."
    ),
    "faq:priority": (
        "**Where to look first** (CPCB stations in Mumbai with the most days above the 24-hour NO₂ limit of 80 µg/m³)\n{no2_now}{priorities}\n\n"
        "These are measurements, not the map. A high station does not prove which site causes it, and places without a station are not in this list. "
        "For the hours ahead, ask *\"NO2 forecast for Mumbai\"*; for traffic by ward, *\"which ward has the most traffic pollution\"*."
    ),
    "faq:wards": (  # MPCB report, Table 3.28; heavy diesel / total
        "**Mumbai wards with the most NOₓ from vehicles** (kg a day; in brackets the part from heavy diesel vehicles)\n"
        "1. S (Bhandup, Vikhroli, Powai): **4,030** (64%)\n2. R/S (Kandivali): **2,699** (64%)\n3. R/C (Borivali): **2,686** (62%)\n"
        "4. K/W (Andheri West): **2,680** (54%)\n5. L (Kurla): **2,565** (63%)\n6. K/E (Andheri East): **2,529** (53%)\n\n"
        "Lowest of the 24 wards: C (180) and B (184). These are calculated **emissions**, not readings, and larger wards have more roads. "
        "Use them to choose where to check trucks; use a CPCB station or a sensor to see what people breathe.\n\n"
        "Source: [NEERI and IIT Bombay for MPCB](https://www.mpcb.gov.in/sites/default/files/inline-files/Final_SA%20%26%20EI%20Report_Mumbai.pdf), final report, December 2023, Table 3.28."
    ),
    "faq:measures": (  # MPCB report, Tables 6.1 and 6.3, "BaU Now" and "Priority I"
        "**What would lower NOₓ in Mumbai most** (the official study's own model: yearly NOₓ at each source's worst spot, µg/m³)\n"
        "- All short-term measures together: 245 → **164** (-33%)\n- Traffic measures: 233 → **156** (-77)\n"
        "- Homes, hotels, bakeries, open burning: 57 → **38** (-19)\n- Power plant and large industry: 44 → **29** (-15)\n\n"
        "Traffic measures give the largest drop: half of private buses and cabs on CNG, 10% electric, 50% more public transport, "
        "signals in step on main roads, and 70% of vehicles over 15 years old off the road. For industry: cleaner fuel, and half of the power plant's coal replaced by gas.\n\n"
        "The spots differ, so the parts do not add up. It is a model, not a measured result, and it read too high at most of its test sites. "
        "To try your own percentages, use the What-If Simulator.\n\n"
        "Source: [NEERI and IIT Bombay for MPCB](https://www.mpcb.gov.in/sites/default/files/inline-files/Final_SA%20%26%20EI%20Report_Mumbai.pdf), final report, December 2023, Tables 6.1 and 6.3."
    ),
    "faq:rank": (
        "**I cannot rank neighbourhoods from clean to dirty.** The map follows good and bad days, but it does not tell places apart reliably, and most places have no CPCB station.\n\n"
        "What was measured: the stations in Mumbai with the most days above the 24-hour NO₂ limit of 80 µg/m³\n{priorities}\n\n"
        "A place that is not in this list may simply have no station."
    ),
    "faq:rain": (
        "**Yes, mostly for dust.** Rain washes particles (PM2.5 and PM10) out of the air. It removes much less NO₂, because that gas dissolves poorly in water.\n\n"
        "In the monsoon, stronger sea wind also carries the city's fumes away. The air can get worse again soon after the rain stops, because the sources keep running.\n\n"
        "This is general knowledge, not a result of ours: our maps cover November and December, which have little rain in Mumbai."
    ),
    "faq:night": (
        "**Why the air is often worse in the evening, at night and in winter**\n"
        "- **Less mixing:** by day the sun warms the ground and the air mixes upwards. After sunset, and on cool winter days, the air near the ground is shallow and still, so the same fumes stay in less air.\n"
        "- **Evening traffic** adds to it at the same hours.\n\n"
        "An example from our data: in Nov-Dec of 2025 and 2026 the CPCB station in Andheri East was furthest above the typical Mumbai station from 17:00 to 22:00.\n\n"
        "The satellite passes once a day, around 13:30, so our map misses these hours. Use station readings for them."
    ),
    "faq:unit": (
        "**Our mobile sensor unit: one test drive so far, and it found no hotspot.**\n"
        "- **Drive:** Sion to Chembur on the evening of 1 January 2027, three trips, about 21 km, 1,980 readings with a location.\n"
        "- **Result:** once the effects of speed and sensor drift were removed, no stretch of road was higher in all three trips.\n"
        "- **Limit:** the unit is **not calibrated yet**, so it shows differences along the road in %, never µg/m³, and it also reacts to other gases.\n"
        "- **Next:** several days beside an official CPCB station, with a pass rule fixed beforehand.\n\n"
        "To see it, open the map, choose 1 January 2027 and turn on *Our Mobile Unit*."
    ),
    "faq:personal": (
        "**First check fine dust (PM2.5):** it matters most for asthma, COPD, heart disease, children, pregnancy and older people.\n{pm25_now}{pm25_next}"
        "**Average of the last 24 hours**\n- **Up to 15 µg/m³** (WHO guideline): normal activity.\n- **15 to 60 µg/m³** (above WHO, within the CPCB limit): people at risk should do less hard exercise near traffic and watch for symptoms.\n"
        "- **Above 60 µg/m³** (above the CPCB limit): people at risk should stay indoors when possible; children should play inside; a well-fitting N95 helps against dust, not against gases.\n\n"
        "Keep prescribed medicine or an inhaler with you. **Trouble breathing, chest pain or blue lips: call 108 or go to a hospital now.**\n\n"
        "This is general information, not reviewed by a doctor yet, and does not replace your own doctor's advice."
    ),
}


NOW = {
    "en": "**{city}, 24 hours up to {until}:** {mean:.0f} µg/m³ on average at {n} CPCB stations, {over} of them above {limit}. Highest: {top}.\n\n",
    "hi": "**{city}, {until} तक के 24 घंटे:** {n} CPCB स्टेशनों का औसत {mean:.0f} µg/m³, इनमें से {over} {limit} से ऊपर। सबसे ज़्यादा: {top}।\n\n",
    "mr": "**{city}, {until} पर्यंतचे 24 तास:** {n} CPCB स्टेशनांची सरासरी {mean:.0f} µg/m³, त्यांपैकी {over} {limit} च्या वर. सर्वाधिक: {top}.\n\n",
}


LIVE = ("Mumbai", "Delhi")  # cities with live CPCB readings


NO_LIVE = {
    "en": "**I have no live readings for {city}** (only for Mumbai and Delhi). See CPCB's Sameer app for a station near you.\n\n",
    "hi": "**{city} की लाइव रीडिंग मेरे पास नहीं है** (केवल मुंबई और दिल्ली की)। अपने पास के स्टेशन के लिए CPCB का Sameer ऐप देखें।\n\n",
    "mr": "**{city} चे लाइव्ह रीडिंग माझ्याकडे नाही** (फक्त मुंबई आणि दिल्लीचे). जवळच्या स्टेशनसाठी CPCB चे Sameer अॅप पहा.\n\n",
}


def _now(pollutant: str, limit: int, language: str, city: str) -> str:
    """The last 24 hours at the CPCB stations of ``city`` as one line; nothing when there are no live readings of it."""
    if city not in LIVE:
        return NO_LIVE.get(language, NO_LIVE["en"]).format(city=city) if city else ""
    from app.agent.parser import CITY_BBOXES
    from app.services.station_forecast_service import last_day

    try:
        day = last_day(tuple(map(float, CITY_BBOXES[city.lower()]["bbox"].split(","))), pollutant)
    except Exception as exc:  # noqa: BLE001 - the advice must be given without the readings too
        log.warning("No live %s readings for the answer: %s", pollutant, exc)
        return ""
    if not day:
        return ""
    stations = day["stations"]
    return NOW.get(language, NOW["en"]).format(
        city=city, until=day["until"], mean=day["mean"], n=len(stations), limit=limit, over=sum(s["mean"] > limit for s in stations),
        top=", ".join(f"{s['name']} ({s['mean']:.0f})" for s in stations[:3]))


def answer_text(answer: str, language: str = "en", city: str = "") -> str:
    """Fill in the numbers, which come from station readings and never from the text."""
    from ml_engine.report import accuracy

    if "{" not in answer:
        return answer
    years = accuracy.years() if "{years" in answer else {}
    return answer.format(accuracy=accuracy.as_text(), priorities=accuracy.priorities_text(), **years,
                         pm25_next=f"For the hours ahead, ask *\"PM2.5 forecast for {city or 'Mumbai'}\"*.\n\n" if city in ("", *LIVE) else "",
                         no2_now=_now("no2", 80, language, city or "Mumbai") if "{no2_now}" in answer else "",
                         pm25_now=_now("pm25", 60, language, city) if "{pm25_now}" in answer else "")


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
