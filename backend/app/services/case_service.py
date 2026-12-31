"""A case file for one Mumbai neighbourhood: what was measured, its history, places to check with the evidence for and
against each, whether a drone helps, what a cut would change, and what is still unproven. Stored data only."""

from __future__ import annotations

import functools
import json

import numpy as np

from app.agent import places
from app.agent.translations import translate
from app.models.simulator import SimulatorRunRequest
from app.services import flight_service, site_evidence, upload_data
from app.services.pois_service import CACHE_DIR, _emitting
from app.services.simulator_service import simulate
from ml_engine.report.station_check import VERIFY_KM, nearest

SITE_KM = 8.0  # further away, a site says little about one neighbourhood
SITES = 5
CUTS = ((0.7, 1.0), (1.0, 0.8), (0.7, 0.8))  # (traffic, industry) factors

TEXT = {
    "en": {
        "heads": ("What was measured", "Two years of satellite maps", "Places to check, with the evidence for and against", "Is a drone needed?",
                  "What a cut would change here", "Before anyone acts"),
        "over": "- That day it was **above the limit** of 80 µg/m³ here.",
        "no_history": "- Too few clear days for a pattern.",
        "sites": "These are clues from two years of wind and satellite maps, not proof and not shares of the pollution.",
        "none": "- No named industrial site is mapped within {km:.0f} km.",
        "closed": "- Restricted sites (defence, nuclear) are left out of this list.",
        "site": "- **{name}** ({km:.1f} km {side}): {why}",
        "near": "**cannot tell.** It is closer than one satellite cell (3.9 km), so the maps cannot separate the two. Check it on the ground.",
        "rare": "**speaks against it.** The wind seldom comes from there when the satellite passes.",
        "few": "**cannot tell.** Too few clear days with wind from there.",
        "supports": "**speaks for it.** With wind from there NO₂ here was {p}% higher, in both years, and the site's own cell is usually dirtier too.",
        "possible": "**weak sign.** With wind from there NO₂ here was {p}% higher, in both years, but the site's own cell does not stand out.",
        "unclear": "**no clear sign.** Wind from there makes no difference that holds in both years.",
        "against": "**speaks against it.** With wind from there the air here was {p}% cleaner.",
        "cell": "- **In this 250 m cell** our model estimates {value:.0f} µg/m³ that day. What moves it from the average of {average:.0f}: {rows}.",
        "no_flight": "**No flight needed.** {why}",
        "closed_flight": "**No flight suggested.** {why}",
        "station": "The CPCB station {station} is {km} km away and measured that day, so look for the source on the ground.",
        "cloudy": "Clouds hid this place from the satellite that day, so there is no fresh sign to follow.",
        "usual": "This place is not usually dirtier than its surroundings.",
        "lower": "The satellite saw less NO₂ here than the city's median that day.",
        "restricted": "The satellite cell holds a restricted site, so a drone may not be proposed here.",
        "cut": "- **{what}:** {change:+.1f} µg/m³ ({pct:+.0f}%)",
        "traffic": "Traffic −{p}%", "industry": "Industry −{p}%",
        "cut_note": "Rough estimate: it uses the city's 2023 emission shares, not this street's.",
        "steps": ("- Visit the places above that speak for it or cannot be told apart, and note what was running and when.",
                  "- Measure on the spot, also in the evening: the satellite passes once a day, around 13:30, and high readings mostly come at night.",
                  "- This file shows where to look. It does not prove who is responsible, so it is not enough for a notice or a fine."),
    },
    "hi": {
        "heads": ("क्या मापा गया", "दो साल के उपग्रह नक्शे", "जाँचने की जगहें, पक्ष और विपक्ष के सबूत के साथ", "क्या ड्रोन चाहिए?",
                  "कटौती से यहाँ क्या बदलेगा", "कार्रवाई से पहले"),
        "over": "- उस दिन यहाँ मात्रा 80 µg/m³ की **सीमा से ऊपर** थी।",
        "no_history": "- पैटर्न के लिए साफ़ दिन बहुत कम हैं।",
        "sites": "ये दो साल की हवा और उपग्रह नक्शों से मिले संकेत हैं, सबूत या प्रदूषण का हिस्सा नहीं।",
        "none": "- {km:.0f} km के अंदर नक्शे पर कोई नामित औद्योगिक जगह नहीं है।",
        "closed": "- प्रतिबंधित जगहें (रक्षा, परमाणु) इस सूची में नहीं हैं।",
        "site": "- **{name}** ({km:.1f} km {side}): {why}",
        "near": "**कह नहीं सकते।** यह एक उपग्रह खाने (3.9 km) से भी पास है, इसलिए नक्शे दोनों को अलग नहीं कर सकते। मौके पर जाँचें।",
        "rare": "**विपक्ष में।** उपग्रह के गुज़रने के समय हवा वहाँ से कम ही आती है।",
        "few": "**कह नहीं सकते।** वहाँ से हवा वाले साफ़ दिन बहुत कम हैं।",
        "supports": "**पक्ष में।** वहाँ से हवा आने पर यहाँ NO₂ {p}% ज़्यादा था, दोनों सालों में, और उस जगह का अपना खाना भी आमतौर पर ज़्यादा गंदा है।",
        "possible": "**कमज़ोर संकेत।** वहाँ से हवा आने पर यहाँ NO₂ {p}% ज़्यादा था, दोनों सालों में, पर उस जगह का अपना खाना अलग नहीं दिखता।",
        "unclear": "**साफ़ संकेत नहीं।** वहाँ की हवा से ऐसा फ़र्क नहीं पड़ता जो दोनों सालों में दिखे।",
        "against": "**विपक्ष में।** वहाँ से हवा आने पर यहाँ की हवा {p}% ज़्यादा साफ़ थी।",
        "cell": "- **इस 250 m खाने में** हमारे मॉडल का अनुमान उस दिन {value:.0f} µg/m³ है। औसत {average:.0f} से इसे क्या बदलता है: {rows}।",
        "no_flight": "**उड़ान ज़रूरी नहीं।** {why}",
        "closed_flight": "**उड़ान का सुझाव नहीं।** {why}",
        "station": "CPCB स्टेशन {station} {km} km दूर है और उस दिन माप रहा था, इसलिए स्रोत ज़मीन पर खोजें।",
        "cloudy": "उस दिन बादलों ने यह जगह उपग्रह से छिपा दी, इसलिए कोई नया संकेत नहीं है।",
        "usual": "यह जगह आमतौर पर अपने आसपास से ज़्यादा गंदी नहीं है।",
        "lower": "उस दिन उपग्रह ने यहाँ शहर के मध्यमान से कम NO₂ देखा।",
        "restricted": "उपग्रह खाने में एक प्रतिबंधित जगह है, इसलिए यहाँ ड्रोन का सुझाव नहीं दिया जा सकता।",
        "cut": "- **{what}:** {change:+.1f} µg/m³ ({pct:+.0f}%)",
        "traffic": "यातायात −{p}%", "industry": "उद्योग −{p}%",
        "cut_note": "मोटा अनुमान: यह शहर के 2023 के उत्सर्जन हिस्सों पर चलता है, इस सड़क के नहीं।",
        "steps": ("- ऊपर की वे जगहें देखें जो पक्ष में हैं या अलग नहीं की जा सकीं, और लिखें कि क्या और कब चल रहा था।",
                  "- मौके पर मापें, शाम को भी: उपग्रह दिन में एक बार, लगभग 13:30 बजे गुज़रता है, और ऊँची रीडिंग ज़्यादातर रात में आती हैं।",
                  "- यह फ़ाइल बताती है कि कहाँ देखना है। यह साबित नहीं करती कि ज़िम्मेदार कौन है, इसलिए नोटिस या जुर्माने के लिए काफ़ी नहीं है।"),
    },
    "mr": {
        "heads": ("काय मोजले", "दोन वर्षांचे उपग्रह नकाशे", "तपासायची ठिकाणे, बाजूचे आणि विरोधातील पुरावे", "ड्रोन हवा आहे का?",
                  "कपातीने इथे काय बदलेल", "कारवाईपूर्वी"),
        "over": "- त्या दिवशी इथे प्रमाण 80 µg/m³ च्या **मर्यादेपेक्षा जास्त** होते.",
        "no_history": "- कल सांगण्यासाठी निरभ्र दिवस खूप कमी आहेत.",
        "sites": "हे दोन वर्षांचा वारा आणि उपग्रह नकाशांतून मिळालेले संकेत आहेत, पुरावा किंवा प्रदूषणाचा वाटा नाही.",
        "none": "- {km:.0f} km च्या आत नकाशावर नाव असलेले औद्योगिक ठिकाण नाही.",
        "closed": "- प्रतिबंधित ठिकाणे (संरक्षण, अणु) या यादीत नाहीत.",
        "site": "- **{name}** ({km:.1f} km {side}): {why}",
        "near": "**सांगता येत नाही.** ते एका उपग्रह चौकोनापेक्षा (3.9 km) जवळ आहे, म्हणून नकाशे दोन्ही वेगळे करू शकत नाहीत. जागेवर तपासा.",
        "rare": "**विरोधात.** उपग्रह जातो तेव्हा वारा तिथून क्वचितच येतो.",
        "few": "**सांगता येत नाही.** तिथून वारा असलेले निरभ्र दिवस खूप कमी आहेत.",
        "supports": "**बाजूने.** तिथून वारा असताना इथे NO₂ {p}% जास्त होता, दोन्ही वर्षांत, आणि त्या ठिकाणाचा चौकोनही सहसा जास्त खराब असतो.",
        "possible": "**कमकुवत संकेत.** तिथून वारा असताना इथे NO₂ {p}% जास्त होता, दोन्ही वर्षांत, पण त्या ठिकाणाचा चौकोन वेगळा दिसत नाही.",
        "unclear": "**स्पष्ट संकेत नाही.** तिथल्या वाऱ्याने दोन्ही वर्षांत टिकणारा फरक पडत नाही.",
        "against": "**विरोधात.** तिथून वारा असताना इथली हवा {p}% जास्त स्वच्छ होती.",
        "cell": "- **या 250 m चौकोनात** आमच्या मॉडेलचा अंदाज त्या दिवशी {value:.0f} µg/m³ आहे. {average:.0f} या सरासरीपासून काय बदलते: {rows}.",
        "no_flight": "**उड्डाणाची गरज नाही.** {why}",
        "closed_flight": "**उड्डाण सुचवलेले नाही.** {why}",
        "station": "CPCB स्टेशन {station} {km} km दूर आहे आणि त्या दिवशी मोजत होते, म्हणून स्रोत जमिनीवर शोधा.",
        "cloudy": "त्या दिवशी ढगांमुळे उपग्रहाला हे ठिकाण दिसले नाही, म्हणून नवीन संकेत नाही.",
        "usual": "हे ठिकाण सहसा आजूबाजूपेक्षा जास्त खराब नसते.",
        "lower": "त्या दिवशी उपग्रहाला इथे शहराच्या मध्यकापेक्षा कमी NO₂ दिसला.",
        "restricted": "उपग्रह चौकोनात प्रतिबंधित ठिकाण आहे, म्हणून इथे ड्रोन सुचवता येत नाही.",
        "cut": "- **{what}:** {change:+.1f} µg/m³ ({pct:+.0f}%)",
        "traffic": "वाहतूक −{p}%", "industry": "उद्योग −{p}%",
        "cut_note": "ढोबळ अंदाज: तो शहराच्या 2023 च्या उत्सर्जन वाट्यांवर चालतो, या रस्त्याच्या नाही.",
        "steps": ("- वरची बाजूने असलेली किंवा वेगळी न करता आलेली ठिकाणे पाहा, आणि काय व केव्हा सुरू होते ते लिहा.",
                  "- जागेवर मोजा, संध्याकाळीही: उपग्रह दिवसातून एकदा, सुमारे 13:30 वाजता जातो, आणि जास्त रीडिंग बहुतेक रात्री येतात.",
                  "- ही फाइल कुठे पाहायचे ते सांगते. जबाबदार कोण हे ती सिद्ध करत नाही, म्हणून नोटीस किंवा दंडासाठी ती पुरेशी नाही."),
    },
}
_WHY = {"Too close to tell": "near", "Rarely upwind": "rare", "Too few days": "few"}


@functools.lru_cache(maxsize=64)
def _sites(lat: float, lon: float) -> tuple[list[dict], bool]:
    """(named sites around a point, the known emitters first; whether restricted ones were left out), from the areas already stored"""
    reach = SITE_KM / 100
    for path in sorted(CACHE_DIR.glob("*.json")):
        stored = json.loads(path.read_text())
        west, south, east, north = stored["bbox"]
        if west <= lon - reach and south <= lat - reach and east >= lon + reach and north >= lat + reach:
            break
    else:
        return [], False
    found, closed = {}, False
    for p in _emitting(stored["points"]):
        km, bearing = site_evidence._apart(lat, lon, *p["coordinates"])
        if km > SITE_KM or p["name"] in flight_service.UNNAMED:
            continue
        if flight_service.NO_FLY.search(p["name"]):
            closed = True
        elif p["name"] not in found or km < found[p["name"]]["km"]:
            found[p["name"]] = {"id": p["id"], "name": p["name"], "lat": p["coordinates"][0], "lon": p["coordinates"][1], "km": km, "bearing": bearing}
    ranked = sorted(found.values(), key=lambda s: (not flight_service.EMITTERS.search(s["name"]), s["km"]))
    return ranked[:SITES], closed


def _places_to_check(lat: float, lon: float, date: str, language: str) -> list[str]:
    t = TEXT[language]
    sites, closed = _sites(lat, lon)
    evidence = site_evidence.contributions(lat, lon, date, sites)
    by_id, lines = {s["id"]: s for s in sites}, [t["sites"]]
    for e in evidence["sites"]:
        s = by_id[e["id"]]
        why = t[_WHY.get(e["label"], e["result"])].format(p=abs(e["percent"] or 0))
        lines.append(t["site"].format(name=s["name"], km=s["km"], side=upload_data.compass(s["bearing"]), why=why))
    if not sites:
        lines.append(t["none"].format(km=SITE_KM))
    if closed:
        lines.append(t["closed"])
    if cell := site_evidence.cell_drivers(lat, lon, date, language):
        rows = ", ".join(f"{r['label']} {r['ugm3']:+.1f}" for r in cell["drivers"])
        lines.append(t["cell"].format(value=cell["value"], average=cell["average"], rows=rows))
    return lines


def _drone(name: str, lat: float, lon: float, area: tuple, date: str, language: str) -> tuple[list[str], list[dict]]:
    t = TEXT[language]
    mission = flight_service.day_mission(date, area, name)
    if mission["plans"] or mission["red"]:
        return [translate(line, language) for line in mission["lines"]], mission["plans"]
    values, transform, _ = upload_data.read_day(date)
    col, row = (int(v) for v in ~transform * (lon, lat))
    station = nearest(lat, lon, date)
    if station["km"] <= VERIFY_KM:
        why = t["station"].format(**station)
    elif upload_data.cloudy("no2", date)[row, col]:
        why = t["cloudy"]
    elif site_evidence.pattern(row, col)[0] != "above":
        why = t["usual"]
    elif values[row, col] <= site_evidence._median(values.ravel()):
        why = t["lower"]
    else:
        return [t["closed_flight"].format(why=t["restricted"])], []
    return [t["no_flight"].format(why=why)], []


def _cuts(lat: float, lon: float, bbox: str, date: str, language: str) -> list[str]:
    t, lines = TEXT[language], []
    for traffic, industry in CUTS:
        out = simulate(SimulatorRunRequest(bbox=bbox, observation_date=date, traffic_emission_factor=traffic, industrial_emission_factor=industry))
        if out["status"] != "success":
            raise LookupError(out["message"])
        west, south, east, north = out["bounds"]
        rows, cols = out["grid_shape"]
        cell = int((north - lat) / (north - south) * rows), int((lon - west) / (east - west) * cols)
        before, after = (float(np.asarray(out[k])[cell]) for k in ("baseline_grid", "simulated_grid"))
        what = ", ".join(t[k].format(p=round((1 - f) * 100)) for k, f in (("traffic", traffic), ("industry", industry)) if f < 1)
        lines.append(t["cut"].format(what=what, change=after - before, pct=(after - before) / before * 100 if before else 0))
    return [*lines, t["cut_note"]]


def place_facts(targets: list[dict], date: str, language: str = "en") -> list[str]:
    """For the drone report, the figures of each place a flight was needed at: the nearest reading, places to check, what a cut would change."""
    from ml_engine.report.station_check import stored_day_mean

    language = language if language in TEXT else "en"
    t, lines, half = TEXT[language], [], places.HALF_DEG
    for n, target in enumerate(targets, start=1):
        lat, lon = target["lat"], target["lon"]
        station = nearest(lat, lon, date)
        value = stored_day_mean(station["sensor_id"], date)
        lines.append(f"### {n}. {target['near']}")
        if value is not None:
            lines.append(places.TEXT[language]["day"].format(**station, value=value))
        box = f"{lon - half:.4f},{lat - half:.4f},{lon + half:.4f},{lat + half:.4f}"
        lines += [f"**{t['heads'][2]}**", *_places_to_check(lat, lon, date, language), f"**{t['heads'][4]}**", *_cuts(lat, lon, box, date, language)]
    return lines


def brief(name: str, date: str, language: str = "en") -> dict:
    """{"lines": the file as markdown lines in ``language``, "plans": drone flight plans}; LookupError without a stored map of the day."""
    from ml_engine.report import accuracy

    if name not in places.PLACES or date not in upload_data.available_dates():
        raise LookupError(f"No case file for {name} on {date}")
    language = language if language in TEXT else "en"
    t, area = TEXT[language], places.area(name)
    lat, lon, box = area["lat"], area["lon"], tuple(float(v) for v in area["bbox"].split(","))
    that_day = places.day_lines(name, date, language) if places.stations(name) else []
    measured = [*that_day, *places.station_lines(name, language)]
    day = accuracy.pairs()[lambda p: p["date"] == date].set_index("sensor_id")["cpcb_ugm3"]
    if any(day.get(s["sensor_id"], 0) > accuracy.LIMIT for s in places.stations(name)):
        measured.insert(len(that_day), t["over"])
    flight, plans = _drone(name, lat, lon, box, date, language)
    parts = (measured, places.history_lines(name, language) or [t["no_history"]], _places_to_check(lat, lon, date, language), flight,
             _cuts(lat, lon, area["bbox"], date, language), list(t["steps"]))
    lines = [line for n, (head, part) in enumerate(zip(t["heads"], parts), start=1) for line in (f"### {n}. {head}", *part)]
    return {"lines": lines, "plans": plans}
