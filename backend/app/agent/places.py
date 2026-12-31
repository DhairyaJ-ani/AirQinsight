"""Mumbai neighbourhoods in the chat: what CPCB stations measured there and what two years of satellite maps show."""

from __future__ import annotations

import re

from app.services import site_evidence

HALF_DEG = 0.0125  # the box around a neighbourhood, as for Dadar
NEAR_KM = 2.0  # a station further away does not speak for the neighbourhood

# name: (lat, lon, other spellings)
PLACES: dict[str, tuple[float, float, tuple[str, ...]]] = {
    "Chembur": (19.0365, 72.8954, ("चेंबूर", "चेम्बूर")),
    "Trombay": (19.0035, 72.8947, ("ट्रॉम्बे", "तुर्भे")),
    "Mahul": (19.0180, 72.8950, ("माहुल",)),
    "Deonar": (19.0495, 72.9230, ("देवनार",)),
    "Kurla": (19.0726, 72.8845, ("कुर्ला",)),
    "Ghatkopar": (19.0837, 72.9210, ("घाटकोपर",)),
    "Powai": (19.1375, 72.9151, ("पवई",)),
    "Bhandup": (19.1653, 72.9221, ("भांडुप",)),
    "Mulund": (19.1726, 72.9425, ("मुलुंड",)),
    "Andheri": (19.1107, 72.8608, ("अंधेरी",)),
    "Malad": (19.1879, 72.8304, ("मलाड", "मालाड")),
    "Kandivali": (19.2159, 72.8317, ("कांदिवली",)),
    "Borivali": (19.2243, 72.8658, ("बोरीवली", "बोरिवली")),
    "Bandra Kurla Complex": (19.0659, 72.8621, ("bkc", "bandra-kurla", "बीकेसी")),
    "Bandra": (19.0632, 72.8456, ("बांद्रा", "वांद्रे")),
    "Dharavi": (19.0402, 72.8508, ("धारावी",)),
    "Sion": (19.0390, 72.8619, ("सायन", "शीव")),
    "Worli": (19.0001, 72.8140, ("वर्ली", "वरळी")),
    "Sewri": (19.0001, 72.8567, ("शिवडी",)),
    "Byculla": (18.9767, 72.8380, ("भायखला", "भायखळा")),
    "Colaba": (18.9067, 72.8147, ("कोलाबा", "कुलाबा")),
}
_LETTER = r"[\w\u0900-\u097F]"

TEXT = {
    "en": {
        "station": "- CPCB station {station} ({km} km away), {period}: average **{mean:.0f} µg/m³**, above the limit of 80 on {over} of {days} days.",
        "few": "- CPCB station {station} has fewer than {days} usable days, too few for an average.",
        "day": "- CPCB station {station} ({km} km away): **{value:.0f} µg/m³** (limit 80, WHO 25)",
        "no_day": "- No usable CPCB reading for this day within 2 km.",
        "day_head": "**NO₂ measured on {date}** (daily means)",
        "none": "- No CPCB station within 2 km, so nobody measures the air here.",
        "above": "- Satellite, two years: dirtier than its surroundings on {n} of {days} clear days. **Usually dirtier**, so a lasting source is likely in this 3.9 km cell.",
        "below": "- Satellite, two years: dirtier than its surroundings on {n} of {days} clear days. **Usually cleaner** than around it.",
        "mixed": "- Satellite, two years: dirtier than its surroundings on {n} of {days} clear days. **No lasting pattern.**",
        "end": "Station values are measured. The satellite cell holds every source in it, so it cannot name one site. For what moves NO₂ in a 250 m cell, pin the place on the map; for one day, add a date.",
    },
    "hi": {
        "station": "- CPCB स्टेशन {station} ({km} km दूर), {period}: औसत **{mean:.0f} µg/m³**, {days} में से {over} दिन 80 की सीमा से ऊपर।",
        "few": "- CPCB स्टेशन {station} के {days} से कम उपयोगी दिन हैं, औसत के लिए बहुत कम।",
        "day": "- CPCB स्टेशन {station} ({km} km दूर): **{value:.0f} µg/m³** (सीमा 80, WHO 25)",
        "no_day": "- इस दिन 2 km के अंदर CPCB की कोई उपयोगी रीडिंग नहीं है।",
        "day_head": "**{date} को मापा गया NO₂** (दैनिक औसत)",
        "none": "- 2 km के अंदर कोई CPCB स्टेशन नहीं है, यानी यहाँ हवा मापी नहीं जाती।",
        "above": "- उपग्रह, दो साल: {days} साफ़ दिनों में से {n} दिन आसपास से गंदा। **आमतौर पर ज़्यादा गंदा**, इसलिए इस 3.9 km के खाने में स्थायी स्रोत होने की संभावना है।",
        "below": "- उपग्रह, दो साल: {days} साफ़ दिनों में से {n} दिन आसपास से गंदा। **आमतौर पर ज़्यादा साफ़।**",
        "mixed": "- उपग्रह, दो साल: {days} साफ़ दिनों में से {n} दिन आसपास से गंदा। **कोई स्थायी पैटर्न नहीं।**",
        "end": "स्टेशन के आँकड़े मापे हुए हैं। उपग्रह के खाने में सभी स्रोत एक साथ आते हैं, इसलिए वह किसी एक जगह का नाम नहीं बता सकता। किसी एक दिन के लिए तारीख़ भी लिखें।",
    },
    "mr": {
        "station": "- CPCB स्टेशन {station} ({km} km दूर), {period}: सरासरी **{mean:.0f} µg/m³**, {days} पैकी {over} दिवस 80 च्या मर्यादेपेक्षा जास्त.",
        "few": "- CPCB स्टेशन {station} चे {days} पेक्षा कमी उपयोगी दिवस आहेत, सरासरीसाठी खूप कमी.",
        "day": "- CPCB स्टेशन {station} ({km} km दूर): **{value:.0f} µg/m³** (मर्यादा 80, WHO 25)",
        "no_day": "- या दिवशी 2 km च्या आत CPCB चे उपयोगी रीडिंग नाही.",
        "day_head": "**{date} रोजी मोजलेले NO₂** (दैनिक सरासरी)",
        "none": "- 2 km च्या आत CPCB स्टेशन नाही, म्हणजे इथली हवा मोजली जात नाही.",
        "above": "- उपग्रह, दोन वर्षे: {days} निरभ्र दिवसांपैकी {n} दिवस आजूबाजूपेक्षा खराब. **सहसा जास्त खराब**, म्हणून या 3.9 km चौकोनात कायमचा स्रोत असण्याची शक्यता आहे.",
        "below": "- उपग्रह, दोन वर्षे: {days} निरभ्र दिवसांपैकी {n} दिवस आजूबाजूपेक्षा खराब. **सहसा जास्त स्वच्छ.**",
        "mixed": "- उपग्रह, दोन वर्षे: {days} निरभ्र दिवसांपैकी {n} दिवस आजूबाजूपेक्षा खराब. **कायमचा कल नाही.**",
        "end": "स्टेशनची मूल्ये मोजलेली आहेत. उपग्रहाच्या चौकोनात सर्व स्रोत एकत्र येतात, म्हणून तो एका ठिकाणाचे नाव सांगू शकत नाही. एका दिवसासाठी तारीखही लिहा.",
    },
}


def find(text: str) -> list[str]:
    """Neighbourhoods named in the text, in the order of ``PLACES``."""
    rest, found = text.lower(), []
    for name, (_, _, other) in sorted(PLACES.items(), key=lambda p: -len(p[0])):  # "Bandra Kurla Complex" before "Kurla"
        pattern = rf"(?<!{_LETTER})(?:{'|'.join(map(re.escape, (name.lower(), *other)))})"
        if re.search(pattern, rest):
            found.append(name)
            rest = re.sub(pattern, " ", rest)
    return [p for p in PLACES if p in found]


def area(name: str) -> dict:
    """The neighbourhood in the form of ``parser.CITY_BBOXES``."""
    lat, lon, _ = PLACES[name]
    box = (lon - HALF_DEG, lat - HALF_DEG, lon + HALF_DEG, lat + HALF_DEG)
    return {"location": name, "bbox": ",".join(f"{v:.4f}" for v in box), "lat": lat, "lon": lon}


def answer(names: list[str], language: str = "en") -> str:
    from ml_engine.report import accuracy
    from ml_engine.report.station_check import near_place

    t, parts = TEXT.get(language, TEXT["en"]), []
    pairs = accuracy.pairs()
    _, stack, transform = site_evidence._days("no2")
    for name in names:
        lat, lon, _ = PLACES[name]
        lines, near = [f"**{name}**"], near_place(name, lat, lon, NEAR_KM)
        for station in near:
            for period, d in pairs[pairs["sensor_id"] == station["sensor_id"]].groupby("period"):
                if len(d) >= accuracy.MIN_DAYS:
                    lines.append(t["station"].format(**station, period=period, mean=d["cpcb_ugm3"].mean(),
                                                     over=int((d["cpcb_ugm3"] > accuracy.LIMIT).sum()), days=len(d)))
        if not near:
            lines.append(t["none"])
        elif len(lines) == 1:
            lines.append(t["few"].format(station=near[0]["station"], days=accuracy.MIN_DAYS))
        col, row = (int(v) for v in ~transform * (lon, lat))
        if 0 <= row < stack.shape[1] and 0 <= col < stack.shape[2]:
            kind, above, days = site_evidence.pattern(row, col)
            if kind:
                lines.append(t[kind].format(n=above, days=days))
        parts.append("\n".join(lines))
    return "\n\n".join([*parts, t["end"]])


def on_day(names: list[str], date: str, language: str = "en") -> str:
    """What the stations of several neighbourhoods measured on one day."""
    from ml_engine.report import accuracy
    from ml_engine.report.station_check import near_place

    t = TEXT.get(language, TEXT["en"])
    day = accuracy.pairs()[lambda p: p["date"] == date].set_index("sensor_id")["cpcb_ugm3"]
    parts = [t["day_head"].format(date=date)]
    for name in names:
        lat, lon, _ = PLACES[name]
        lines = [t["day"].format(**s, value=day[s["sensor_id"]]) for s in near_place(name, lat, lon, NEAR_KM) if s["sensor_id"] in day.index]
        parts.append("\n".join([f"**{name}**", *(lines or [t["no_day"]])]))
    return "\n\n".join(parts)
