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
    "Kurla": (19.0726, 72.8845, ("कुर्ला", "कुर्ल्या")),
    "Govandi": (19.0553, 72.9153, ("गोवंडी",)),
    "Vikhroli": (19.1111, 72.9280, ("विक्रोली", "विक्रोळी")),
    "Goregaon": (19.1647, 72.8494, ("गोरेगांव", "गोरेगाव")),
    "Ghatkopar": (19.0837, 72.9210, ("घाटकोपर",)),
    "Powai": (19.1375, 72.9151, ("पवई",)),
    "Bhandup": (19.1653, 72.9221, ("भांडुप",)),
    "Mulund": (19.1726, 72.9425, ("मुलुंड",)),
    "Andheri": (19.1107, 72.8608, ("अंधेरी",)),
    "Andheri West": (19.1304, 72.8285, ("andheri (west)", "andheri (w)", "अंधेरी पश्चिम", "अंधेरी (पश्चिम)")),  # DN Nagar; the station is in Andheri East
    "Malad": (19.1879, 72.8304, ("मलाड", "मालाड")),
    "Kandivali": (19.2159, 72.8317, ("कांदिवली",)),
    "Borivali": (19.2243, 72.8658, ("बोरीवली", "बोरिवली")),
    "Bandra Kurla Complex": (19.0659, 72.8621, ("bkc", "bandra-kurla", "bandra kurla", "बीकेसी")),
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
        "stuck": "- There is a CPCB station, {station} ({km} km away), but its NO₂ sensor looks stuck on one value, so I do not use its NO₂.",
        "odd": "- There is a CPCB station, {station} ({km} km away), but its NO₂ does not rise and fall with the other stations, so I do not use its NO₂.",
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
        "stuck": "- यहाँ CPCB स्टेशन {station} है ({km} km दूर), पर उसका NO₂ सेंसर एक ही मान पर अटका हुआ लगता है, इसलिए मैं उसका NO₂ इस्तेमाल नहीं करता।",
        "odd": "- यहाँ CPCB स्टेशन {station} है ({km} km दूर), पर उसका NO₂ बाकी स्टेशनों के साथ घटता-बढ़ता नहीं है, इसलिए मैं उसका NO₂ इस्तेमाल नहीं करता।",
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
        "stuck": "- इथे CPCB स्टेशन {station} आहे ({km} km दूर), पण त्याचा NO₂ सेन्सर एकाच मूल्यावर अडकलेला दिसतो, म्हणून मी त्याचा NO₂ वापरत नाही.",
        "odd": "- इथे CPCB स्टेशन {station} आहे ({km} km दूर), पण त्याचा NO₂ इतर स्टेशनांसोबत कमी-जास्त होत नाही, म्हणून मी त्याचा NO₂ वापरत नाही.",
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


def stations(name: str) -> list[dict]:
    from ml_engine.report.station_check import near_place

    return near_place(name, *PLACES[name][:2], NEAR_KM)


def station_lines(name: str, language: str = "en") -> list[str]:
    """What the CPCB stations near a neighbourhood measured in each stored period."""
    from ml_engine.report import accuracy, station_check

    t, near, pairs = TEXT.get(language, TEXT["en"]), stations(name), accuracy.pairs()
    lines = []
    for station in near:
        for period, d in pairs[pairs["sensor_id"] == station["sensor_id"]].groupby("period"):
            if len(d) >= accuracy.MIN_DAYS:
                lines.append(t["station"].format(**station, period=period, mean=d["cpcb_ugm3"].mean(),
                                                 over=int((d["cpcb_ugm3"] > accuracy.LIMIT).sum()), days=len(d)))
    if not near:
        unused = station_check.unused_near(name, *PLACES[name][:2], NEAR_KM)
        return [t[unused["why"]].format(**unused) if unused else t["none"]]
    return lines or [t["few"].format(station=near[0]["station"], days=accuracy.MIN_DAYS)]


def history_lines(name: str, language: str = "en") -> list[str]:
    """The two-year satellite pattern of a neighbourhood's cell; empty without one."""
    lat, lon, _ = PLACES[name]
    _, stack, transform = site_evidence._days("no2")
    col, row = (int(v) for v in ~transform * (lon, lat))
    if not (0 <= row < stack.shape[1] and 0 <= col < stack.shape[2]):
        return []
    kind, above, days = site_evidence.pattern(row, col)
    return [TEXT.get(language, TEXT["en"])[kind].format(n=above, days=days)] if kind else []


def day_lines(name: str, date: str, language: str = "en") -> list[str]:
    """What the stations near a neighbourhood measured on one day."""
    from ml_engine.report.station_check import stored_day_mean

    t = TEXT.get(language, TEXT["en"])
    day = [(s, stored_day_mean(s["sensor_id"], date)) for s in stations(name)]
    return ([t["day"].format(**s, value=value) for s, value in day if value is not None] or [t["no_day"]]) + street_lines(name, date, language)


def street_lines(name: str, date: str, language: str = "en") -> list[str]:
    """Street readings that were uploaded for the neighbourhood and day."""
    from app.services import street_readings

    said = street_readings.text(date, tuple(map(float, area(name)["bbox"].split(","))), language)
    return [f"- {said}"] if said else []


def answer(names: list[str], language: str = "en") -> str:
    parts = ["\n".join([f"**{name}**", *station_lines(name, language), *history_lines(name, language)]) for name in names]
    return "\n\n".join([*parts, TEXT.get(language, TEXT["en"])["end"]])


NOW = {
    "en": {"city_head": "**The air right now, measured at CPCB stations** (daily limits in India / from WHO)",
           "head": "**The air right now, measured at the nearest CPCB station** (daily limits in India / from WHO)",
           "hour": "- {p} in **{place}**: **{value:.0f} µg/m³** in the hour to {at}, {station} ({km} km away){mean}. Limit {limit} / {who}.",
           "mean": "; average of the last 24 hours **{mean:.0f}**", "few": "; too few hours for a 24-hour average",
           "city": "- {p} in **Mumbai**: **{value:.0f} µg/m³** on average at {n} stations in the hour to {at}. Highest: {top}. Limit {limit} / {who}.",
           "none": "- {p} in **{place}**: no usable station within 2 km is reporting now.",
           "no_feed": "- **{p}: no live reading right now.**",
           "end": "The limits are for the average of a whole day, so one hour alone does not show whether they were exceeded."},
    "hi": {"city_head": "**अभी की हवा, CPCB स्टेशनों पर मापी गई** (दैनिक सीमा: भारत / WHO)",
           "head": "**अभी की हवा, सबसे पास के CPCB स्टेशन पर मापी गई** (दैनिक सीमा: भारत / WHO)",
           "hour": "- **{place}** में {p}: {at} तक के घंटे में **{value:.0f} µg/m³**, {station} ({km} km दूर){mean}। सीमा {limit} / {who}।",
           "mean": "; पिछले 24 घंटों का औसत **{mean:.0f}**", "few": "; 24 घंटे के औसत के लिए बहुत कम घंटे",
           "city": "- **मुंबई** में {p}: {at} तक के घंटे में {n} स्टेशनों का औसत **{value:.0f} µg/m³**। सबसे ज़्यादा: {top}। सीमा {limit} / {who}।",
           "none": "- **{place}** में {p}: 2 km के अंदर कोई उपयोगी स्टेशन अभी रीडिंग नहीं दे रहा।",
           "no_feed": "- **{p}: अभी कोई लाइव रीडिंग नहीं है।**",
           "end": "सीमा पूरे दिन के औसत के लिए है, इसलिए एक घंटे से यह नहीं पता चलता कि सीमा पार हुई या नहीं।"},
    "mr": {"city_head": "**आत्ताची हवा, CPCB स्टेशनांवर मोजलेली** (दैनिक मर्यादा: भारत / WHO)",
           "head": "**आत्ताची हवा, सर्वात जवळच्या CPCB स्टेशनवर मोजलेली** (दैनिक मर्यादा: भारत / WHO)",
           "hour": "- **{place}** येथे {p}: {at} पर्यंतच्या तासात **{value:.0f} µg/m³**, {station} ({km} km दूर){mean}. मर्यादा {limit} / {who}.",
           "mean": "; मागील 24 तासांची सरासरी **{mean:.0f}**", "few": "; 24 तासांच्या सरासरीसाठी खूप कमी तास",
           "city": "- **मुंबई** येथे {p}: {at} पर्यंतच्या तासात {n} स्टेशनांची सरासरी **{value:.0f} µg/m³**. सर्वात जास्त: {top}. मर्यादा {limit} / {who}.",
           "none": "- **{place}** येथे {p}: 2 km च्या आत कोणतेही उपयोगी स्टेशन आत्ता रीडिंग देत नाही.",
           "no_feed": "- **{p}: सध्या लाइव्ह रीडिंग नाही.**",
           "end": "मर्यादा पूर्ण दिवसाच्या सरासरीसाठी आहे, म्हणून एका तासावरून ती ओलांडली की नाही हे कळत नाही."},
}


def _live(pollutant: str):
    """(time, the stations that report now without those whose NO2 we do not use)"""
    import pandas as pd

    from app.services.station_forecast_service import live_stations
    from ml_engine.report.station_check import UNUSED_CSV

    latest, live = live_stations(pollutant)
    return latest, live[~live["sensor_id"].isin(pd.read_csv(UNUSED_CSV)["sensor_id"])] if pollutant == "no2" else live


def no_feed(pollutant: str, language: str = "en") -> str:
    """Says that one pollutant is missing, so that the other one alone does not look like the whole picture."""
    from app.agent.checks import NAMES

    return NOW.get(language, NOW["en"])["no_feed"].format(p=NAMES[pollutant])


def city_now(language: str = "en") -> str | None:
    """The latest hour at all Mumbai stations, for when too few hours came in for a 24-hour average."""
    from datetime import datetime

    from app.agent.checks import LIMITS, NAMES

    t, lines, missing = NOW.get(language, NOW["en"]), [], []
    for pollutant in ("no2", "pm25"):
        try:
            latest, live = _live(pollutant)
        except Exception:  # noqa: BLE001 - feed outage: the caller says so
            missing.append(no_feed(pollutant, language))
            continue
        if len(live):
            top = ", ".join(f"{r.name_.split(',')[0]} ({r.value:.0f})" for r in live.nlargest(3, "value").rename(columns={"name": "name_"}).itertuples())
            lines.append(t["city"].format(p=NAMES[pollutant], value=live["value"].mean(), n=len(live), top=top, limit=LIMITS[pollutant][1], who=LIMITS[pollutant][2],
                                          at=datetime.fromisoformat(latest).strftime("%d %b %H:%M")))
        else:
            missing.append(no_feed(pollutant, language))
    return "\n".join([t["city_head"], *lines, *missing, "", t["end"]]) if lines else None


def now(names: list[str], pollutants: list[str], language: str = "en") -> str | None:
    """What the nearest usable station of each neighbourhood measures now; None when the live feed cannot be read."""
    from datetime import datetime

    from app.agent.checks import LIMITS, NAMES
    from app.services.station_forecast_service import DAY_HOURS
    from ml_engine.report.station_check import near_place

    t, lines, missing = NOW.get(language, NOW["en"]), [], []
    for pollutant in pollutants:
        try:
            latest, live = _live(pollutant)
        except Exception:  # noqa: BLE001 - feed outage: the caller says so
            missing.append(no_feed(pollutant, language))
            continue
        for name in names:
            near = near_place(name, *PLACES[name][:2], NEAR_KM, live)
            if not near:
                lines.append(t["none"].format(p=NAMES[pollutant], place=name))
                continue
            row = live[live["sensor_id"] == near[0]["sensor_id"]].iloc[0]
            hours = [v for v in row["recent"] if v is not None]
            mean = t["mean"].format(mean=sum(hours) / len(hours)) if len(hours) >= DAY_HOURS else t["few"]
            lines.append(t["hour"].format(p=NAMES[pollutant], place=name, value=row["value"], at=datetime.fromisoformat(latest).strftime("%d %b %H:%M"),
                                          station=near[0]["station"].split(",")[0], km=near[0]["km"], mean=mean, limit=LIMITS[pollutant][1], who=LIMITS[pollutant][2]))
    return "\n".join([t["head"], *lines, *missing, "", t["end"]]) if lines else None


def on_day(names: list[str], date: str, language: str = "en") -> str:
    """What the stations of several neighbourhoods measured on one day."""
    head = TEXT.get(language, TEXT["en"])["day_head"].format(date=date)
    return "\n\n".join([head, *("\n".join([f"**{name}**", *day_lines(name, date, language)]) for name in names)])
