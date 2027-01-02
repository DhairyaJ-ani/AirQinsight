"""What a question asks for, checked before the default analysis of Mumbai runs: a day or month without a stored map, a number to judge,
two pollutants, two places. Each function returns the finished answer, or None when the question is about something else."""

from __future__ import annotations

import re
from calendar import monthrange
from datetime import date

from app.agent import indic, places

TEXT = {
    "en": {
        "day": "**{p} on {day}** ({n} CPCB station(s), measured daily means)\n- Average: **{mean:.0f} µg/m³**\n- Above the CPCB limit of {limit}: **{over} of {n}** station(s){top_list}",
        "elsewhere": "**I have no usable CPCB readings for {place} then.** These numbers are for all of Mumbai:\n\n",
        "no_readings": "**I have no {p} readings for {day}.** I have the CPCB stations in Mumbai from {first} to {last}, November and December only.",
        "ranked": "\n\n**Highest averages, among stations with readings on at least half of the days:**",
        "no_history": "**I have no stored {p} readings.** For past days I have NO₂ and PM2.5 from the CPCB stations in Mumbai (November and December of 2025 and 2026).",
        "trend": "**{p} in {place} {word}: {a:.0f} µg/m³ in 2025, {b:.0f} µg/m³ in 2026 ({change:+.0f}%).**\n\nThis compares {n} CPCB station(s) on the same {days} calendar days of November and December in both years. "
                 "Two seasons are too few to call it a trend; weather alone can cause this.{one}",
        "map": " Do not use the map for this question: it went from {years_map_before:.0f} to {years_map_after:.0f} over the same days and stations.",
        "up": "went up", "down": "went down", "same": "stayed about the same",
        "one": " With so few stations, a change at the instrument or at one source nearby can cause it too.",
        "no_day": "**I have no NO₂ map for {day}.** I have Mumbai from 1 November to 31 December 2025 and from 1 November to 20 December 2026, "
                  "so I cannot confirm or give a value for that day.\n\nThe nearest stored day is **{near}**. Ask for example *\"Mumbai on {near}\"*.",
        "no_month": "**I have no data for {month}.** I have Mumbai from 1 November to 31 December 2025 and from 1 November to 20 December 2026.",
        "period": "**{p} at {n} CPCB station(s) in {place}, {first} to {last}** (measured daily means, {days} days)\n- Average: **{mean:.0f} µg/m³**\n"
                  "- Worst day: **{worst}**, average {worst_mean:.0f} µg/m³\n- Highest single reading: **{top:.0f} µg/m³**, {station}, {top_day}\n"
                  "- Readings above the CPCB limit of {limit}: **{over} of {readings}**{top_list}",
        "one_day": "\n\nMaps, reports and case files are for one day at a time. For the worst one, ask *\"Make a report for Mumbai on {worst}\"*.",
        "value": "**{v:g} µg/m³ of {p} as a 24-hour average:**\n- India's limit (CPCB) is {india}: **{a}**\n- WHO's guideline is {who}: **{b}**\n\n"
                 "{both}This holds for the average of a whole day. One high hour says less.",
        "above": "above it, {x:.1f} times", "within": "within it",
        "gap": "So it is legal in India, but more than WHO advises for health.\n\n",
        "two": "**NO₂ or PM2.5: which is worse for the lungs?**\n- **PM2.5** is fine dust. It reaches deep into the lungs and partly the blood, and studies link it to more "
               "deaths worldwide. For most people it is the bigger health risk.\n- **NO₂** is a gas from burning fuel, mostly engines and power plants. It irritates the airways and can make asthma worse, "
               "and it is highest close to traffic.\n\n**24-hour limits (India / WHO):** PM2.5 60 / 15 µg/m³, NO₂ 80 / 25 µg/m³. The numbers of two pollutants cannot be compared directly.\n\n"
               "Our maps show NO₂. For PM2.5 ask *\"PM2.5 forecast for Mumbai\"*.",
        "verdict": "**{p} compared, {period}:** {values}. So the stations measured more in **{more}**. One or two stations do not speak for a whole neighbourhood, and two months do not speak for a year.",
        "even": "**{p} compared, {period}:** {values}. That is too close to call.",
        "cannot": "**I cannot say which is worse:** there are no comparable station readings for both places.",
    },
    "hi": {
        "day": "**{day} को {p}** ({n} CPCB स्टेशन, मापे गए दैनिक औसत)\n- औसत: **{mean:.0f} µg/m³**\n- {limit} की CPCB सीमा से ऊपर: **{n} में से {over}** स्टेशन{top_list}",
        "elsewhere": "**{place} के लिए उस समय CPCB की कोई उपयोगी रीडिंग नहीं है।** ये आँकड़े पूरी मुंबई के हैं:\n\n",
        "no_readings": "**मेरे पास {day} की {p} रीडिंग नहीं हैं।** मुंबई के CPCB स्टेशनों का डेटा {first} से {last} तक, केवल नवंबर-दिसंबर का है।",
        "ranked": "\n\n**सबसे ऊँचे औसत (कम से कम आधे दिनों की रीडिंग वाले स्टेशन):**",
        "no_history": "**मेरे पास {p} की पुरानी रीडिंग नहीं हैं।** बीते दिनों के लिए मुंबई के CPCB स्टेशनों का NO₂ और PM2.5 है (2025 और 2026 के नवंबर-दिसंबर)।",
        "trend": "**{place} में {p} {word}: 2025 में {a:.0f} µg/m³, 2026 में {b:.0f} µg/m³ ({change:+.0f}%)।**\n\nयह दोनों सालों के नवंबर-दिसंबर के उन्हीं {days} दिनों पर {n} CPCB स्टेशन की तुलना है। "
                 "दो मौसम से रुझान नहीं कहा जा सकता; केवल मौसम से भी यह फ़र्क आ सकता है।{one}",
        "map": " इस सवाल के लिए नक्शे का उपयोग न करें: वह उन्हीं दिनों में {years_map_before:.0f} से {years_map_after:.0f} हो गया।",
        "up": "बढ़ा", "down": "घटा", "same": "लगभग उतना ही रहा",
        "one": " इतने कम स्टेशनों में उपकरण या पास के एक स्रोत के बदलने से भी ऐसा हो सकता है।",
        "no_day": "**मेरे पास {day} का NO₂ नक्शा नहीं है।** मुंबई का डेटा 1 नवंबर से 31 दिसंबर 2025 और 1 नवंबर से 20 दिसंबर 2026 तक है, इसलिए मैं उस दिन का मान न दे सकता हूँ, न पुष्टि कर सकता हूँ।\n\nसबसे नज़दीकी दिन **{near}** है।",
        "no_month": "**मेरे पास {month} का डेटा नहीं है।** मुंबई का डेटा 1 नवंबर से 31 दिसंबर 2025 और 1 नवंबर से 20 दिसंबर 2026 तक है।",
        "period": "**{place} के {n} CPCB स्टेशन पर {p}, {first} से {last}** (मापे गए दैनिक औसत, {days} दिन)\n- औसत: **{mean:.0f} µg/m³**\n- सबसे खराब दिन: **{worst}**, औसत {worst_mean:.0f} µg/m³\n"
                  "- सबसे ऊँची रीडिंग: **{top:.0f} µg/m³**, {station}, {top_day}\n- {limit} की सीमा से ऊपर: **{readings} में से {over}** रीडिंग{top_list}",
        "one_day": "\n\nनक्शे और रिपोर्ट एक बार में एक दिन की होती हैं।",
        "value": "**24 घंटे का औसत {v:g} µg/m³ {p}:**\n- भारत की सीमा (CPCB) {india}: **{a}**\n- WHO की सलाह {who}: **{b}**\n\n{both}यह पूरे दिन के औसत के लिए है।",
        "above": "इससे ऊपर, {x:.1f} गुना", "within": "इसके भीतर", "gap": "यानी भारत में सीमा के भीतर, पर सेहत के लिए WHO की सलाह से ज़्यादा।\n\n",
        "two": "**NO₂ या PM2.5: फेफड़ों के लिए क्या ज़्यादा बुरा है?**\n- **PM2.5** महीन धूल है। यह फेफड़ों की गहराई तक जाती है और ज़्यादातर लोगों के लिए बड़ा खतरा है।\n- **NO₂** ईंधन जलने से बनी गैस है। यह साँस की नली में जलन करती है और अस्थमा बढ़ा सकती है।\n\n**24 घंटे की सीमा (भारत / WHO):** PM2.5 60 / 15, NO₂ 80 / 25 µg/m³।",
        "verdict": "**{p} की तुलना, {period}:** {values}। स्टेशनों ने **{more}** में ज़्यादा मापा। एक-दो स्टेशन पूरे इलाके के बारे में नहीं बताते।",
        "even": "**{p} की तुलना, {period}:** {values}। फ़र्क बहुत कम है।",
        "cannot": "**मैं नहीं कह सकता कि कौन सी जगह ज़्यादा खराब है:** दोनों जगहों की तुलना लायक रीडिंग नहीं हैं।",
    },
    "mr": {
        "day": "**{day} रोजी {p}** ({n} CPCB स्टेशन, मोजलेली दैनिक सरासरी)\n- सरासरी: **{mean:.0f} µg/m³**\n- {limit} च्या CPCB मर्यादेपेक्षा जास्त: **{n} पैकी {over}** स्टेशन{top_list}",
        "elsewhere": "**{place} साठी त्या वेळी CPCB चे उपयोगी रीडिंग नाही.** हे आकडे संपूर्ण मुंबईचे आहेत:\n\n",
        "no_readings": "**माझ्याकडे {day} ची {p} रीडिंग नाहीत.** मुंबईतील CPCB स्टेशनांचा डेटा {first} ते {last}, फक्त नोव्हेंबर-डिसेंबरचा आहे.",
        "ranked": "\n\n**सर्वात जास्त सरासरी (किमान अर्ध्या दिवसांची रीडिंग असलेली स्टेशन):**",
        "no_history": "**माझ्याकडे {p} ची जुनी रीडिंग नाहीत.** मागील दिवसांसाठी मुंबईतील CPCB स्टेशनांचे NO₂ आणि PM2.5 आहे (2025 आणि 2026 चे नोव्हेंबर-डिसेंबर).",
        "trend": "**{place} येथे {p} {word}: 2025 मध्ये {a:.0f} µg/m³, 2026 मध्ये {b:.0f} µg/m³ ({change:+.0f}%).**\n\nही दोन्ही वर्षांच्या नोव्हेंबर-डिसेंबरमधील त्याच {days} दिवसांची {n} CPCB स्टेशनवरील तुलना आहे. "
                 "दोन हंगामांवरून कल सांगता येत नाही; केवळ हवामानामुळेही हा फरक पडू शकतो.{one}",
        "map": " या प्रश्नासाठी नकाशा वापरू नका: तो त्याच दिवसांत {years_map_before:.0f} वरून {years_map_after:.0f} झाला.",
        "up": "वाढले", "down": "कमी झाले", "same": "जवळपास तेवढेच राहिले",
        "one": " इतक्या कमी स्टेशनांत उपकरण किंवा जवळचा एक स्रोत बदलल्यानेही असे होऊ शकते.",
        "no_day": "**माझ्याकडे {day} चा NO₂ नकाशा नाही.** मुंबईचा डेटा 1 नोव्हेंबर ते 31 डिसेंबर 2025 आणि 1 नोव्हेंबर ते 20 डिसेंबर 2026 असा आहे, म्हणून मी त्या दिवसाचे मूल्य देऊ किंवा खात्री करू शकत नाही.\n\nसर्वात जवळचा दिवस **{near}** आहे.",
        "no_month": "**माझ्याकडे {month} चा डेटा नाही.** मुंबईचा डेटा 1 नोव्हेंबर ते 31 डिसेंबर 2025 आणि 1 नोव्हेंबर ते 20 डिसेंबर 2026 असा आहे.",
        "period": "**{place} येथील {n} CPCB स्टेशनवर {p}, {first} ते {last}** (मोजलेली दैनिक सरासरी, {days} दिवस)\n- सरासरी: **{mean:.0f} µg/m³**\n- सर्वात वाईट दिवस: **{worst}**, सरासरी {worst_mean:.0f} µg/m³\n"
                  "- सर्वात जास्त रीडिंग: **{top:.0f} µg/m³**, {station}, {top_day}\n- {limit} च्या मर्यादेपेक्षा जास्त: **{readings} पैकी {over}** रीडिंग{top_list}",
        "one_day": "\n\nनकाशे आणि अहवाल एका वेळी एका दिवसाचे असतात.",
        "value": "**24 तासांची सरासरी {v:g} µg/m³ {p}:**\n- भारताची मर्यादा (CPCB) {india}: **{a}**\n- WHO चा सल्ला {who}: **{b}**\n\n{both}हे पूर्ण दिवसाच्या सरासरीसाठी आहे.",
        "above": "त्यापेक्षा जास्त, {x:.1f} पट", "within": "मर्यादेत", "gap": "म्हणजे भारतात मर्यादेत, पण आरोग्यासाठी WHO च्या सल्ल्यापेक्षा जास्त.\n\n",
        "two": "**NO₂ की PM2.5: फुफ्फुसांसाठी जास्त वाईट काय?**\n- **PM2.5** ही सूक्ष्म धूळ आहे. ती फुफ्फुसात खोलवर जाते आणि बहुतेकांसाठी मोठा धोका आहे.\n- **NO₂** हा इंधन जळल्याने होणारा वायू आहे. तो श्वसनमार्गाला त्रास देतो आणि दमा वाढवू शकतो.\n\n**24 तासांची मर्यादा (भारत / WHO):** PM2.5 60 / 15, NO₂ 80 / 25 µg/m³.",
        "verdict": "**{p} ची तुलना, {period}:** {values}. स्टेशनांनी **{more}** येथे जास्त मोजले. एक-दोन स्टेशन संपूर्ण भागाबद्दल सांगत नाहीत.",
        "even": "**{p} ची तुलना, {period}:** {values}. फरक खूप कमी आहे.",
        "cannot": "**कोणती जागा जास्त वाईट ते मी सांगू शकत नाही:** दोन्ही ठिकाणची तुलना करण्यासारखी रीडिंग नाहीत.",
    },
}


def _text(language: str) -> dict[str, str]:
    return TEXT.get(language, TEXT["en"])


def missing_day(day: str | None, language: str) -> str | None:
    """A day without a map: the engine would use the nearest one and print it under the day asked for."""
    from app.services.upload_data import available_dates

    stored = available_dates()
    if not day or not stored or day in stored:
        return None
    near = min(stored, key=lambda d: abs(date.fromisoformat(d) - date.fromisoformat(day)))
    return _text(language)["no_day"].format(day=day, near=near)


_MONTHS = "january february march april may june july august september october november december".split()
_MONTH = re.compile(r"(?<!\d )(?<!\d)(?<!\dth )(?:\b(?P<which>first|second|third|last) week (?:of |in )?)?\b(?P<m>" + "|".join(rf"{m[:3]}(?:{m[3:]})?" for m in _MONTHS)
                    + r")\b\.?,?(?: of)?(?: (?P<y>20\d\d))?(?! ?\d)", re.IGNORECASE)
_WORST = re.compile(r"\b(?:worst|dirtiest|most polluted|highest|cleanest|best) (?:\w+ )?days?\b|\bwhich day\b|सबसे (?:खराब|गंदा) दिन|सर्वात वाईट दिवस", re.IGNORECASE)


_STATION = r"(?:where|stations?|places?|areas?|localit\w+|neighbou?rhoods?|स्टेशन\S*|केंद्र\S*|जगह\S*|इलाक\S*|ठिकाण\S*|भाग\S*)"
_MOST = r"(?:highest|worst|most|dirtiest|top ?\d*|maximum|max|सबसे|सर्वात)"
_RANK = re.compile(rf"(?<!\w){_MOST}(?!\w).*(?<!\w){_STATION}|(?<!\w){_STATION}.*(?<!\w){_MOST}(?!\w)", re.IGNORECASE)
NAMES = {"no2": "NO₂", "pm25": "PM2.5", "pm10": "PM10", "so2": "SO₂", "o3": "ozone", "co": "CO"}


def _readings(pollutant: str):
    """Measured daily means in Mumbai: sensor_id, station, date, value"""
    from ml_engine.report import accuracy, station_hours

    return accuracy.pairs().rename(columns={"cpcb_ugm3": "value"}) if pollutant == "no2" else station_hours.pm25_days()


def _at(d, names: list[str], t: dict[str, str]):
    """(the readings of the neighbourhoods named, their names, ""); all of Mumbai and a line that says so when one of them has none."""
    ids = {n: {s["sensor_id"] for s in places.stations(n)} & set(d["sensor_id"]) for n in names}
    if missing := [n for n in names if not ids[n]]:
        return d, "Mumbai", t["elsewhere"].format(place=", ".join(missing))
    return (d[d["sensor_id"].isin(set().union(*ids.values()))], ", ".join(names), "") if names else (d, "Mumbai", "")


def _top(d, query: str, title: str) -> str:
    g = d.groupby("station")["value"].agg(["mean", "size"])
    g = g[g["size"] >= d["date"].nunique() / 2]["mean"].nlargest(min(int((re.search(r"\btop ?(\d+)", query, re.IGNORECASE) or [0, 5])[1]) or 5, 10))
    return title + "\n" + "\n".join(f"{i}. {name.split(',')[0]} ({name.rsplit(' - ')[-1]}): {v:.0f} µg/m³" for i, (name, v) in enumerate(g.items(), 1))


def _span(m: re.Match, number: int, year: int) -> tuple[str, str]:
    """First and last day of the month or the week of it that ``_MONTH`` found."""
    days = monthrange(year, number)[1]
    start = {"first": 1, "second": 8, "third": 15, "last": days - 6}.get((m["which"] or "").lower())
    return str(date(year, number, start or 1)), str(date(year, number, start + 6 if start else days))


def _number(m: re.Match) -> int:
    return next(i for i, name in enumerate(_MONTHS, 1) if name.startswith(m["m"][:3].lower()))


_RANGE = re.compile(r"\b(?:between\s+(20\d\d)\s+and|(20\d\d)\s*(?:to|until|till|through|[-–—]))\s*(20\d\d)\b", re.IGNORECASE)


def _years(text: str) -> tuple[list[str], list[str]]:
    """(the years a question names, the years inside its ranges: 2020 to 2025 for "between 2019 and 2026")"""
    inside = [str(y) for a, b, end in _RANGE.findall(text) for y in range(int(a or b) + 1, int(end))]
    return list(dict.fromkeys(re.findall(r"\b20\d\d\b", text))), inside


def _asked(text: str, latest: str) -> tuple[str, list[tuple[str, str]]]:
    """(name, spans) of the months, or else the years, that a question names; ("", []) without one."""
    found, years = [m for m in _MONTH.finditer(text) if m["y"] or _number(m) >= 11], _years(text)[0]
    if found:
        return ", ".join(m[0].strip() for m in found), [_span(m, _number(m), int(m["y"] or (years or [latest[:4]])[-1])) for m in found]
    return ", ".join(years), [(f"{y}-01-01", f"{y}-12-31") for y in [*years, *_years(text)[1]]]


def period(query: str, names: list[str], language: str, pollutant: str = "no2", day: str | None = None, often: bool = False, year: str | None = None) -> str | None:
    """A day, a month, a week of it, or the worst day: what the stations measured then, and which ones measured most.
    ``often``: the question asks on how many days the limit was exceeded. ``year``: which one of several years in the question."""
    t, text = _text(language), indic.to_english(query)
    found, rank = list(_MONTH.finditer(text)), bool(_RANK.search(text) or _RANK.search(query)) and not _NOW.search(query)
    years, inside = _years(text) if rank and not found and not day else ([], [])
    if len(years) > 1 and not year:
        stored = set(_readings(pollutant)["date"].str[:4]) if inside and pollutant in ("no2", "pm25") else ()
        years = sorted({*years, *(y for y in inside if y in stored)})
        return "\n\n".join(dict.fromkeys(filter(None, (period(query, names, language, pollutant, often=often, year=y) for y in years))))
    year_only = year or (years[0] if years else None)
    if len(found) > 1 or not (day or found or year_only or _WORST.search(text) or ((rank or often) and pollutant != "no2")):
        return None  # two months are compared elsewhere
    number = _number(found[0]) if found else 0
    if found and not found[0]["y"] and number < 11:
        return None  # "may I ..."
    if pollutant not in ("no2", "pm25"):
        return t["no_history"].format(p=NAMES.get(pollutant, pollutant.upper()))
    everything, limit = _readings(pollutant), LIMITS[pollutant][1]
    first, last = everything["date"].min(), everything["date"].max()
    if day:
        first = last = day
    elif found:
        first, last = _span(found[0], number, int(found[0]["y"] or last[:4]))
    elif year_only:
        first, last = f"{year_only}-01-01", f"{year_only}-12-31"
    d = everything[everything["date"].between(first, last)]
    if d.empty:
        return t["no_readings"].format(p=NAMES[pollutant], day=day, first=everything["date"].min(), last=everything["date"].max()) if day else t["no_month"].format(month=found[0][0].strip() if found else year_only)
    d, place, note = _at(d, names, t)
    top_list = _top(d, query, t["ranked"] if not day else "\n") if place == "Mumbai" and (rank or day) else ""
    daily, top, over = d.groupby("date")["value"].mean(), d.loc[d["value"].idxmax()], int((d["value"] > limit).sum())
    if day:
        return note + t["day"].format(p=NAMES[pollutant], day=f"{day}, {place}", n=len(d), mean=d["value"].mean(), limit=limit, over=over, top_list=top_list)
    more = t["one_day"].format(worst=daily.idxmax()) if pollutant == "no2" else ""  # maps and reports are about NO2
    return note + t["period"].format(p=NAMES[pollutant], limit=limit, top_list=top_list, n=d["sensor_id"].nunique(), place=place, first=d["date"].min(), last=d["date"].max(),
                              days=len(daily), mean=d["value"].mean(), worst=daily.idxmax(), worst_mean=daily.max(), top=top["value"],
                              station=top["station"].split(",")[0], top_day=top["date"], over=over, readings=len(d)) + more


_WHERE = r"(?:in|near|nearby|at|on|by|here|there|close|around|next|beside|with|within|along|opposite|behind|far|for)"
# "live readings", not the verb in "I live in Worli"
LIVE = (r"(?<!\bi )(?<!\bwe )(?<!\byou )(?<!\bthey )(?<!\bwho )(?<!\bpeople )(?<!\bto )\blive\b"
        r"(?!\s+" + _WHERE + r"\b)"
        r"|\b(?:no[2₂]|pm ?2[. ]?5|pm ?10|aqi|air(?: quality)?|pollution|readings?|data|values?|levels?)\s+live\b")
NOT_LIVING = r"(?!\s+(?:live|living|stay|staying)\s+" + _WHERE + r"\b)"  # after "now" or "currently": "I currently live in Worli"
_NOW = re.compile(LIVE + r"|\b(?:now|today|currently|at (?:the moment|present))\b" + NOT_LIVING + r"|अभी|इस समय|आज|आत्ता|सध्या", re.IGNORECASE)
_YEARS = re.compile(r"\b(?:last|previous|past|this) year\b|\b2025\b.*\b2026\b|\b2026\b.*\b2025\b|\b(?:over|between|across) the (?:\w+ )?years\b|\btrends?\b|पिछले साल|मागील वर्ष|गेल्या वर्ष|pichh?le saal", re.IGNORECASE)
_CHANGE = re.compile(r"\b(?:vs|versus|trends?|(?:in|de)creas\w*|up|down|ris\w+|rose|fall\w*|fell|drop\w*|better|worse|improv\w*|chang\w*|compar\w*|higher|lower|more|less|cleaner|badh\w*|ghat\w*|kam)\b|बढ़|बढ|घट|वाढ|कमी|कम|बदल|तुलना|बेहतर", re.IGNORECASE)


def trend(query: str, names: list[str], language: str, pollutant: str = "no2") -> str | None:
    """"Did it go up or down since last year?": both years on the same calendar days at the same stations."""
    from ml_engine.report import accuracy

    if not (_YEARS.search(query) and _CHANGE.search(query)) or re.search(r"\b(?:tomorrow|forecast|next|will)\b", query, re.IGNORECASE):
        return None
    if pollutant not in ("no2", "pm25"):
        return _text(language)["no_history"].format(p=NAMES.get(pollutant, pollutant.upper()))
    t = _text(language)
    d, place, note = _at(_readings(pollutant), names, t)
    wide = d.assign(year=d["date"].str[:4], day=d["date"].str[5:]).pivot_table(index=["sensor_id", "day"], columns="year", values="value").dropna()
    if place != "Mumbai":  # all of Mumbai: the same stations and days as accuracy.years()
        wide = wide[wide.groupby("sensor_id")["2025"].transform("size") >= 20]
    if wide.empty:
        return None
    n = wide.index.get_level_values("sensor_id").nunique()
    a, b = wide.groupby("sensor_id").mean().mean()[["2025", "2026"]]
    change = (b / a - 1) * 100
    return note + t["trend"].format(p=NAMES[pollutant], place=place, word=t["same" if abs(change) < 5 else "up" if change > 0 else "down"], a=a, b=b, change=change,
                             n=n, days=wide.index.get_level_values("day").nunique(), one=t["one"] if n < 5 else t["map"].format(**accuracy.years()) if pollutant == "no2" else "")


LIMITS = {"no2": ("NO₂", 80, 25), "pm25": ("PM2.5", 60, 15), "pm10": ("PM10", 100, 45), "so2": ("SO₂", 80, 40)}  # 24 h, CPCB 2009 and WHO 2021
_VALUE = re.compile(r"\b(\d{1,3}(?:\.\d+)?) ?(?:ug|µg|μg|micrograms?|mcg)\b", re.IGNORECASE)
_JUDGE = re.compile(r"\b(?:ok|okay|safe|bad|good|high|low|fine|danger\w*|harmful|normal|limits?|who|legal|much)\b|ठीक|खराब|सुरक्षित|चांगल", re.IGNORECASE)


def value(query: str, pollutant: str, language: str) -> str | None:
    """"Is 75 µg ok?": the number against both 24-hour limits."""
    found = _VALUE.findall(query)
    if len(found) != 1 or pollutant not in LIMITS or not _JUDGE.search(query):
        return None
    t, v, (name, india, who) = _text(language), float(found[0]), LIMITS[pollutant]
    a, b = (t["above"].format(x=v / limit) if v > limit else t["within"] for limit in (india, who))
    return t["value"].format(v=v, p=name, india=india, who=who, a=a, b=b, both=t["gap"] if who < v <= india else "")


def two_pollutants(query: str, language: str) -> str | None:
    return _text(language)["two"] if re.search(r"\bno[2₂]\b", query, re.IGNORECASE) and re.search(r"\bpm ?2\.?5\b", query, re.IGNORECASE) \
        and re.search(r"\b(?:differen\w*|diffren\w*|worse|vs|versus|compare\w*|or)\b|फर्क|फ़र्क|अंतर|फरक", query, re.IGNORECASE) else None


def verdict(names: list[str], language: str, pollutant: str = "no2", query: str = "") -> str:
    """Which of several neighbourhoods the stations measured more in: in the months or years the question names, else in the latest season that all of them have."""
    from ml_engine.report import accuracy

    t, means = _text(language), {}
    if pollutant not in ("no2", "pm25"):
        return t["no_history"].format(p=NAMES.get(pollutant, pollutant.upper()))
    readings = _readings(pollutant)
    when, spans = _asked(indic.to_english(query), readings["date"].max())
    if spans:
        readings = readings[[any(a <= d <= b for a, b in spans) for d in readings["date"]]]
        if readings.empty:
            return t["no_month"].format(month=when)
    for name in names:
        near = places.stations(name)  # nearest first: a mean with a second station further away can turn the result around
        d = readings[readings["sensor_id"].isin({s["sensor_id"] for s in near})]
        for year, rows in d.groupby(d["date"].str[:4]) if not spans else [("", d)]:
            by = {i: g["value"].mean() for i, g in rows.groupby("sensor_id") if len(g) >= accuracy.MIN_DAYS}
            if station := next((s for s in near if s["sensor_id"] in by), None):
                means.setdefault(f"Nov-Dec {year}" if year else when, {})[name] = by[station["sensor_id"]]
    shared = [s for s in sorted(means) if len(means[s]) == len(names)]
    if not shared:
        return t["cannot"]
    ranked = sorted(means[shared[-1]].items(), key=lambda kv: -kv[1])
    close = ranked[0][1] - ranked[1][1] < 5
    return t["even" if close else "verdict"].format(p=NAMES[pollutant], period=shared[-1], values=", ".join(f"{n} {v:.0f} µg/m³" for n, v in ranked), more=ranked[0][0])
