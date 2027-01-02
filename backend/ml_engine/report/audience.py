"""The area report and the focus reports laid out for a researcher or an officer. The numbers are the ones of the general report.

Researcher: an IEEE conference paper, after "Preparation of Papers in Two-Column Format for Conference Proceedings Sponsored by IEEE".
Officer: an office note after the Central Secretariat Manual of Office Procedure (14th ed., paras 15 and 35): short, further
material in appendices, the dealing hand signs on the left and the officer on the right with name, designation and date."""

from __future__ import annotations

import io
import re
from datetime import date as Date, timedelta
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import BaseDocTemplate, Frame, Image as RLImage, KeepTogether, PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle

from . import accuracy, references as ref, station_check, texts as tx
from .analysis import NAAQS_24H, WHO_24H

AUDIENCES = ("general", "researcher", "officer")
ROMAN = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X")


def _stations(facts: dict) -> list[dict]:
    """The area's CPCB stations that day, highest first, and whether each was over the limit on the day before or after too."""
    day = Date.fromisoformat(facts["date"])
    beside = [dict(station_check.measured(str(day + timedelta(days=n)), facts["area"]["bbox"])) for n in (-1, 1)]
    return [{"station": name, "value": value, "over": value > NAAQS_24H,
             "twice": value > NAAQS_24H and any(d.get(name, 0) > NAAQS_24H for d in beside)}
            for name, value in station_check.measured(facts["date"], facts["area"]["bbox"])]


def _street(facts: dict, lang: str = "en") -> str:
    from app.services import street_readings

    return street_readings.text(facts["date"], facts["area"]["bbox"], lang)


def _p(text: str, style) -> Paragraph:
    from .pdf import _fmt_markup
    return Paragraph(_fmt_markup(text).replace("NOₓ", "NO<sub>x</sub>"), style)  # the serif font has no ₓ


def _map(facts: dict, page_w: float, share: float) -> list:
    """The day's map with its legend; the chat's picture with the stations on it when a focus report brings one."""
    from .pdf import _legend, map_image

    if facts.get("picture"):
        return [RLImage(io.BytesIO(facts["picture"]), width=page_w * share, height=page_w * share * 1.125)]
    shape = facts["surface_map"].shape
    image = map_image(facts["surface_map"], facts["hotspots"], facts["grid"], water=facts.get("water_mask"))
    legend = _legend(page_w * share)
    legend.hAlign = "CENTER"
    return [RLImage(image, width=page_w * share, height=page_w * share * shape[0] / shape[1]), legend]


# ── Researcher ────────────────────────────────────────────────────────────────

COLUMN, GAP = 88 * mm, 4 * mm  # IEEE, A4
SIDE, TOP, BOTTOM = 15 * mm, 19 * mm, 40 * mm


def paper_styles() -> dict[str, ParagraphStyle]:
    """IEEE type sizes, in Times."""
    text = dict(fontName="Times-Roman", textColor=colors.black)
    return {"title": ParagraphStyle("title", fontSize=24, leading=28, alignment=TA_CENTER, spaceAfter=10, **text),
            "author": ParagraphStyle("author", fontSize=11, leading=13, alignment=TA_CENTER, **text),
            "affiliation": ParagraphStyle("affiliation", fontSize=10, leading=12, alignment=TA_CENTER, **text),
            "section": ParagraphStyle("section", fontSize=10, leading=12, alignment=TA_CENTER, spaceBefore=9, spaceAfter=4, keepWithNext=1, **text),
            "sub": ParagraphStyle("sub", fontName="Times-Italic", fontSize=10, leading=12, spaceBefore=6, spaceAfter=3, keepWithNext=1),
            "body": ParagraphStyle("body", fontSize=10, leading=12, firstLineIndent=3.5 * mm, alignment=TA_JUSTIFY, **text),
            "abstract": ParagraphStyle("abstract", fontName="Times-Bold", fontSize=9, leading=10.5, firstLineIndent=3.5 * mm, spaceAfter=5, alignment=TA_JUSTIFY),
            "caption": ParagraphStyle("caption", fontSize=8, leading=9.5, alignment=TA_CENTER, spaceBefore=5, spaceAfter=3, **text),
            "table": ParagraphStyle("table", fontSize=8, leading=9.5, alignment=TA_CENTER, spaceBefore=6, spaceAfter=3, keepWithNext=1, **text),
            "ref": ParagraphStyle("ref", fontSize=8, leading=9.5, leftIndent=16, firstLineIndent=-16, spaceAfter=1.5, splitLongWords=1, **text),
            "cell": ParagraphStyle("cell", fontSize=8, leading=9.5, **text)}


def _small_caps(text: str, size: float) -> str:
    """Capitals with the first letter of each word larger; a word with a digit or a unit stays as it is."""
    return " ".join(f'{w[0].upper()}<font size="{size}">{w[1:].upper()}</font>' if re.fullmatch(r"[A-Za-z-]+[,.:]?", w) else w for w in text.split(" "))


def _ruled(rows: list[list[str]], st: dict, widths: list[float]) -> Table:
    """A table with horizontal rules only and no colour."""
    table = Table([[_p(c, st["cell"]) for c in row] for row in rows], colWidths=widths, repeatRows=1)
    table.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 0.9, colors.black), ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
                               ("LINEBELOW", (0, -1), (-1, -1), 0.9, colors.black), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
                               ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]))
    return table


def build_paper(facts: dict) -> bytes:
    """The PDF: title across the page, then two columns; no page numbers, as IEEE asks."""
    st = paper_styles()
    head = _paper_head(facts, st)
    wide = A4[0] - 2 * SIDE
    used = sum(p.wrap(wide, A4[1])[1] + p.style.spaceAfter for p in head) + 8 * mm

    def title(canvas, _doc):
        y = A4[1] - TOP
        for p in head:
            y -= p.wrap(wide, A4[1])[1]
            p.drawOn(canvas, SIDE, y)
            y -= p.style.spaceAfter

    def columns(height: float) -> list[Frame]:
        return [Frame(x, BOTTOM, COLUMN, height, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0) for x in (SIDE, SIDE + COLUMN + GAP)]

    buf, full = io.BytesIO(), A4[1] - TOP - BOTTOM
    doc = BaseDocTemplate(buf, pagesize=A4, title=f"NO2 paper {facts['area']['name']} {facts['date']}", author="AirQ Insight")
    doc.addPageTemplates([PageTemplate("first", columns(full - used), onPage=title, autoNextPageTemplate="later"), PageTemplate("later", columns(full))])
    doc.build(researcher_story(facts, st, COLUMN))
    return buf.getvalue()


def _paper_head(facts: dict, st: dict) -> list[Paragraph]:
    kind = {"case": "A Neighbourhood Case Study", "sources": "Contributors to the Estimate", "drone": "Where a Drone Survey Was Needed"}.get(facts.get("focus"), "A Satellite-Based Estimate")
    return [_p(f"Ground-Level Nitrogen Dioxide in {escape(facts['area']['name'])} on {tx.fmt_date(facts['date'], 'en')}: {kind}", st["title"]),
            _p("AirQ Insight", st["author"]), _p("Computer-generated report, not peer reviewed", st["affiliation"])]


def _research(lines: list[str], section, sub, cite, st: dict) -> list:
    """``research_service.start`` in the paper's form: its links become numbered references."""
    by_link = {p[5]: key for key, p in ref.PAPERS.items()}

    def text(line: str) -> str:
        line = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", lambda m: cite(by_link[m[2]]) if m[2] in by_link else f"{m[1]}, {m[2].split('?')[0]}" if m[2].startswith("/") else m[1], line)
        line = re.sub(r"\((\[\d+\])\)", r"\1", line).removeprefix("- ").replace("`", "").replace("SO₂", "SO<sub>2</sub>")
        return re.sub(r"\*([^*]+)\*", r"<i>\1</i>", line.replace("**", "*"))

    story = [section("Starting Points for Further Research")] if lines else []
    for line in filter(None, lines):
        if m := re.fullmatch(r"\*\*(?:\d\. )?([^*:]+?)\*\*(.*)", line):
            story.append(sub(m[1]))
            if m[2].strip():
                story.append(_p(m[2].strip() + ".", st["body"]))
        else:
            story.append(_p(text(line), st["body"]))
    return story


def researcher_story(facts: dict, st: dict, page_w: float) -> list:
    from .pdf import trend_chart

    cited, numbers = [], {"table": 0, "figure": 0, "section": 0, "sub": 0}
    area, day, cur, m = escape(facts["area"]["name"]), tx.fmt_date(facts["date"], "en"), facts["current"], facts["model"]
    window = f"{tx.fmt_date(facts['window']['start'], 'en')} to {tx.fmt_date(facts['window']['end'], 'en')}"
    found, scores, cal, trend = _stations(facts), accuracy.scores(), m.get("calibration"), facts.get("trend")
    over = [s for s in found if s["over"]]
    res, ug = facts["data"]["resolution_m"], tx.UG

    def cite(*keys: str) -> str:
        cited.extend(k for k in keys if k not in cited)
        return ", ".join(f"[{cited.index(k) + 1}]" for k in keys)

    def section(text: str) -> Paragraph:
        numbers["section"] += 1
        numbers["sub"] = 0
        return _p(f"{ROMAN[numbers['section'] - 1]}. {_small_caps(text, 8)}", st["section"])

    def sub(text: str) -> Paragraph:
        numbers["sub"] += 1
        return _p(f"{chr(64 + numbers['sub'])}. {text}", st["sub"])

    def table(text: str, rows: list[list[str]], widths: list[float]) -> list:
        numbers["table"] += 1
        return [_p(f"TABLE {ROMAN[numbers['table'] - 1]}<br/>{_small_caps(text, 6)}", st["table"]), _ruled(rows, st, [page_w * w for w in widths]), Spacer(1, 7)]

    def figure(text: str) -> Paragraph:
        numbers["figure"] += 1
        return _p(f"Fig. {numbers['figure']}. {text}", st["caption"])

    measured = (f"the only CPCB station that reported that day was {'above' if over else 'not above'} {NAAQS_24H:.0f} {ug}" if len(found) == 1 else
                f"{len(over)} of {len(found)} CPCB stations exceeded {NAAQS_24H:.0f} {ug} that day" if over else
                f"none of the {len(found)} CPCB stations exceeded {NAAQS_24H:.0f} {ug} that day" if found else "no CPCB station reported that day")
    days_match = " and ".join(f"{s['match_days']:.2f}" for s in scores)
    lines = facts.get("drone_lines")
    story = [_p(f"<i>Abstract</i>\u2014Ground stations of the Central Pollution Control Board (CPCB) measure nitrogen dioxide (NO2) at few places in {area}. Sentinel-5P columns were "
                f"gap-filled, put on a grid of about {res} m and converted to ground-level concentrations with a model trained on CPCB stations. The estimated "
                f"area mean on {day} was {cur['mean']:.0f} {ug} and the highest cell {cur['max']:.0f} {ug}; {measured}. Against the stations in "
                f"Mumbai the map follows changes from day to day (correlation {days_match}) but underestimates high concentrations, so exceedances are identified from CPCB stations, not from the map.", st["abstract"]),
             _p("<i>Index Terms</i>\u2014air quality, CPCB, downscaling, India, nitrogen dioxide, Sentinel-5P, TROPOMI", st["abstract"]),
             section("Introduction"),
             _p(f"NO2 from combustion is linked to childhood asthma in cities {cite('anenberg')}. India's 24-hour limit is {NAAQS_24H:.0f} {ug} {cite('naaqs')} and "
                f"the guideline of the World Health Organization (WHO) is {WHO_24H:.0f} {ug} {cite('who')}. Satellite columns have long been used to infer ground-level NO2 {cite('lamsal')}, and "
                f"the next section compares such studies with this report. For Mumbai, emission inventories exist {cite('mangaraj', 'mpcb')}. This report applies such a method to {area} and states its error.", st["body"]),
             # every statement about a study below is taken from its abstract
             section("Related Work"), sub("Ground-Level NO2 from Satellites"),
             _p(f"Lee et al. estimated long-term average NO2 in California at 500 m from TROPOMI and land use, with a cross-validated R\u00b2 of 0.76 {cite('lee')}. "
                f"Goldberg et al. compared annual TROPOMI columns with surface concentrations in the United States (R\u00b2 = 0.66) {cite('goldberg')}. Both concern averages over a year or "
                f"longer. This report estimates single days, which is harder: its model explains {(m['unseen_city_r2'] or 0) * 100:.0f}% of the variance in cities left out of training, so the figures are not directly comparable.", st["body"]),
             sub("Studies in India"),
             _p(f"Siddiqui et al. used TROPOMI and CPCB stations in Delhi and found similar falls in NO2 in the first 2020 lockdown phase against 2019, about 66.5% and 61% {cite('siddiqui')}. "
                f"Biswal et al. followed NO2 columns over 131 polluted Indian cities from 2005 to 2023 {cite('biswal')}. These studies describe change over time; this report describes one day in one area.", st["body"]),
             sub("Emissions of Cities and Single Sources"),
             _p(f"Beirle et al. derived the emissions of megacities from NO2 patterns downwind {cite('beirle2011')}, and later resolved single power plants by combining TROPOMI with wind fields {cite('beirle2019')}. "
                f"Saw et al. estimated the emissions of nine thermal power plants within 300 km of Delhi {cite('saw')}. This report does not estimate emissions and cannot assign NO2 to a single source.", st["body"]),
             section("Data and Methods"), sub("Data"), _p("Table I lists the inputs.", st["body"]),
             *table("Input data",
                    [["Data", "Use", "Ref."],
                     ["Sentinel-5P TROPOMI tropospheric NO2 column, stored at 0.035\u00b0 (about 3.9 km)", "Main input", cite("veefkind", "vangeffen")],
                     ["CPCB and state board stations, daily means, through OpenAQ", "Training, calibration, comparison", cite("naaqs")],
                     ["ERA5-Land weather", "Input", cite("era5")], ["NASA GEOS-CF mixing height (estimated from October 2026 on)", "Input", cite("geoscf")]],
                    [0.55, 0.27, 0.18]),
             sub("Model"),
             _p(f"Cloud gaps were filled with a random forest {cite('forest')}. The column was put on a grid of about {res} m with "
                + (f"XGBoost {cite('xgboost')}, a random forest and LightGBM {cite('lightgbm')}" if m.get("ensemble") else f"XGBoost {cite('xgboost')}")
                + f", using roads, buildings, land and weather. A second model, trained on 212 CPCB stations in 115 cities, converts it to ground level. In cities left out of "
                f"training it explains {(m['unseen_city_r2'] or 0) * 100:.0f}% of the variance, with a root-mean-square error (RMSE) of {m['rmse']} {ug}."
                + (f" Values here are multiplied by {cal['factor']}, fitted on {cal['stations']} local stations; on stations and periods left out of that fit the RMSE is "
                   f"{cal['validation']['after']['rmse']} {ug} and the mean bias {cal['validation']['after']['bias']} {ug}." if cal else "")
                + f" Contributions to an estimate are Shapley additive explanations (SHAP) {cite('shap')}.", st["body"]),
             section("Results")]

    plain = ParagraphStyle("plain", parent=st["body"], alignment=TA_LEFT, splitLongWords=1)  # a web address would stretch a justified line
    for line in lines or []:
        text = re.sub(r"\*\*(.+?)\*\*", r"\1", escape(line))
        story.append(sub(re.sub(r"^#+ (\d+\. )?", "", text)) if line.startswith("#") else _p(re.sub(r"^- ", "\u2022 ", text), plain if "http" in text else st["body"]))
    if not lines:
        story += [sub("Concentrations"), _p(f"The mean over {area} was {cur['mean']:.1f} {ug}, and {tx.pct(cur['share_above_who'])}% of the area was above the WHO guideline.", st["body"]),
                  *table(f"Estimated ground-level NO2, {day}", [["Statistic", f"Value ({ug})"], ["Area mean", f"{cur['mean']:.1f}"], ["95th percentile of cells", f"{cur['p95']:.1f}"],
                         [f"Highest cell (near {escape(cur['max_near'])})", f"{cur['max']:.1f}"], [f"Mean, {window}", f"{facts['window_stats']['mean']:.1f}"]], [0.68, 0.32])]
    if not lines or facts.get("picture"):
        story.append(KeepTogether([Spacer(1, 5), *_map(facts, page_w, 0.98 if facts.get("picture") else 0.55), figure(f"Estimated ground-level NO2 ({ug}), {day}. " + (
            "Circles are CPCB stations." if facts.get("picture") else "Numbers mark the places listed as highest."))]))
    if found:
        story += [sub("Station Measurements"), _p(f"Of the CPCB stations in or within {station_check.VERIFY_KM:.0f} km of the area, {len(found)} reported that day.", st["body"]),
                  *table(f"Daily mean NO2 at CPCB stations, {day}", [["Station", f"NO2 ({ug})", f"Above {NAAQS_24H:.0f}"],
                         *([escape(s["station"]), f"{s['value']:.0f}", "yes" if s["over"] else "no"] for s in found)], [0.56, 0.24, 0.2])]
    if street := _street(facts):
        story.append(_p(escape(street), st["body"]))
    if trend and not lines:
        story += [sub("Change over the Period"), _p(" ".join(tx.trend_texts(facts, "en")), st["body"]),
                  KeepTogether([Spacer(1, 5), trend_chart(trend, page_w, 120), figure(f"Daily area mean NO2 ({ug}): observed (blue), weather-adjusted (green), national limit (red, dashed).")])]

    measures = [("Stations", "stations"), ("Station days", "station_days"), (f"RMSE ({ug})", "rmse"), (f"RMSE of always answering the mean ({ug})", "error_of_average"),
                ("Correlation, days", "match_days"), ("Correlation, places", "match_places")]
    story += [section("Validation"), _p("The map was compared with CPCB stations in Mumbai on all stored days. Some of these stations were used for the local factor, so this is not a fully independent test.", st["body"]),
              *table("The map against CPCB stations", [["Measure", *(s["period"] for s in scores)], *([name, *(str(s[k]) for s in scores)] for name, k in measures),
                     *([f"{who} mean on station days above {NAAQS_24H:.0f} ({ug})", *(str(s[k]) for s in scores)] for who, k in (("Station", "above_limit_cpcb"), ("Map", "above_limit_map")))], [0.5, *([0.5 / len(scores)] * len(scores))]),
              section("Discussion and Limitations"),
              _p(f"The map follows cleaner and dirtier days better than cleaner and dirtier places, and its error is close to that of always answering the mean. Differences between neighbourhoods "
                 f"should therefore not be read from it. On days above the limit it reads far too low (see the table above), so a low map value does not show that a place was within the limit. The satellite passes once a day, around 13:30, while many high readings occur at night, and TROPOMI columns have known errors of their own "
                 f"{cite('verhoelst')}. Tests that do not separate places can overstate the skill of such maps {cite('roberts', 'ploton')}. SHAP values explain the model, not emissions: they do not show who emitted the NO2.", st["body"]),
              *_research(facts.get("research") or [], section, sub, cite, st),
              section("Conclusion"),
              _p(f"The estimated mean in {area} on {day} was {cur['mean']:.0f} {ug}, and {measured}. Where the two differ, the station readings count: the map is a guide to where to look, not proof that the limit was met.", st["body"]),
              section("Data Availability"),
              _p("Every station day with its map value (CSV), the map with its error (GeoTIFF) and the model run number can be downloaded from the running app under /api/v1/evidence. "
                 f"The map files have no licence yet. Cite as: AirQ Insight, computer-generated report on {area}, {day}, made in {Date.today().year}.", plain),
              _p(_small_caps("Acknowledgment", 8), st["section"]),
              _p("This report contains modified Copernicus Sentinel data and ERA5-Land data of the Copernicus Climate Change Service, mixing heights from NASA GEOS-CF, and CPCB readings obtained through OpenAQ.", st["body"]),
              _p(_small_caps("References", 8), st["section"])]
    return story + [_p(f"[{n}] {ref.citation(k)}", st["ref"]) for n, k in enumerate(cited, start=1)]


# ── Officer ───────────────────────────────────────────────────────────────────

NOTE = {
    "en": {"title": "NOTE", "draft": "Draft prepared by software. An officer must check and sign it before use.",
           "file": "File no.", "subject": "Subject",
           "a": "Appendix I: Evidence", "c": "Appendix II: What the law allows", "e": "Appendix III: Method and limits",
           "subject_text": "High nitrogen dioxide (NO2) in {area} on {day}: proposal for inspection", "subject_none": "Nitrogen dioxide (NO2) in {area} on {day}",
           "office": "Office", "seen": "The CPCB readings and the satellite map for {day} have been examined. Details are in Appendix I.",
           "rule": "The 24-hour limit for NO2 is 80 {ug}. It must be met 98% of the time in a year and may not be exceeded on two days of monitoring in a row (National Ambient Air Quality Standards, notification B-29016/20/90/PCI-L of 18 November 2009).",
           "powers": "Under the Air (Prevention and Control of Pollution) Act, 1981, MPCB may have a plant entered and inspected (s. 24), take samples (s. 26), check consent and emission limits (s. 21, 22) and give directions (s. 31A). Details are in Appendix II.",
           "limits": "This evidence shows where to look. It does not show who is responsible, and it is not enough for a notice or a penalty. The method and its error are in Appendix III.",
           "ask": "If approved, the following may be done:", "ask_none": "No inspection is proposed. The following may be done:", "by": "by",
           "order": "<b>Point for decision:</b> whether the action in para {para} may be approved. Submitted for orders, please.",
           "sign_name": "Name", "sign_post": "Designation", "sign_date": "Date", "left": "(Signature of dealing hand)", "right": "(Signature of officer)",
           "over": "<b>Inspection proposed.</b> CPCB stations above the 24-hour limit of 80 {ug}: {n} of {all} ({names}).",
           "over_case": "<b>Inspection proposed.</b> The CPCB station here measured more than the 24-hour limit of 80 {ug}: {names}. Appendix I lists the places to check.",
           "none": "<b>No inspection is proposed from this day's readings.</b> None of the {all} CPCB stations was above 80 {ug}; the highest was {names}.",
           "none_one": "<b>No inspection is proposed from this day's readings.</b> The only CPCB station here was not above 80 {ug}: {names}.",
           "offices": ("MPCB with the BMC ward office", "MPCB with the local municipal corporation"),
           "no_station": "<b>No decision can rest on this day.</b> No CPCB station reported here, and the map alone cannot show that the limit was met.",
           "twice": "Above the limit on the day before or after as well: {names}. The standard does not allow two days of monitoring in a row.",
           "once": "None of them was above the limit on the day before or after, as far as readings exist.",
           "cols": ["CPCB station", "NO2 ({ug})", "Above 80", "Also the day before or after"], "yes": "Yes", "no": "No",
           "spots": "Highest places on the map (estimates, to be checked on the ground)", "map": "Map of the day: model estimate, not a measurement.",
           "law": ["Provision", "What it allows", "Who can use it"],
           "steps": [("Confirm the readings with the station's operator", "MPCB"), ("Visit the places in Appendix I, at the hours when readings are high", "{office}"),
                     ("Check consent and emission records of plants found there; sample under s. 26 if needed", "MPCB"), ("Check pollution certificates on the main roads nearby", "Traffic police, transport department")],
           "steps_none": [("Keep watching the CPCB readings", "MPCB")]},
    "hi": {"title": "टिप्पणी", "draft": "यह मसौदा सॉफ़्टवेयर ने बनाया है। उपयोग से पहले अधिकारी इसे जाँचें और हस्ताक्षर करें।",
           "file": "फ़ाइल सं.", "subject": "विषय",
           "a": "परिशिष्ट I: सबूत", "c": "परिशिष्ट II: कानून क्या अनुमति देता है", "e": "परिशिष्ट III: विधि और सीमाएँ",
           "subject_text": "{day} को {area} में अधिक नाइट्रोजन डाइऑक्साइड (NO2): निरीक्षण का प्रस्ताव", "subject_none": "{day} को {area} में नाइट्रोजन डाइऑक्साइड (NO2)",
           "office": "कार्यालय", "seen": "{day} की CPCB रीडिंग और उपग्रह नक्शे की जाँच की गई। विवरण परिशिष्ट I में है।",
           "rule": "NO2 की 24 घंटे की सीमा 80 {ug} है। साल में 98% समय इसका पालन ज़रूरी है और लगातार दो निगरानी दिनों में यह पार नहीं होनी चाहिए (राष्ट्रीय परिवेशी वायु गुणवत्ता मानक, अधिसूचना B-29016/20/90/PCI-L, 18 नवंबर 2009)।",
           "powers": "वायु (प्रदूषण निवारण और नियंत्रण) अधिनियम, 1981 के तहत MPCB संयंत्र में प्रवेश और निरीक्षण करा सकता है (धारा 24), नमूने ले सकता है (धारा 26), सहमति और उत्सर्जन सीमा जाँच सकता है (धारा 21, 22) और निर्देश दे सकता है (धारा 31A)। विवरण परिशिष्ट II में है।",
           "limits": "यह सबूत बताता है कि कहाँ देखना है। यह नहीं बताता कि ज़िम्मेदार कौन है, और नोटिस या दंड के लिए काफ़ी नहीं है। विधि और उसकी त्रुटि परिशिष्ट III में है।",
           "ask": "अनुमोदन होने पर ये कार्य किए जा सकते हैं:", "ask_none": "निरीक्षण प्रस्तावित नहीं है। यह किया जा सकता है:", "by": "तारीख तक:",
           "order": "<b>निर्णय का बिंदु:</b> क्या पैरा {para} की कार्रवाई अनुमोदित की जाए। आदेशार्थ प्रस्तुत।",
           "sign_name": "नाम", "sign_post": "पदनाम", "sign_date": "दिनांक", "left": "(संबंधित सहायक के हस्ताक्षर)", "right": "(अधिकारी के हस्ताक्षर)",
           "over": "<b>निरीक्षण प्रस्तावित।</b> {all} में से {n} CPCB स्टेशन 24 घंटे की सीमा 80 {ug} से ऊपर थे: {names}।",
           "over_case": "<b>निरीक्षण प्रस्तावित।</b> यहाँ के CPCB स्टेशन ने 24 घंटे की सीमा 80 {ug} से ज़्यादा मापा: {names}। जाँच की जगहें परिशिष्ट I में हैं।",
           "none": "<b>इस दिन की रीडिंग से निरीक्षण प्रस्तावित नहीं है।</b> {all} CPCB स्टेशनों में से कोई 80 {ug} से ऊपर नहीं था; सबसे ज़्यादा {names} था।",
           "none_one": "<b>इस दिन की रीडिंग से निरीक्षण प्रस्तावित नहीं है।</b> यहाँ का एकमात्र CPCB स्टेशन 80 {ug} से ऊपर नहीं था: {names}।",
           "offices": ("MPCB और BMC वार्ड कार्यालय", "MPCB और स्थानीय नगर निगम"),
           "no_station": "<b>इस दिन के आधार पर निर्णय नहीं हो सकता।</b> यहाँ किसी CPCB स्टेशन की रीडिंग नहीं है, और केवल नक्शा यह नहीं दिखा सकता कि सीमा का पालन हुआ।",
           "twice": "एक दिन पहले या बाद में भी सीमा से ऊपर: {names}। मानक लगातार दो निगरानी दिनों की अनुमति नहीं देता।",
           "once": "उपलब्ध रीडिंग के अनुसार इनमें से कोई एक दिन पहले या बाद में सीमा से ऊपर नहीं था।",
           "cols": ["CPCB स्टेशन", "NO2 ({ug})", "80 से ऊपर", "एक दिन पहले या बाद में भी"], "yes": "हाँ", "no": "नहीं",
           "spots": "नक्शे पर सबसे ऊँची जगहें (अनुमान, ज़मीन पर जाँचें)", "map": "उस दिन का नक्शा: मॉडल का अनुमान, माप नहीं।",
           "law": ["प्रावधान", "क्या अनुमति देता है", "कौन उपयोग कर सकता है"],
           "steps": [("स्टेशन चलाने वाले से रीडिंग की पुष्टि करें", "MPCB"), ("परिशिष्ट I की जगहों पर उन घंटों में जाएँ जब रीडिंग ऊँची रहती है", "{office}"),
                     ("वहाँ मिले संयंत्रों की सहमति और उत्सर्जन रिकॉर्ड जाँचें; ज़रूरत हो तो धारा 26 के तहत नमूना लें", "MPCB"), ("पास की मुख्य सड़कों पर प्रदूषण प्रमाणपत्र जाँचें", "यातायात पुलिस, परिवहन विभाग")],
           "steps_none": [("CPCB रीडिंग पर नज़र रखें", "MPCB")]},
    "mr": {"title": "टिप्पणी", "draft": "हा मसुदा सॉफ्टवेअरने तयार केला आहे. वापरण्यापूर्वी अधिकाऱ्याने तो तपासून सही करावी.",
           "file": "फाइल क्र.", "subject": "विषय",
           "a": "परिशिष्ट I: पुरावे", "c": "परिशिष्ट II: कायदा काय परवानगी देतो", "e": "परिशिष्ट III: पद्धत आणि मर्यादा",
           "subject_text": "{day} रोजी {area} मध्ये जास्त नायट्रोजन डायऑक्साइड (NO2): तपासणीचा प्रस्ताव", "subject_none": "{day} रोजी {area} मधील नायट्रोजन डायऑक्साइड (NO2)",
           "office": "कार्यालय", "seen": "{day} च्या CPCB रीडिंग आणि उपग्रह नकाशा तपासला. तपशील परिशिष्ट I मध्ये आहे.",
           "rule": "NO2 ची 24 तासांची मर्यादा 80 {ug} आहे. वर्षातील 98% वेळ ती पाळली गेली पाहिजे आणि सलग दोन मोजणी दिवशी ती ओलांडली जाऊ नये (राष्ट्रीय परिवेशी हवा गुणवत्ता मानके, अधिसूचना B-29016/20/90/PCI-L, 18 नोव्हेंबर 2009).",
           "powers": "हवा (प्रदूषण प्रतिबंध व नियंत्रण) अधिनियम, 1981 नुसार MPCB कारखान्यात प्रवेश व तपासणी करवू शकते (कलम 24), नमुने घेऊ शकते (कलम 26), संमती व उत्सर्जन मर्यादा तपासू शकते (कलम 21, 22) आणि निर्देश देऊ शकते (कलम 31A). तपशील परिशिष्ट II मध्ये आहे.",
           "limits": "हा पुरावा कुठे पाहायचे ते दाखवतो. जबाबदार कोण हे तो दाखवत नाही, आणि नोटीस किंवा दंडासाठी तो पुरेसा नाही. पद्धत आणि तिची त्रुटी परिशिष्ट III मध्ये आहे.",
           "ask": "मंजुरी मिळाल्यास पुढील कामे करता येतील:", "ask_none": "तपासणी प्रस्तावित नाही. पुढील काम करता येईल:", "by": "तारखेपर्यंत:",
           "order": "<b>निर्णयाचा मुद्दा:</b> परिच्छेद {para} मधील कारवाई मंजूर करावी का. आदेशार्थ सादर.",
           "sign_name": "नाव", "sign_post": "पदनाम", "sign_date": "दिनांक", "left": "(संबंधित सहाय्यकाची सही)", "right": "(अधिकाऱ्याची सही)",
           "over": "<b>तपासणी प्रस्तावित.</b> {all} पैकी {n} CPCB केंद्रे 24 तासांच्या 80 {ug} मर्यादेपेक्षा वर होती: {names}.",
           "over_case": "<b>तपासणी प्रस्तावित.</b> येथील CPCB केंद्राने 24 तासांच्या 80 {ug} मर्यादेपेक्षा जास्त मोजले: {names}. तपासायची ठिकाणे परिशिष्ट I मध्ये आहेत.",
           "none": "<b>या दिवसाच्या रीडिंगवरून तपासणी प्रस्तावित नाही.</b> {all} CPCB केंद्रांपैकी एकही 80 {ug} च्या वर नव्हते; सर्वाधिक {names} होते.",
           "none_one": "<b>या दिवसाच्या रीडिंगवरून तपासणी प्रस्तावित नाही.</b> येथील एकमेव CPCB केंद्र 80 {ug} च्या वर नव्हते: {names}.",
           "offices": ("MPCB आणि BMC विभाग कार्यालय", "MPCB आणि स्थानिक महानगरपालिका"),
           "no_station": "<b>या दिवसावरून निर्णय घेता येत नाही.</b> येथे CPCB केंद्राची रीडिंग नाही, आणि फक्त नकाशा मर्यादा पाळली गेली हे दाखवू शकत नाही.",
           "twice": "आदल्या किंवा पुढच्या दिवशीही मर्यादेच्या वर: {names}. मानक सलग दोन मोजणी दिवसांची परवानगी देत नाही.",
           "once": "उपलब्ध रीडिंगनुसार यापैकी एकही आदल्या किंवा पुढच्या दिवशी मर्यादेच्या वर नव्हते.",
           "cols": ["CPCB केंद्र", "NO2 ({ug})", "80 च्या वर", "आदल्या किंवा पुढच्या दिवशीही"], "yes": "होय", "no": "नाही",
           "spots": "नकाशावरील सर्वाधिक ठिकाणे (अंदाज, प्रत्यक्ष तपासा)", "map": "त्या दिवसाचा नकाशा: मॉडेलचा अंदाज, मोजमाप नाही.",
           "law": ["तरतूद", "काय परवानगी देते", "कोण वापरू शकते"],
           "steps": [("केंद्र चालवणाऱ्याकडून रीडिंगची खात्री करा", "MPCB"), ("परिशिष्ट I मधील ठिकाणी रीडिंग जास्त असते त्या वेळी भेट द्या", "{office}"),
                     ("तिथे आढळलेल्या कारखान्यांची संमती आणि उत्सर्जन नोंदी तपासा; गरज असल्यास कलम 26 नुसार नमुना घ्या", "MPCB"), ("जवळच्या मुख्य रस्त्यांवर प्रदूषण प्रमाणपत्रे तपासा", "वाहतूक पोलीस, परिवहन विभाग")],
           "steps_none": [("CPCB रीडिंगवर लक्ष ठेवा", "MPCB")]},
}


def _grid(rows: list[list[str]], st: dict, widths: list[float]) -> Table:
    """A plain black-ruled table, for office paper."""
    table = Table([[_p(f"<b>{c}</b>" if i == 0 else c, st["cell"]) for c in row] for i, row in enumerate(rows)], colWidths=widths, repeatRows=1)
    table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.black), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    return table


def officer_story(facts: dict, lang: str, st: dict, page_w: float) -> list:
    from .pdf import _flight_plan_sections, _fmt_markup, _focus_line

    n, area, day, lines = NOTE[lang], escape(facts["area"]["name"]), tx.fmt_date(facts["date"], lang), facts.get("drone_lines")
    st = {k: ParagraphStyle(f"note_{k}", parent=v, textColor=v.textColor if k in ("head", "badge", "badged") else colors.black) for k, v in st.items()}
    st["body"] = ParagraphStyle("note_body", parent=st["body"], fontSize=11, leading=16, spaceAfter=7)
    st["h2"] = ParagraphStyle("note_h2", parent=st["h2"], fontSize=12, leading=16)
    title = ParagraphStyle("note_title", parent=st["h2"], fontSize=14, leading=18, alignment=TA_CENTER)
    para = ParagraphStyle("note_para", parent=st["body"], leftIndent=22)
    item = ParagraphStyle("note_item", parent=st["body"], leftIndent=44, bulletIndent=22, spaceAfter=3)
    found = _stations(facts)
    over = [s for s in found if s["over"]]
    twice = [s for s in over if s["twice"]]
    named = lambda rows: ", ".join(f"{escape(s['station'])} {s['value']:.0f}" for s in rows)  # noqa: E731
    say = lambda key, rows=(): n[key].format(n=len(over), all=len(found), ug=tx.UG, names=named(rows), day=day)  # noqa: E731
    lead = lambda text: re.sub(r"^<b>.*?</b> ", "", text)  # noqa: E731 - the proposal has its own paragraph

    if over:
        facts_text = f"{lead(say('over_case' if facts.get('focus') == 'case' else 'over', over))} {say('twice', twice) if twice else say('once')}"
    else:
        facts_text = lead(say("none_one" if len(found) == 1 else "none", found[:1])) if found else say("no_station")
    if street := _street(facts, lang):
        facts_text += f" {escape(street)}"
    in_mumbai = all(station_check.city(s["station"]) == "Mumbai" for s in over)  # the BMC has no say in Navi Mumbai or Thane
    points = [say("seen"), facts_text, say("rule"), *([n["powers"]] if over else []), n["limits"], n["ask" if over else "ask_none"]]
    blank = "_" * 22
    head = Table([[_p(f"{n['file']} {blank}", st["cell"]), _p(f"{n['office']}: {blank}", st["cell"])]], colWidths=[page_w / 2] * 2)
    sign = lambda who, post: "<br/>".join([blank, who, f"{n['sign_name']}: {blank}", *([f"{n['sign_post']}: {blank}"] if post else []), f"{n['sign_date']}: {blank}"])  # noqa: E731
    story = [head, Spacer(1, 6), _p(f"<u>{n['title']}</u>", title), _p(f"<b>{n['subject']}: {n['subject_text' if over else 'subject_none'].format(area=area, day=day)}</b>", st["body"]), Spacer(1, 4),
             *(Paragraph(_fmt_markup(text), para, bulletText=f"{i}.") for i, text in enumerate(points, start=1)),
             *(Paragraph(_fmt_markup(f"{what} ({who.format(office=n['offices'][0 if in_mumbai else 1])}), {n['by']} {'_' * 12}"), item, bulletText=f"({chr(97 + i)})") for i, (what, who) in enumerate(n["steps" if over else "steps_none"])),
             Spacer(1, 4), Paragraph(n["order"].format(para=len(points)), para, bulletText=f"{len(points) + 1}."),
             KeepTogether([Spacer(1, 22), Table([[_p(sign(n["left"], False), st["cell"]), "", _p(sign(n["right"], True), st["cell"])]], colWidths=[page_w * 0.38, page_w * 0.2, page_w * 0.42],
                                                style=[("VALIGN", (0, 0), (-1, -1), "TOP")]), Spacer(1, 8), _p(n["draft"], st["small"])]),
             PageBreak(), _p(n["a"], st["h2"])]

    st["body"] = ParagraphStyle("note_appendix", parent=st["body"], fontSize=10, leading=14, spaceAfter=4)
    if found:
        story += [_grid([[c.format(ug=tx.UG) for c in n["cols"]], *([escape(s["station"]), f"{s['value']:.0f}", n["yes" if s["over"] else "no"],
                                                                     (n["yes" if s["twice"] else "no"] if s["over"] else "–")] for s in found)],
                        st, [page_w * w for w in (0.42, 0.16, 0.16, 0.26)]), Spacer(1, 8)]
    if lines:
        story += [_focus_line(line, st) for line in lines]
    else:
        story += [KeepTogether([_p(f"<b>{n['spots']}</b>", st["body"]),
                  _grid([[tx.T[lang]["location"], tx.T[lang]["value"]], *([escape(h["near"]), f"{h['value']:.0f}"] for h in facts["hotspots"])], st, [page_w * 0.7, page_w * 0.3])]), Spacer(1, 8)]
    if not lines or facts.get("picture"):
        story.append(KeepTogether([*_map(facts, page_w, 0.5), _p(n["map"], st["small"])]))

    story += [_p(n["c"], st["h2"]),
              _grid([n["law"], *([f'<link href="{escape(link)}"><u>{law}</u></link>', *words[lang]] for law, link, words in ref.LAWS)],
                    st, [page_w * 0.24, page_w * 0.5, page_w * 0.26]), Spacer(1, 4), *(_p(f"• {note}", st["small"]) for note in ref.LAW_NOTES[lang]),
              KeepTogether([_p(n["e"], st["h2"]), _p(tx.method_text(facts, lang), st["small"])])]
    return story + _flight_plan_sections(facts, lang, st, page_w)
