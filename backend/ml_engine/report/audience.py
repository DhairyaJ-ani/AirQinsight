"""The area report and the focus reports laid out for a researcher (a paper: abstract to references) or an officer (a note for the
file: what to decide, evidence, law, action). The numbers are the ones of the general report; only order and wording differ."""

from __future__ import annotations

import io
import re
from datetime import date as Date, timedelta
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Image as RLImage, KeepTogether, Paragraph, Spacer, Table, TableStyle

from . import accuracy, references as ref, station_check, texts as tx
from .analysis import NAAQS_24H, WHO_24H

AUDIENCES = ("general", "researcher", "officer")


def _stations(facts: dict) -> list[dict]:
    """The area's CPCB stations that day, highest first, and whether each was over the limit on the day before or after too."""
    day = Date.fromisoformat(facts["date"])
    beside = [dict(station_check.measured(str(day + timedelta(days=n)), facts["area"]["bbox"])) for n in (-1, 1)]
    return [{"station": name, "value": value, "over": value > NAAQS_24H,
             "twice": value > NAAQS_24H and any(d.get(name, 0) > NAAQS_24H for d in beside)}
            for name, value in station_check.measured(facts["date"], facts["area"]["bbox"])]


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

def paper_styles() -> dict[str, ParagraphStyle]:
    """Black serif type, justified, as journals print it."""
    text = dict(fontName="Times-Roman", textColor=colors.black)
    bold = dict(fontName="Times-Bold", textColor=colors.black)
    return {"title": ParagraphStyle("title", fontSize=17, leading=21, alignment=TA_CENTER, spaceAfter=6, **bold),
            "subtitle": ParagraphStyle("subtitle", fontSize=10, leading=13, alignment=TA_CENTER, **text),
            "h2": ParagraphStyle("h2", fontSize=12.5, leading=16, spaceBefore=11, spaceAfter=4, keepWithNext=1, **bold),
            "h3": ParagraphStyle("h3", fontName="Times-BoldItalic", fontSize=10.5, leading=14, spaceBefore=6, spaceAfter=2, keepWithNext=1),
            "body": ParagraphStyle("body", fontSize=10.5, leading=14, spaceAfter=5, **text),
            "small": ParagraphStyle("small", fontSize=9, leading=11.5, spaceAfter=3, **text),
            "abstract": ParagraphStyle("abstract", fontSize=10, leading=13, leftIndent=22, rightIndent=22, spaceAfter=5, alignment=TA_JUSTIFY, **text),
            "ref": ParagraphStyle("ref", fontSize=9, leading=11.5, leftIndent=18, firstLineIndent=-18, spaceAfter=2.5, **text),
            "cell": ParagraphStyle("cell", fontSize=9, leading=11.5, **text), "head": ParagraphStyle("head", fontSize=9, leading=11.5, **bold)}


def _ruled(rows: list[list[str]], st: dict, widths: list[float]) -> Table:
    """A table with three horizontal rules and no colour, as journals ask for."""
    table = Table([[_p(c, st["head"] if i == 0 else st["cell"]) for c in row] for i, row in enumerate(rows)], colWidths=widths, repeatRows=1)
    table.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 1, colors.black), ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
                               ("LINEBELOW", (0, -1), (-1, -1), 1, colors.black), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]))
    return table


def researcher_story(facts: dict, page_w: float) -> list:
    from .pdf import trend_chart

    st, cited, numbers = paper_styles(), [], {"Table": 0, "Figure": 0}
    area, day, cur, m = escape(facts["area"]["name"]), tx.fmt_date(facts["date"], "en"), facts["current"], facts["model"]
    window = f"{tx.fmt_date(facts['window']['start'], 'en')} to {tx.fmt_date(facts['window']['end'], 'en')}"
    found, scores, cal, trend = _stations(facts), accuracy.scores(), m.get("calibration"), facts.get("trend")
    over = [s for s in found if s["over"]]
    res, ug = facts["data"]["resolution_m"], tx.UG

    def cite(*keys: str) -> str:
        cited.extend(k for k in keys if k not in cited)
        return "[" + ", ".join(str(cited.index(k) + 1) for k in keys) + "]"

    def caption(kind: str, text: str) -> Paragraph:
        numbers[kind] += 1
        return _p(f"<b>{kind} {numbers[kind]}.</b> {text}", st["small"])

    measured = (f"{len(over)} of {len(found)} CPCB stations exceeded {NAAQS_24H:.0f} {ug} that day" if over else
                f"none of the {len(found)} CPCB stations exceeded {NAAQS_24H:.0f} {ug} that day" if found else "no CPCB station reported that day")
    missed = ", ".join(f"{s['above_limit_found']} of {s['above_limit']} in {s['period']}" for s in scores)
    lines = facts.get("drone_lines")
    kind = {"case": "a neighbourhood case study", "sources": "contributors to the estimate", "drone": "where a drone survey was needed"}.get(facts.get("focus"), "a satellite-based estimate")
    story = [_p(f"Ground-level NO2 in {area} on {day}: {kind}", st["title"]),
             _p("AirQ Insight. Computer-generated report, not peer reviewed", st["subtitle"]), Spacer(1, 10), _p("Abstract", st["h3"]),
             _p(f"<b>Background.</b> Ground stations measure NO2 at few places in {area}. <b>Methods.</b> Sentinel-5P columns were gap-filled, put on a "
                f"grid of about {res} m and converted to ground-level concentrations with a model trained on CPCB stations. <b>Results.</b> The estimated "
                f"area mean on {day} was {cur['mean']:.0f} {ug} and the highest cell {cur['max']:.0f} {ug}; {measured}. <b>Limitations.</b> The map found "
                f"{missed} of the station days in Mumbai above the national limit, so it cannot show that a place was within the limit.", st["abstract"]),
             _p("<b>Keywords:</b> nitrogen dioxide; Sentinel-5P TROPOMI; downscaling; CPCB; India", st["abstract"]),
             _p("1. Introduction", st["h2"]),
             _p(f"NO2 from combustion is linked to childhood asthma in cities {cite('anenberg')}. The national 24-hour limit is {NAAQS_24H:.0f} {ug} {cite('naaqs')} and "
                f"the WHO guideline {WHO_24H:.0f} {ug} {cite('who')}. Satellite columns have long been used to infer ground-level NO2 {cite('lamsal')}, also at "
                f"neighbourhood scale {cite('lee')}. For Mumbai, emission inventories exist {cite('mangaraj', 'mpcb')}. This report applies such a method to {area} and states its error.", st["body"]),
             _p("2. Data and methods", st["h2"]), _p("2.1 Data", st["h3"]), caption("Table", "Input data."),
             _ruled([["Data", "Use", "Reference"],
                     ["Sentinel-5P TROPOMI tropospheric NO2 column, stored at 0.035° (about 3.9 km)", "Main input", cite("veefkind", "vangeffen")],
                     ["CPCB and state board stations, daily means, through OpenAQ", "Training, calibration, comparison", cite("naaqs")],
                     ["ERA5-Land weather", "Input", cite("era5")], ["NASA GEOS-CF mixing height (estimated from October 2026 on)", "Input", cite("geoscf")]],
                    st, [page_w * 0.56, page_w * 0.26, page_w * 0.18]), Spacer(1, 4),
             _p("2.2 Model", st["h3"]),
             _p(f"Cloud gaps were filled with a random forest {cite('forest')}. The column was put on a grid of about {res} m with "
                + (f"XGBoost {cite('xgboost')}, a random forest and LightGBM {cite('lightgbm')}" if m.get("ensemble") else f"XGBoost {cite('xgboost')}")
                + f", using roads, buildings, land and weather. A second model, trained on 212 CPCB stations in 115 cities, converts it to ground level. In cities left out of "
                f"training it explains {(m['unseen_city_r2'] or 0) * 100:.0f}% of the variance (RMSE {m['rmse']} {ug})."
                + (f" Values here are multiplied by {cal['factor']}, fitted on {cal['stations']} local stations; on stations and periods left out of that fit the RMSE is "
                   f"{cal['validation']['after']['rmse']} {ug} and the mean bias {cal['validation']['after']['bias']} {ug}." if cal else "")
                + f" Contributions to an estimate are SHAP values {cite('shap')}.", st["body"]),
             _p("3. Results", st["h2"])]

    for line in lines or []:
        text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escape(line))
        story.append(_p(re.sub(r"^#+ (\d+\. )?", "", text), st["h3"]) if line.startswith("#") else _p(re.sub(r"^- ", "• ", text), st["body"]))
    if not lines:
        story += [_p("3.1 Concentrations", st["h3"]), caption("Table", f"Estimated ground-level NO2 in {area}, {day}."),
                  _ruled([["Statistic", f"Value ({ug})"], ["Area mean", f"{cur['mean']:.1f}"], ["95th percentile of cells", f"{cur['p95']:.1f}"],
                          [f"Highest cell (near {escape(cur['max_near'])})", f"{cur['max']:.1f}"], [f"Mean of {window}", f"{facts['window_stats']['mean']:.1f}"],
                          [f"Area above the WHO guideline ({WHO_24H:.0f})", f"{tx.pct(cur['share_above_who'])}%"]], st, [page_w * 0.7, page_w * 0.3]), Spacer(1, 6)]
    if not lines or facts.get("picture"):
        story.append(KeepTogether([*_map(facts, page_w, 0.52), caption("Figure", f"Estimated ground-level NO2 ({ug}), {day}. " + (
            "Circles are CPCB stations." if facts.get("picture") else "Numbers mark the places listed as highest."))]))
    if found:
        story += [_p("Station measurements", st["h3"]), caption("Table", f"Daily mean NO2 at CPCB stations in or within {station_check.VERIFY_KM:.0f} km of the area, {day}."),
                  _ruled([["Station", ug, f"Above {NAAQS_24H:.0f}"], *([escape(s["station"]), f"{s['value']:.0f}", "yes" if s["over"] else "no"] for s in found)],
                         st, [page_w * 0.6, page_w * 0.2, page_w * 0.2]), Spacer(1, 4)]
    if trend and not lines:
        story += [KeepTogether([_p("3.2 Change over the period", st["h3"]), trend_chart(trend, page_w, 150),
                                caption("Figure", f"Daily area mean ({ug}): observed (blue), weather-adjusted (green), national limit (red, dashed).")]),
                  _p(" ".join(tx.trend_texts(facts, "en")), st["body"])]

    story += [_p("4. Validation", st["h2"]), caption("Table", "The map against CPCB stations in Mumbai, all stored days. Some of these stations were used for the local factor, so this is not a fully independent test."),
              _ruled([["Period", "Stations", "Station days", f"RMSE ({ug})", "RMSE of always answering the mean", "r, days", "r, places", f"Days above {NAAQS_24H:.0f} found"],
                      *([s["period"], str(s["stations"]), str(s["station_days"]), str(s["rmse"]), str(s["error_of_average"]), str(s["match_days"]), str(s["match_places"]),
                         f"{s['above_limit_found']} of {s['above_limit']}"] for s in scores)],
                     st, [page_w * w for w in (0.17, 0.1, 0.11, 0.11, 0.17, 0.1, 0.1, 0.14)]), Spacer(1, 4),
              _p("5. Discussion and limitations", st["h2"]),
              _p(f"The map follows cleaner and dirtier days better than cleaner and dirtier places, and its error is close to that of always answering the mean. Differences between neighbourhoods "
                 f"should therefore not be read from it. The satellite passes once a day, around 13:30, while many high readings occur at night, and TROPOMI columns have known errors of their own "
                 f"{cite('verhoelst')}. Tests that do not separate places can overstate the skill of such maps {cite('roberts', 'ploton')}. SHAP values explain the model, not emissions: they do not show who emitted the NO2.", st["body"]),
              _p("Data availability", st["h2"]),
              _p("Every station day with its map value (CSV), the map with its error (GeoTIFF) and the model run number can be downloaded from the running app under /api/v1/evidence; "
                 "columns and terms are in DATASET_CARD.md. The team has not yet chosen a licence for the map files.", st["body"]),
              _p("How to cite this report", st["h2"]),
              _p(f"AirQ Insight ({Date.today().year}). Ground-level NO2 in {area} on {day}. Computer-generated report. Contains modified Copernicus Sentinel data; calibrated with CPCB readings through OpenAQ.", st["body"]),
              _p("References", st["h2"])]
    return story + [_p(f"[{n}] {escape(ref.citation(k))}", st["ref"]) for n, k in enumerate(cited, start=1)]


# ── Officer ───────────────────────────────────────────────────────────────────

NOTE = {
    "en": {"title": "Note for File: Air Quality (NO2)", "draft": "Draft prepared by software. An officer must check and sign it before use.",
           "file": "File no.", "to": "To", "from": "Prepared with", "date": "Day examined", "subject": "Subject", "subject_text": "NO2 in {area} on {day}",
           "a": "A. For decision", "b": "B. Evidence", "c": "C. What the law allows", "d": "D. Proposed action", "e": "E. Limits of this evidence",
           "over": "<b>Inspection proposed.</b> {n} of {all} CPCB stations were above the 24-hour limit of 80 {ug}: {names}.",
           "over_case": "<b>Inspection proposed.</b> The CPCB station here measured more than the 24-hour limit of 80 {ug}: {names}. Part B lists the places to check.",
           "none": "<b>No inspection is proposed from this day's readings.</b> None of the {all} CPCB stations was above 80 {ug}; the highest was {names}.",
           "no_station": "<b>No decision can rest on this day.</b> No CPCB station reported here, and the map alone cannot show that the limit was met.",
           "twice": "Above the limit on the day before or after as well: {names}. The standard does not allow two days of monitoring in a row.",
           "once": "None of them was above the limit on the day before or after, as far as readings exist.",
           "cols": ["CPCB station", "NO2 ({ug})", "Above 80", "Also the day before or after"], "yes": "Yes", "no": "No",
           "spots": "Highest places on the map (estimates, to be checked on the ground)", "map": "Map of the day: model estimate, not a measurement.",
           "law": ["Provision", "What it allows", "Who can use it"], "act": ["Action", "By whom", "By when"],
           "steps": [("Confirm the readings with the station's operator", "MPCB"), ("Visit the places in Part B, at the hours when readings are high", "MPCB with the BMC ward office"),
                     ("Check consent and emission records of plants found there; sample under s. 26 if needed", "MPCB"), ("Check pollution certificates on the main roads nearby", "Traffic police, transport department")],
           "steps_none": [("Keep watching the CPCB readings", "MPCB")], "sign": ["Prepared by", "Checked by", "Approved by"]},
    "hi": {"title": "फ़ाइल नोट: वायु गुणवत्ता (NO2)", "draft": "यह मसौदा सॉफ़्टवेयर ने बनाया है। उपयोग से पहले अधिकारी इसे जाँचें और हस्ताक्षर करें।",
           "file": "फ़ाइल सं.", "to": "सेवा में", "from": "तैयार किया", "date": "जाँचा गया दिन", "subject": "विषय", "subject_text": "{day} को {area} में NO2",
           "a": "क. निर्णय के लिए", "b": "ख. सबूत", "c": "ग. कानून क्या अनुमति देता है", "d": "घ. प्रस्तावित कार्रवाई", "e": "ङ. इस सबूत की सीमाएँ",
           "over": "<b>निरीक्षण प्रस्तावित।</b> {all} में से {n} CPCB स्टेशन 24 घंटे की सीमा 80 {ug} से ऊपर थे: {names}।",
           "over_case": "<b>निरीक्षण प्रस्तावित।</b> यहाँ के CPCB स्टेशन ने 24 घंटे की सीमा 80 {ug} से ज़्यादा मापा: {names}। जाँच की जगहें भाग ख में हैं।",
           "none": "<b>इस दिन की रीडिंग से निरीक्षण प्रस्तावित नहीं है।</b> {all} CPCB स्टेशनों में से कोई 80 {ug} से ऊपर नहीं था; सबसे ज़्यादा {names} था।",
           "no_station": "<b>इस दिन के आधार पर निर्णय नहीं हो सकता।</b> यहाँ किसी CPCB स्टेशन की रीडिंग नहीं है, और केवल नक्शा यह नहीं दिखा सकता कि सीमा का पालन हुआ।",
           "twice": "एक दिन पहले या बाद में भी सीमा से ऊपर: {names}। मानक लगातार दो निगरानी दिनों की अनुमति नहीं देता।",
           "once": "उपलब्ध रीडिंग के अनुसार इनमें से कोई एक दिन पहले या बाद में सीमा से ऊपर नहीं था।",
           "cols": ["CPCB स्टेशन", "NO2 ({ug})", "80 से ऊपर", "एक दिन पहले या बाद में भी"], "yes": "हाँ", "no": "नहीं",
           "spots": "नक्शे पर सबसे ऊँची जगहें (अनुमान, ज़मीन पर जाँचें)", "map": "उस दिन का नक्शा: मॉडल का अनुमान, माप नहीं।",
           "law": ["प्रावधान", "क्या अनुमति देता है", "कौन उपयोग कर सकता है"], "act": ["कार्रवाई", "कौन", "कब तक"],
           "steps": [("स्टेशन चलाने वाले से रीडिंग की पुष्टि करें", "MPCB"), ("भाग ख की जगहों पर उन घंटों में जाएँ जब रीडिंग ऊँची रहती है", "MPCB और BMC वार्ड कार्यालय"),
                     ("वहाँ मिले संयंत्रों की सहमति और उत्सर्जन रिकॉर्ड जाँचें; ज़रूरत हो तो धारा 26 के तहत नमूना लें", "MPCB"), ("पास की मुख्य सड़कों पर प्रदूषण प्रमाणपत्र जाँचें", "यातायात पुलिस, परिवहन विभाग")],
           "steps_none": [("CPCB रीडिंग पर नज़र रखें", "MPCB")], "sign": ["तैयारकर्ता", "जाँचकर्ता", "अनुमोदनकर्ता"]},
    "mr": {"title": "फाइल टीप: हवेची गुणवत्ता (NO2)", "draft": "हा मसुदा सॉफ्टवेअरने तयार केला आहे. वापरण्यापूर्वी अधिकाऱ्याने तो तपासून सही करावी.",
           "file": "फाइल क्र.", "to": "प्रति", "from": "तयार केले", "date": "तपासलेला दिवस", "subject": "विषय", "subject_text": "{day} रोजी {area} मधील NO2",
           "a": "अ. निर्णयासाठी", "b": "ब. पुरावे", "c": "क. कायदा काय परवानगी देतो", "d": "ड. प्रस्तावित कारवाई", "e": "इ. या पुराव्याच्या मर्यादा",
           "over": "<b>तपासणी प्रस्तावित.</b> {all} पैकी {n} CPCB केंद्रे 24 तासांच्या 80 {ug} मर्यादेपेक्षा वर होती: {names}.",
           "over_case": "<b>तपासणी प्रस्तावित.</b> येथील CPCB केंद्राने 24 तासांच्या 80 {ug} मर्यादेपेक्षा जास्त मोजले: {names}. तपासायची ठिकाणे भाग ब मध्ये आहेत.",
           "none": "<b>या दिवसाच्या रीडिंगवरून तपासणी प्रस्तावित नाही.</b> {all} CPCB केंद्रांपैकी एकही 80 {ug} च्या वर नव्हते; सर्वाधिक {names} होते.",
           "no_station": "<b>या दिवसावरून निर्णय घेता येत नाही.</b> येथे CPCB केंद्राची रीडिंग नाही, आणि फक्त नकाशा मर्यादा पाळली गेली हे दाखवू शकत नाही.",
           "twice": "आदल्या किंवा पुढच्या दिवशीही मर्यादेच्या वर: {names}. मानक सलग दोन मोजणी दिवसांची परवानगी देत नाही.",
           "once": "उपलब्ध रीडिंगनुसार यापैकी एकही आदल्या किंवा पुढच्या दिवशी मर्यादेच्या वर नव्हते.",
           "cols": ["CPCB केंद्र", "NO2 ({ug})", "80 च्या वर", "आदल्या किंवा पुढच्या दिवशीही"], "yes": "होय", "no": "नाही",
           "spots": "नकाशावरील सर्वाधिक ठिकाणे (अंदाज, प्रत्यक्ष तपासा)", "map": "त्या दिवसाचा नकाशा: मॉडेलचा अंदाज, मोजमाप नाही.",
           "law": ["तरतूद", "काय परवानगी देते", "कोण वापरू शकते"], "act": ["कारवाई", "कोण", "कधीपर्यंत"],
           "steps": [("केंद्र चालवणाऱ्याकडून रीडिंगची खात्री करा", "MPCB"), ("भाग ब मधील ठिकाणी रीडिंग जास्त असते त्या वेळी भेट द्या", "MPCB आणि BMC विभाग कार्यालय"),
                     ("तिथे आढळलेल्या कारखान्यांची संमती आणि उत्सर्जन नोंदी तपासा; गरज असल्यास कलम 26 नुसार नमुना घ्या", "MPCB"), ("जवळच्या मुख्य रस्त्यांवर प्रदूषण प्रमाणपत्रे तपासा", "वाहतूक पोलीस, परिवहन विभाग")],
           "steps_none": [("CPCB रीडिंगवर लक्ष ठेवा", "MPCB")], "sign": ["तयार करणारे", "तपासणारे", "मंजूर करणारे"]},
}


def officer_story(facts: dict, lang: str, st: dict, page_w: float) -> list:
    from .pdf import _flight_plan_sections, _focus_line, _table

    n, area, day, lines = NOTE[lang], escape(facts["area"]["name"]), tx.fmt_date(facts["date"], lang), facts.get("drone_lines")
    found = _stations(facts)
    over = [s for s in found if s["over"]]
    twice = [s for s in over if s["twice"]]
    named = lambda rows: ", ".join(f"{escape(s['station'])} {s['value']:.0f}" for s in rows)  # noqa: E731
    say = lambda key, rows=(): _p(n[key].format(n=len(over), all=len(found), ug=tx.UG, names=named(rows)), st["body"])  # noqa: E731
    blank = "_" * 24
    head = Table([[_p(f"<b>{n['file']}:</b> {blank}", st["cell"]), _p(f"<b>{n['date']}:</b> {day}", st["cell"])],
                  [_p(f"<b>{n['to']}:</b> {blank}", st["cell"]), _p(f"<b>{n['from']}:</b> AirQ Insight", st["cell"])],
                  [_p(f"<b>{n['subject']}:</b> {n['subject_text'].format(area=area, day=day)}", st["cell"]), ""]], colWidths=[page_w / 2] * 2)
    head.setStyle(TableStyle([("SPAN", (0, 2), (1, 2)), ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black), ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
                              ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    story = [_p(n["title"], st["title"]), _p(n["draft"], st["small"]), Spacer(1, 6), head, _p(n["a"], st["h2"])]
    if over:
        story += [say("over_case" if facts.get("focus") == "case" else "over", over), say("twice", twice) if twice else say("once")]
    else:
        story.append(say("none", found[:1]) if found else say("no_station"))

    story.append(_p(n["b"], st["h2"]))
    if found:
        story += [_table([[c.format(ug=tx.UG) for c in n["cols"]], *([escape(s["station"]), f"{s['value']:.0f}", n["yes" if s["over"] else "no"],
                                                                      (n["yes" if s["twice"] else "no"] if s["over"] else "–")] for s in found[:max(8, len(over))])],
                         st, [page_w * w for w in (0.42, 0.16, 0.16, 0.26)]), Spacer(1, 6)]
    if lines:
        story += [_focus_line(line, st) for line in lines]
    else:
        story += [KeepTogether([_p(f"<b>{n['spots']}</b>", st["body"]),
                  _table([[tx.T[lang]["location"], tx.T[lang]["value"]], *([escape(h["near"]), f"{h['value']:.0f}"] for h in facts["hotspots"])], st, [page_w * 0.7, page_w * 0.3])]), Spacer(1, 6)]
    if not lines or facts.get("picture"):
        story.append(KeepTogether([*_map(facts, page_w, 0.5), _p(n["map"], st["small"])]))

    story += [_p(n["c"], st["h2"]),
              _table([n["law"], *([f'<link href="{escape(link)}" color="#1f4e79"><u>{law}</u></link>', *words[lang]] for law, link, words in ref.LAWS)],
                     st, [page_w * 0.24, page_w * 0.5, page_w * 0.26]), Spacer(1, 4), *(_p(f"• {note}", st["small"]) for note in ref.LAW_NOTES[lang]),
              _p(n["d"], st["h2"]), _table([n["act"], *([what, who, ""] for what, who in n["steps" if over else "steps_none"])], st, [page_w * 0.52, page_w * 0.3, page_w * 0.18]), Spacer(1, 26),
              Table([[_p(f"{'_' * 20}<br/>{who}", st["cell"]) for who in n["sign"]]], colWidths=[page_w / 3] * 3),
              _p(n["e"], st["h2"]), _p(tx.method_text(facts, lang), st["small"])]
    return story + _flight_plan_sections(facts, lang, st, page_w)
