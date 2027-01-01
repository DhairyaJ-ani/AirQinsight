"""The "Export to Excel" file of the home page's panel: one point on one day, as a formatted workbook."""

from __future__ import annotations

import io
import logging
import math
from datetime import date as Date

from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.worksheet import Worksheet

from app.services import site_evidence, station_forecast_service, upload_data

log = logging.getLogger(__name__)

NAMES = {"no2": "NO₂", "pm25": "PM2.5", "pm10": "PM10", "so2": "SO₂", "o3": "O₃", "co": "CO"}
RESULT_FILL = {"supports": "FCE4D6", "possible": "FFF2CC", "against": "E2EFDA"}
HEAD = PatternFill("solid", fgColor="1F4E78")
LINE = Border(bottom=Side(style="thin", color="D9D9D9"))
WRAP = Alignment(wrap_text=True, vertical="top")


def _whole(v: float) -> int:
    """Halves round up, as on the page."""
    return math.floor(v + 0.5)


def _put(ws: Worksheet, row: int, col: int, value, **style):
    cell = ws.cell(row, col)
    cell.value = ILLEGAL_CHARACTERS_RE.sub("", value) if isinstance(value, str) else value
    if isinstance(value, str):
        cell.data_type = "s"  # a name that starts with "=" stays text
    cell.alignment = WRAP
    for key, val in style.items():
        setattr(cell, key, val)
    return cell


def _title(ws: Worksheet, row: int, text: str) -> int:
    _put(ws, row, 1, text, font=Font(bold=True, size=13, color="1F4E78"), alignment=Alignment(vertical="center"))
    return row + 1


def _table(ws: Worksheet, row: int, head: list[str], rows: list[list]) -> int:
    """Writes a table and returns the row after the blank line below it."""
    for c, text in enumerate(head, 1):
        _put(ws, row, c, text, font=Font(bold=True, color="FFFFFF"), fill=HEAD)
    for r, values in enumerate(rows, row + 1):
        for c, value in enumerate(values, 1):
            _put(ws, r, c, value, border=LINE)
    return row + len(rows) + 2


def _note(ws: Worksheet, row: int, text: str, columns: int, height: int = 30) -> int:
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=columns)
    _put(ws, row, 1, text, font=Font(italic=True, color="595959"))
    ws.row_dimensions[row].height = height
    return row + 1


def _sheet(wb: Workbook, name: str, widths: list[int]) -> Worksheet:
    ws = wb.create_sheet(name)
    for letter, width in zip("ABCDE", widths):
        ws.column_dimensions[letter].width = width
    ws.sheet_view.showGridLines = False
    ws.page_setup.orientation, ws.page_setup.fitToHeight = "landscape", 0
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    return ws


def workbook(lat: float, lon: float, date: str, pollutant: str, name: str, sites: list[dict]) -> bytes:
    """Raises LookupError when there is no value for the place and day. ``sites``: {id, name, category, lat, lon}."""
    point = upload_data.point_forecast(lat, lon, date, pollutant=pollutant)
    if point.get("no_data") or not point["inside"]:
        raise LookupError("No data for this place and date")
    gas, units, column = NAMES[pollutant], point["units"], pollutant == "no2"
    wind = point["wind"]
    try:
        station = station_forecast_service.nearest_station_forecast(lat, lon, pollutant)
    except Exception:  # outside the covered cities, or the CPCB feed is down: the file goes without it
        log.info("No station reading for the export", exc_info=True)
        station = None
    evidence = None
    if column:
        try:
            evidence = site_evidence.contributions(lat, lon, point["date"], sites)
        except LookupError:
            pass

    wb = Workbook()
    wb.remove(wb.active)
    ws = _sheet(wb, "Summary", [34, 22, 16, 44])
    _put(ws, 1, 1, f"AirQ Insight: {gas} at {name}", font=Font(bold=True, size=16, color="1F4E78"), alignment=Alignment(vertical="center"))
    ws.row_dimensions[1].height = 26
    day = Date.fromisoformat(point["date"])
    rows = [
        ["Place", name, "", f"{lat:.4f}° N, {lon:.4f}° E"],
        ["Date of the map", f"{day.day} {day:%b %Y}", "", "Preliminary: made from fast data, replaced when the final data is out." if point["preliminary"] else ""],
        [f"{gas} that day", _whole(point["value"]), units,
         ("Model estimate: this cell was cloudy. " if point["estimated"] else "")
         + ("Amount in the whole air column. Not comparable with the 80 µg/m³ ground-level limit." if column else "Ground level, from the CAMS model.")],
        ["Wind", wind["speed"], "m/s", f"From {wind['direction']} ({wind['deg']}°)" + (". Typical wind: none stored for this day." if wind["assumed"] else "")],
    ]
    if station:
        rows.append([f"Latest CPCB {gas} reading", _whole(station["station"]["value"]), station["units"],
                     f"Measured at ground level: {station['station']['name'].split(',')[0]}, {station['station']['distance_km']} km away, "
                     f"{str(station['latest_reading'])[:16].replace('T', ' ')}"])
    at = _table(ws, 3, ["What", "Value", "Unit", "Notes"], rows)

    at = _title(ws, at, "Forecast after the map's time")
    now = point["value"]
    at = _table(ws, at, ["Hours ahead", f"{gas} ({units})", "Change", "Meaning"], [
        [f"+{h} h" if h else "Now", _whole(v), v / now - 1 if now else None,
         "Starting value" if not h else "About the same" if not now or abs(v / now - 1) < 0.05 else "Lower" if v < now else "Higher"]
        for h, v in [(0, now), *((h["hours"], h["value"]) for h in point["horizons"])]])
    for r in range(at - 2 - len(point["horizons"]), at - 1):
        ws.cell(r, 3).number_format = "+0%;-0%;0%"
    _note(ws, at, "A model estimate of how wind spreads the pollution, not a measurement.", 4, 18)

    cell = evidence and evidence["cell"]
    if cell:
        ws = _sheet(wb, "What adds NO2", [46, 22, 40])
        at = _title(ws, 1, f"This 250 m cell: {_whole(cell['value'])} µg/m³ NO₂ at ground level (model average {_whole(cell['average'])})")
        at = _table(ws, at, ["Cause", "Effect (µg/m³)", "Meaning"], [
            [d["label"], d["ugm3"], "Raises NO₂ here" if d["ugm3"] > 0 else "Lowers NO₂ here" if d["ugm3"] < 0 else "No effect"] for d in cell["drivers"]])
        for r in range(3, at - 1):
            ws.cell(r, 2).number_format = "+0.0;-0.0;0.0"
        _note(ws, at, "The AI model's own explanation of its estimate, not a measurement.", 3, 18)

    if sites:
        ws = _sheet(wb, "Nearby sites", [44, 20, 15, 30, 80])
        found = {s["id"]: s for s in evidence["sites"]} if evidence else {}
        ordered = sorted(sites, key=lambda s: site_evidence._apart(lat, lon, s["lat"], s["lon"])[0])
        _table(ws, 1, ["Site", "Type", "Distance (km)", "Result", "Why"], [
            [s["name"], s["category"].replace("_", " ").capitalize(), round(site_evidence._apart(lat, lon, s["lat"], s["lon"])[0], 1),
             _result(found.get(s["id"])), found[s["id"]]["text"] if s["id"] in found else ""] for s in ordered])
        for r, s in enumerate(ordered, 2):
            check = found.get(s["id"])
            if check and check["result"] in RESULT_FILL:
                ws.cell(r, 4).fill = PatternFill("solid", fgColor=RESULT_FILL[check["result"]])
            ws.row_dimensions[r].height = 15 * max(1, -(-len(ws.cell(r, 5).value or "") // 78))
        ws.freeze_panes = "A2"
        if evidence:
            _note(ws, len(ordered) + 3, evidence["limits"], 5)

    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()


def _result(check: dict | None) -> str:
    if not check:
        return "Not checked"
    return f"+{check['percent']}% NO₂ with wind from here" if check["result"] in ("supports", "possible") else check["label"]
