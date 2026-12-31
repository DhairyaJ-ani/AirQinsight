"""DOCX form ingestion — parse structured NO2 analysis request forms into agent state fields."""

from __future__ import annotations

import io
import logging
import re
import zipfile
from itertools import islice
from typing import Any

from app.agent.parser import CITY_BBOXES

log = logging.getLogger("agent.docx_parser")

MAX_PARTS, MAX_UNPACKED = 200, 5 * 1024 * 1024  # a filled form has about 15 parts and well under 1 MB
MAX_ROWS, MAX_CELLS, MAX_TEXT, MAX_ALL = 500, 10, 1000, 20_000  # read from a form; characters per cell and in all

# Field label → state key mapping
FIELD_MAP: dict[str, str] = {
    "organization": "organization",
    "organisation": "organization",
    "department": "organization",
    "department/division": "organization",
    "contact person": "contact_person",
    "role": "role",
    "designation": "role",
    "position": "role",
    "city/region": "location",
    "city": "location",
    "region": "location",
    "area": "location",
    "country": "country",
    "state/province": "state",
    "bounding box": "bbox",
    "bbox": "bbox",
    "coordinates": "bbox",
    "observation date": "observation_date",
    "date": "observation_date",
    "analysis date": "observation_date",
    "forecast duration": "forecast_duration",
    "duration": "forecast_duration",
    "priority": "priority",
    "special areas of interest": "additional_notes",
    "additional instructions": "additional_notes",
    "notes": "additional_notes",
    "language": "language",
}

# Task checkboxes recognition
CHECKED_CHARS = r"[☑✔✓🗹xX]|\[[xX]\]"
TASK_PATTERNS = [
    (re.compile(rf"(?:{CHECKED_CHARS})\s*Build\s+a\s+Case\s+File", re.IGNORECASE), "case"),
    (re.compile(rf"(?:{CHECKED_CHARS})\s*Generate\s+Fine-Resolution\s+NO₂?\s+Map", re.IGNORECASE), "downscale"),
    (re.compile(rf"(?:{CHECKED_CHARS})\s*Forecast\s+NO₂?\s+Plume", re.IGNORECASE), "forecast"),
    (re.compile(rf"(?:{CHECKED_CHARS})\s*Identify\s+Hotspots", re.IGNORECASE), "hotspot"),
    (re.compile(rf"(?:{CHECKED_CHARS})\s*Compare\s+with\s+Previous", re.IGNORECASE), "analysis"),
    (re.compile(rf"(?:{CHECKED_CHARS})\s*Generate\s+PDF\s+Report", re.IGNORECASE), "report"),
]

# Forecast duration checkboxes
DURATION_PATTERNS = [
    (re.compile(rf"(?:{CHECKED_CHARS})\s*30\s*min", re.IGNORECASE), 30),
    (re.compile(rf"(?:{CHECKED_CHARS})\s*60\s*min", re.IGNORECASE), 60),
    (re.compile(rf"(?:{CHECKED_CHARS})\s*90\s*min", re.IGNORECASE), 90),
    (re.compile(rf"(?:{CHECKED_CHARS})\s*120\s*min", re.IGNORECASE), 120),
]


def _clean_value(raw: str) -> str:
    """Strip underline placeholders, slashes, and template boilerplate."""
    val = raw.strip()
    if re.fullmatch(r"[_/\s-]+", val) or "____" in val:  # a blank line of the template
        return ""
    # Reject unselected multiple-choice prompts
    lower = val.lower()
    if "researcher" in lower and "government officer" in lower:
        return ""
    if "☐" in val or "yes / no" in lower:
        return ""
    val = re.sub(r"^[_\s]+|[_\s]+$", "", val)
    return val.strip()


def _check_archive(file_bytes: bytes) -> None:
    """ValueError for a file that is no plain Word form: macros, embedded objects, or an archive that unpacks to far more than a form."""
    with zipfile.ZipFile(io.BytesIO(file_bytes)) as archive:
        files = archive.infolist()
        if len(files) > MAX_PARTS or sum(f.file_size for f in files) > MAX_UNPACKED:
            raise ValueError("the document unpacks to too much data")
        if any(re.search(r"vbaProject|activeX|embeddings/|oleObject", f.filename, re.IGNORECASE) for f in files):
            raise ValueError("documents with macros or embedded objects are not accepted")
        for f in files:
            if f.filename.lower().endswith((".xml", ".rels")) and b"<!DOCTYPE" in archive.read(f).upper():
                raise ValueError("documents with a DOCTYPE are not accepted")


def parse_docx(file_bytes: bytes) -> dict[str, Any]:
    """Extract key→value pairs from a .docx form.

    Supports:
    - Key-value lines: 'Organization: CPCB', 'City/Region: Mumbai'
    - Placeholder stripping ('____', '____/____/________')
    - Min Lon / Min Lat / Max Lon / Max Lat bounding box formats
    - Checkbox extraction (☑ / [x] / ✓) for analysis tasks and durations
    - Table-based and paragraph-based layouts
    """
    from docx import Document
    from docx.table import _Cell

    _check_archive(file_bytes)
    doc = Document(io.BytesIO(file_bytes))
    extracted: dict[str, Any] = {}
    all_text_lines: list[str] = []

    # 1. Process tables
    for table in islice(doc.tables, 50):
        for row in islice(table._tbl.tr_lst, MAX_ROWS):
            # the cells as written: ``row.cells`` repeats one as often as the file asks for
            cells = [_Cell(tc, table).text[:MAX_TEXT].strip() for tc in row.tc_lst[:MAX_CELLS]]
            all_text_lines.append(" | ".join(cells))
            if len(cells) >= 2 and cells[0]:
                label = cells[0].rstrip(":").strip().lower()
                clean = _clean_value(cells[1])
                if not clean:
                    continue
                for pattern, key in FIELD_MAP.items():
                    if pattern in label:
                        extracted[key] = clean
                        break

    # 2. Process paragraphs
    for para in islice(doc.paragraphs, MAX_ROWS):
        text = para.text[:MAX_TEXT].strip()
        if not text:
            continue
        all_text_lines.append(text)

        # Match "Label: Value"
        m = re.match(r"^([^:–—]+)[:\-–—]\s*(.*)$", text)
        if m:
            label = m.group(1).strip().lower()
            val_raw = m.group(2).strip()
            clean = _clean_value(val_raw)
            if clean:
                for pattern, key in FIELD_MAP.items():
                    if pattern in label and key not in extracted:
                        extracted[key] = clean
                        break

    full_document_text = "\n".join(all_text_lines)[:MAX_ALL]

    # 3. Bounding box coordinates pattern: Min Lon <num> Min Lat <num>
    bbox_match = re.search(
        r"min\s*lon[:\s]*([-+]?\d+(?:\.\d+)?).{0,40}?min\s*lat[:\s]*([-+]?\d+(?:\.\d+)?).{0,40}?max\s*lon[:\s]*([-+]?\d+(?:\.\d+)?).{0,40}?max\s*lat[:\s]*([-+]?\d+(?:\.\d+)?)",
        full_document_text,
        re.IGNORECASE,
    )
    if bbox_match:
        extracted["bbox"] = f"{bbox_match.group(1)},{bbox_match.group(2)},{bbox_match.group(3)},{bbox_match.group(4)}"

    # 4. Extract checked analysis tasks
    checked_tasks: list[str] = []
    for pat, task_name in TASK_PATTERNS:
        if pat.search(full_document_text) and task_name not in checked_tasks:
            checked_tasks.append(task_name)
    if checked_tasks:
        extracted["requested_tasks"] = checked_tasks

    # 5. Extract checked forecast duration
    for pat, dur in DURATION_PATTERNS:
        if pat.search(full_document_text):
            extracted["forecast_duration"] = dur
            break

    # 6. Normalize date
    if "observation_date" in extracted:
        date_str = extracted["observation_date"]
        # Match YYYY-MM-DD or DD/MM/YYYY
        iso_m = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", date_str)
        if iso_m:
            extracted["observation_date"] = iso_m.group(1)
        else:
            slash_m = re.search(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", date_str)
            if slash_m:
                day, month = int(slash_m.group(1)), int(slash_m.group(2))  # Indian order; the other one only when it must be
                day, month = (month, day) if month > 12 else (day, month)
                extracted["observation_date"] = f"{slash_m.group(3)}-{month:02d}-{day:02d}"

    # 7. Auto-fill bbox from city if bbox was not specified
    if "location" in extracted and "bbox" not in extracted:
        loc_lower = extracted["location"].lower()
        for city, meta in CITY_BBOXES.items():
            if city in loc_lower:
                extracted["bbox"] = meta["bbox"]
                break

    # 8. Forecast duration numeric parse if string
    if "forecast_duration" in extracted and isinstance(extracted["forecast_duration"], str):
        try:
            extracted["forecast_duration"] = int(re.sub(r"[^\d]", "", extracted["forecast_duration"]))
        except ValueError:
            del extracted["forecast_duration"]

    log.info("DOCX parsed fields: %s", list(extracted.keys()))
    return extracted
