"""Up to three next questions as buttons under an answer."""

from __future__ import annotations

from typing import Any

from app.agent import emergency, places

CASE, MAP, CUT, WHY, INSPECT, LAWS, HEALTH, PAPERS, NEXT, ACCURACY = range(10)
LABELS = {
    "en": ("Case file: {p}", "NO₂ map that day", "Traffic −30%", "Why high: {p}?", "Where to inspect?", "Which laws apply?", "Is it safe outside?", "Find papers", "Next steps: {p}", "How accurate?"),
    "hi": ("केस फ़ाइल: {p}", "उस दिन का नक्शा", "ट्रैफ़िक −30%", "ज़्यादा क्यों: {p}?", "जाँच कहाँ करें?", "कौन से कानून?", "बाहर सुरक्षित है?", "शोध पत्र", "आगे क्या: {p}", "कितना सटीक?"),
    "mr": ("केस फाइल: {p}", "त्या दिवसाचा नकाशा", "वाहतूक −30%", "जास्त का: {p}?", "तपासणी कुठे?", "कोणते कायदे?", "बाहेर सुरक्षित आहे?", "शोधनिबंध", "पुढे काय: {p}", "किती अचूक?"),
}


def after(result: dict[str, Any]) -> list[dict[str, str]]:
    """[{"label", "query"}] for the reader of the answer, about the same place and day."""
    from app.services import upload_data

    if result.get("response") in emergency.ANSWER.values():
        return []  # nothing may distract from calling 108
    language = result.get("language") or "en"
    day = (result.get("observation_date") or "")[:10]
    day = day if day in upload_data.available_dates() else upload_data.default_date()
    place = result.get("location") if result.get("location") in places.PLACES else None
    asked = str(result.get("last_query") or "").lower()
    who = result.get("audience") or "general"
    query = {
        CASE: f"Build a case for {place or 'Andheri'} on {day}", MAP: f"Show me the NO₂ map of Mumbai on {day}",
        CUT: f"What if we cut traffic by 30% in Mumbai on {day}?", WHY: f"Why is NO₂ high in {place or 'Andheri'} on {day}?",
        INSPECT: "Where should we inspect first?", LAWS: "Which laws apply?", HEALTH: "Can children play outside?",
        PAPERS: f"Find papers about NO₂ in {place or 'Mumbai'}", NEXT: f"What should I do next for {place or 'Andheri'} on {day}?", ACCURACY: "How accurate is the map?",
    }
    order = {"researcher": (WHY, NEXT, PAPERS, MAP), "officer": (CASE, INSPECT, LAWS, CUT)}.get(who, (MAP, CASE, CUT, HEALTH))
    if result.get("intent") in ("off_topic", "general_question", "help", "greeting"):
        order = {"researcher": (MAP, PAPERS, ACCURACY), "officer": (INSPECT, CASE, LAWS)}.get(who, (MAP, CASE, HEALTH))
    words = {CASE: "case", MAP: "map", CUT: "cut", INSPECT: "inspect", LAWS: "law", HEALTH: "safe", PAPERS: "paper", NEXT: "next", ACCURACY: "accura", WHY: "why"}
    return [{"label": LABELS.get(language, LABELS["en"])[k].format(p=place or "Andheri"), "query": query[k]} for k in order if words[k] not in asked][:3]
