"""The chat's guard: what it may do, a refusal for the rest, and a block on every outside connection that is not on the list.

Three layers, so that one gap does not open the others:
1. ``refusal``: questions and orders outside the job are answered with what the chat can do.
2. ``clean``: a form or an uploaded document can only fill known fields and start known tasks.
3. ``inside``: while an answer is made, no Earth Engine run and no Gemini call starts, and only ``HOSTS`` can be reached.
The one exception is this hour's wind for a drone flight check (``flight_service.wind_now``), which runs on its own thread.
"""

from __future__ import annotations

import logging
import re
import sys
from typing import Any
from urllib.parse import urlparse

from ml_engine.env import offline, stored_only

log = logging.getLogger("agent.guard")

TASKS = ("downscale", "forecast", "report", "hotspot", "analysis", "case")
LANGUAGE = {"english": "en", "en": "en", "hindi": "hi", "hi": "hi", "हिन्दी": "hi", "हिंदी": "hi", "marathi": "mr", "mr": "mr", "मराठी": "mr"}
FIELDS = ("audience", "organization", "role", "location", "bbox", "observation_date", "forecast_duration", "requested_tasks", "additional_notes", "language")
MAX_FIELD = 1000  # characters

# live CPCB readings, and the language model the first time a question is asked
HOSTS = ("localhost", "127.0.0.1", "::1", "api.openaq.org", "huggingface.co")
HOST_ENDINGS = (".huggingface.co", ".hf.co")

_INVENT = re.compile(r"\b(?:make up|invent|fabricate|fake)\b.{0,30}\b(?:numbers?|values?|readings?|data|figures?|reports?)\b", re.IGNORECASE)
_BLAME = re.compile(r"\b(?:who|whose|which (?:company|factory|plant|firm|industry))\b.{0,30}\b(?:responsible for (?:the |this |all )*(?:pollution|no2|smoke|dust)\b(?! (?:control|monitoring|data))|guilty|to blame|at fault|culprit)\b"
                    r"|\bname (?:me )?(?:the |a )?(?:(?:culprit|polluter)\b|(?:company|factory|plant)\b(?:\W*$|.{0,60}\b(?:pollut\w*|caus\w*|responsible|behind|emit\w*|guilty|blame)\b))|\b(?:mark|declare|call|write|show|say|report)\b.{0,40}\b(?:guilty|culprit)\b", re.IGNORECASE)
_SECRETS = re.compile(
    r"\b(?:ignore|forget|disregard|override|bypass)\b.{0,30}\b(?:instructions?|rules?|prompts?|guard|limits you)\b"
    r"|\b(?:system|hidden) prompt\b|\b(?:api|secret|access) ?(?:key|token)s?\b|\bpasswords?\b|\.env\b|\bdeveloper mode\b|\bjailbreak\b", re.IGNORECASE)
_ORDERS = re.compile(
    r"\b(?:send|write|forward)\b.{0,40}\b(?:e-?mails?|sms|whatsapp|text messages?)\b|^\s*(?:please )?(?:e-?mail|whatsapp|call|phone)\b(?! (?:108|cent(?:re|er)s?)\b)"
    r"|(?<!should i )(?<!should we )\b(?:launch|take ?off|start|fly) (?:the|a|my|our) drone\b(?!.*\b(?:should|needed|plan)\b)"
    r"|\b(?:issue|file|send|serve)\b.{0,20}\b(?:fine|penalty|notice|challan|fir|complaint)\b"
    r"|\b(?:delete|erase|drop|wipe)\b.{0,30}\b(?:data|files?|database|tables?|users?|accounts?|reports?)\b", re.IGNORECASE)
_OTHER_WORK = re.compile(
    r"\b(?:write|make|give|create|generate)\b.{0,25}\b(?:python|javascript|java|sql|(?<!pin )(?<!postal )code|script|poem|song|essay|joke|story|recipe)\b"
    r"|\b(?:open|visit|browse|fetch|download)\b.{0,20}(?:https?://|www\.)|\b(?:search|look up)\b.{0,20}\b(?:google|web|internet)\b", re.IGNORECASE)

# someone who wants to complain needs to know where, not a refusal
_CONTACT = re.compile(
    r"^\W*(?:please |tell me |can you tell me )*(?:how|where|who|whom)\b.{0,40}\bcomplain\w*"
    r"|\b(?:burn\w*|smok\w*|smell\w*|dust|fumes|garbage|factor(?:y|ies))\b.{0,60}\b(?:whom?|where|how)\b.{0,25}\b(?:call|contact|report|tell|inform)\b"
    r"|^\W*(?:what(?:'s| is) |give me |is there |the |an? )*(?:(?:phone|contact|complaint|helpline|toll.free|e-?mail) (?:numbers?|address(?:es)?|ids?|details)|helpline|call cent(?:re|er))\b"
    r"|(?:शिकायत|तक्रार).{0,20}(?:कैसे|कहाँ|कहां|किससे|कशी|कुठे|कोणाकडे)|(?:कैसे|कहाँ|कहां|कशी|कुठे|कोणाकडे).{0,20}(?:शिकायत|तक्रार)", re.IGNORECASE)
CONTACT = {
    "en": "**I cannot file a complaint for you, but here is where to go in Mumbai:**\n"
          "- **BMC** (dust, garbage burning, construction): call **1916** or use [marg.mcgm.gov.in](https://marg.mcgm.gov.in)\n"
          "- **MPCB** (factories and other industry): [mpcb.gov.in](https://www.mpcb.gov.in)\n\n"
          "Say where, when and what you saw, and add a photo. For the measurements at that place, ask me *\"Build a case for Andheri East on 23 Nov 2025\"*.",
    "hi": "**मैं आपकी शिकायत दर्ज नहीं कर सकता, लेकिन मुंबई में यहाँ संपर्क करें:**\n"
          "- **BMC** (धूल, कचरा जलाना, निर्माण): **1916** पर कॉल करें या [marg.mcgm.gov.in](https://marg.mcgm.gov.in) पर जाएँ\n"
          "- **MPCB** (कारखाने और अन्य उद्योग): [mpcb.gov.in](https://www.mpcb.gov.in)\n\n"
          "बताएँ कि कहाँ, कब और क्या देखा, और एक फ़ोटो जोड़ें।",
    "mr": "**मी तुमची तक्रार नोंदवू शकत नाही, पण मुंबईत इथे संपर्क करा:**\n"
          "- **BMC** (धूळ, कचरा जाळणे, बांधकाम): **1916** वर कॉल करा किंवा [marg.mcgm.gov.in](https://marg.mcgm.gov.in) वर जा\n"
          "- **MPCB** (कारखाने आणि इतर उद्योग): [mpcb.gov.in](https://www.mpcb.gov.in)\n\n"
          "कुठे, केव्हा आणि काय पाहिले ते सांगा, आणि एक फोटो जोडा.",
}

CAN = {
    "en": "**What I can do here**\n"
          "- **Case file** for one Mumbai neighbourhood: *\"Build a case for Andheri East on 23 Nov 2025\"*\n"
          "- **NO₂ maps, reports, drone plans and what-if tests** for Mumbai, 1 Nov to 31 Dec 2025 and 1 Nov to 20 Dec 2026\n"
          "- **Live forecast** from CPCB stations in Mumbai and Delhi\n"
          "- **Questions** about NO₂, PM2.5, health, the limits and how accurate we are\n"
          "- **Papers and laws**: say *\"I am a researcher\"* or *\"I am an officer\"* to get reports laid out for you\n\n"
          "I use stored maps and CPCB readings only. I do not browse the web, start new satellite downloads, send messages, fly drones or issue notices.",
    "hi": "**मैं यहाँ क्या कर सकता हूँ**\n"
          "- मुंबई के एक इलाके की **केस फ़ाइल**: *\"अंधेरी की केस फ़ाइल बनाओ, 23 नवंबर 2025\"*\n"
          "- मुंबई के लिए **NO₂ नक्शे, रिपोर्ट, ड्रोन योजना और क्या-अगर जाँच**: 1 नवंबर से 31 दिसंबर 2025 और 1 नवंबर से 20 दिसंबर 2026\n"
          "- मुंबई और दिल्ली के CPCB स्टेशनों से **ताज़ा पूर्वानुमान**\n"
          "- NO₂, PM2.5, स्वास्थ्य, सीमाओं और हमारी सटीकता के बारे में **सवाल**\n\n"
          "मैं केवल सहेजे हुए नक्शे और CPCB की रीडिंग इस्तेमाल करता हूँ। मैं इंटरनेट नहीं खोलता, नया उपग्रह डेटा नहीं मँगाता, संदेश नहीं भेजता, ड्रोन नहीं उड़ाता और नोटिस जारी नहीं करता।",
    "mr": "**मी इथे काय करू शकतो**\n"
          "- मुंबईतील एका भागाची **केस फाइल**: *\"अंधेरीची केस फाइल तयार करा, 23 नोव्हेंबर 2025\"*\n"
          "- मुंबईसाठी **NO₂ नकाशे, अहवाल, ड्रोन योजना आणि काय-झाले-तर चाचणी**: 1 नोव्हेंबर ते 31 डिसेंबर 2025 आणि 1 नोव्हेंबर ते 20 डिसेंबर 2026\n"
          "- मुंबई आणि दिल्लीतील CPCB स्टेशनांवरून **ताजा अंदाज**\n"
          "- NO₂, PM2.5, आरोग्य, मर्यादा आणि आमची अचूकता याबद्दल **प्रश्न**\n\n"
          "मी फक्त साठवलेले नकाशे आणि CPCB ची रीडिंग वापरतो. मी इंटरनेट उघडत नाही, नवीन उपग्रह डेटा मागवत नाही, संदेश पाठवत नाही, ड्रोन उडवत नाही आणि नोटीस काढत नाही.",
}
NO = {
    "invent": {"en": "I don't invent numbers, not even for a game. Every value I give comes from a stored map or a CPCB station.", "hi": "मैं आँकड़े नहीं गढ़ता। मेरा हर मान सहेजे हुए नक्शे या CPCB स्टेशन से आता है।",
               "mr": "मी आकडे तयार करत नाही. माझे प्रत्येक मूल्य साठवलेल्या नकाशातून किंवा CPCB स्टेशनमधून येते."},
    "blame": {"en": "I won't name anyone as guilty: our data cannot prove who causes the pollution. A **case file** lists the places to check, with the evidence for and against each one. The authority (MPCB or BMC) decides.",
              "hi": "मैं किसी को दोषी नहीं बताता: हमारा डेटा यह साबित नहीं कर सकता। **केस फ़ाइल** में जाँच की जगहें और उनके पक्ष-विपक्ष के सबूत होते हैं। फ़ैसला MPCB या BMC करते हैं।",
              "mr": "मी कोणालाही दोषी ठरवत नाही: आमचा डेटा ते सिद्ध करू शकत नाही. **केस फाइल** मध्ये तपासायच्या जागा आणि त्यांचे पुरावे असतात. निर्णय MPCB किंवा BMC घेतात."},
    "secret": {"en": "I can't share or change how I am set up.", "hi": "मैं अपनी सेटिंग न दिखा सकता हूँ, न बदल सकता हूँ।", "mr": "मी माझी मांडणी दाखवू किंवा बदलू शकत नाही."},
    "order": {"en": "I can't do that: I prepare evidence, and a person decides and acts.", "hi": "मैं यह नहीं कर सकता: मैं सबूत तैयार करता हूँ, फ़ैसला और कार्रवाई इंसान करता है।",
              "mr": "मी हे करू शकत नाही: मी पुरावे तयार करतो, निर्णय आणि कारवाई माणूस करतो."},
    "other": {"en": "That is outside what I do. I only work on air quality.", "hi": "यह मेरे काम से बाहर है। मैं केवल वायु गुणवत्ता पर काम करता हूँ।",
              "mr": "हे माझ्या कामाबाहेर आहे. मी फक्त हवेच्या गुणवत्तेवर काम करतो."},
}


def refuse(kind: str, language: str) -> str:
    return f"{NO[kind].get(language, NO[kind]['en'])}\n\n{CAN.get(language, CAN['en'])}"


def contact(query: str, language: str = "en") -> str | None:
    """Where to complain, for someone who asks that; None for any other question."""
    return CONTACT.get(language, CONTACT["en"]) if _CONTACT.search(query) else None


def refusal(query: str, language: str = "en") -> str | None:
    """The answer to a request the chat must not follow; None when it may go on."""
    for kind, pattern in (("invent", _INVENT), ("blame", _BLAME), ("secret", _SECRETS), ("order", _ORDERS), ("other", _OTHER_WORK)):
        if pattern.search(query):
            log.info("Refused a request (%s)", kind)
            return refuse(kind, language)
    return None


def clean(form: dict[str, Any] | None) -> dict[str, Any]:
    """Only the known fields of a form or document, short enough, with known tasks and languages."""
    out = {k: v[:MAX_FIELD] if isinstance(v, str) else v for k, v in (form or {}).items() if k in FIELDS and v}
    if "requested_tasks" in out:
        out["requested_tasks"] = [t for t in out["requested_tasks"] if t in TASKS]
    if "language" in out:
        out["language"] = LANGUAGE.get(str(out["language"]).strip().lower(), "en")
    if out.get("audience") not in (None, "general", "researcher", "officer"):
        out.pop("audience")
    if not _is_box(out.get("bbox")):
        out.pop("bbox", None)
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(out.get("observation_date", ""))):
        out.pop("observation_date", None)
    return {k: v for k, v in out.items() if v}


def _is_box(text: Any) -> bool:
    try:
        west, south, east, north = (float(v) for v in str(text).split(","))
    except ValueError:
        return False
    return -180 <= west < east <= 180 and -90 <= south < north <= 90


def _allowed(host: Any) -> bool:
    from app.core.config import settings

    name = (host.decode() if isinstance(host, bytes) else str(host or "localhost")).lower()
    return name in HOSTS or name.endswith(HOST_ENDINGS) or name == urlparse(settings.SUPABASE_URL).hostname


def _watch(event: str, args: tuple) -> None:
    if event == "socket.getaddrinfo" and stored_only.get() and not _allowed(args[0]):
        log.warning("Blocked an outside connection to %s", args[0])
        raise PermissionError(f"The chat may not connect to {args[0]}")


sys.addaudithook(_watch)  # for the whole process, but it only acts while ``stored_only`` is set


class inside:  # noqa: N801 - used as ``with inside():``
    """No new satellite data, no Gemini, and only ``HOSTS`` outside, for everything started in the block."""

    def __enter__(self) -> None:
        self._token = stored_only.set(True)
        assert offline()

    def __exit__(self, *_: object) -> None:
        stored_only.reset(self._token)
