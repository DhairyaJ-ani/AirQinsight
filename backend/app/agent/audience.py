"""Who is asking, a researcher or an officer, and the papers and laws the chat points them to."""

from __future__ import annotations

import re

from app.agent import places
from ml_engine.report import accuracy, references as ref

_RESEARCHER = r"(?:research(?:er)?s?(?: scholar| student)?|scientist|ph\.?d|professor|academic|postdoc\w*|शोधकर्ता|वैज्ञानिक|संशोधक|शास्त्रज्ञ)"
_OFFICER = (r"(?:(?:government|govt\.?|municipal|ward|mpcb|cpcb|bmc|mcgm|pollution control(?: board)?|civic|environment(?:al)?|regional|field|sub.?regional)\s+(?:\w+\s+)?"
            r"(?:officers?|officials?|inspectors?|engineers?|commissioners?)|officers?|officials?|commissioner|सरकारी अधिकारी|अधिकारी)")
_NOT = re.compile(rf"\b(?:not|no longer)\s+(?:an?\s+|the\s+)?(?:\w+\s+)?(?:{_RESEARCHER}|{_OFFICER})|\bgeneral (?:user|public|report)\b", re.IGNORECASE)
_SAYS = {"researcher": re.compile(rf"\b(?:i am|i'm|im|as|we are|we're)\s+(?:an?\s+|the\s+)?(?:\w+\s+){{0,2}}?{_RESEARCHER}\b|\bmy (?:thesis|dissertation|research|(?:research |journal )?paper)\b"
                                 rf"|\b(?:research|journal|scientific) paper\b|(?:मैं|मी|हम|आम्ही).{{0,15}}(?:शोधकर्ता|वैज्ञानिक|संशोधक|शास्त्रज्ञ)", re.IGNORECASE),
         "officer": re.compile(rf"\b(?:i am|i'm|im|as|we are|we're)\s+(?:an?\s+|the\s+)?(?:\w+\s+){{0,2}}?{_OFFICER}(?!\w)|\b(?:note for (?:the )?file|file note)\b"
                               rf"|(?:मैं|मी|हम|आम्ही).{{0,20}}अधिकारी", re.IGNORECASE)}
_ROLE = {"researcher": re.compile(_RESEARCHER, re.IGNORECASE), "officer": re.compile(_OFFICER, re.IGNORECASE)}
_MAKE_PAPER = re.compile(r"\b(?:make|write|create|generate|prepare|give me|build)\b.{0,30}\b(?:research|journal|scientific) paper\b(?!s)|\b(?:note for (?:the )?file|file note)\b", re.IGNORECASE)
_PAPERS = re.compile(
    r"\b(?:find|show|give|get|list|recommend|suggest|pull|need|relevant|related|similar|any|other|which|what|where)\b.{0,40}\b(?:papers|literature|publications|(?:published|scientific|research|peer.reviewed) (?:studies|articles|work))\b(?!.{0,30}\bbased on\b)"
    r"|\b(?:papers?|stud(?:y|ies))\b.{0,25}\b(?:cite|citation|doi)\b|\b(?:cite|doi)\b.{0,30}\b(?:papers?|stud(?:y|ies))\b|\bliterature (?:review|survey)\b|शोध ?पत्र|शोध ?निबंध|संशोधन (?:लेख|पेपर)", re.IGNORECASE)
_LAWS = re.compile(
    r"^(?=.*\b(?:which|what|how|can|could|is|are|does|do|under|tell|show|explain|find|list|give|relevant|pull)\b)"
    r".*(?:\blaws?\b|\blegal(?:ly)?\b(?! limit)|\blegislation\b|\bregulations\b|\b(?:air|environment\w*(?: protection)?|motor vehicles?) act\b|\b(?:which|what) (?:acts?|sections?)\b|\bpenalt(?:y|ies)\b)"
    r"|\bwho\b.{0,20}\b(?:responsible|in charge)\b.{0,20}\bpollution control\b|क़ानून|कानून|कायद|धारा \d|कलम \d", re.IGNORECASE)

WELCOME = {
    "researcher": {
        "en": "**Noted: you are a researcher.** From now on, reports come as a paper (abstract, data and methods, results, validation, references; in English), and answers show the error and papers to read.\n\n"
              "Try *\"Make a report for Mumbai on 23 Nov 2025\"* or *\"Find papers about NO₂ in Andheri\"*. To change back, say *\"I am a general user\"*.",
        "hi": "**ठीक है, आप शोधकर्ता हैं।** अब रिपोर्ट शोधपत्र के रूप में बनेगी (सारांश, डेटा और विधि, नतीजे, सत्यापन, संदर्भ; अंग्रेज़ी में), और जवाबों में त्रुटि और पढ़ने के लिए शोधपत्र होंगे।",
        "mr": "**ठीक आहे, तुम्ही संशोधक आहात.** आता अहवाल शोधनिबंधाच्या स्वरूपात मिळेल (सारांश, डेटा आणि पद्धत, निकाल, पडताळणी, संदर्भ; इंग्रजीत), आणि उत्तरांत त्रुटी व वाचण्यासाठी शोधनिबंध असतील."},
    "officer": {
        "en": "**Noted: you are an officer.** From now on, reports come as a note for the file (decision, evidence, what the law allows, proposed action, signatures), and answers show the legal steps.\n\n"
              "Try *\"Build a case for Andheri East on 23 Nov 2025\"* or *\"Which laws apply?\"*. To change back, say *\"I am a general user\"*.",
        "hi": "**ठीक है, आप अधिकारी हैं।** अब रिपोर्ट फ़ाइल नोट के रूप में बनेगी (निर्णय, सबूत, कानून क्या अनुमति देता है, प्रस्तावित कार्रवाई, हस्ताक्षर), और जवाबों में कानूनी कदम होंगे।",
        "mr": "**ठीक आहे, तुम्ही अधिकारी आहात.** आता अहवाल फाइल टीपेच्या स्वरूपात मिळेल (निर्णय, पुरावे, कायदा काय परवानगी देतो, प्रस्तावित कारवाई, सह्या), आणि उत्तरांत कायदेशीर पायऱ्या असतील."},
    "general": {"en": "**Noted.** Reports are back to the general layout.", "hi": "**ठीक है।** रिपोर्ट अब फिर सामान्य रूप में बनेगी।", "mr": "**ठीक आहे.** अहवाल पुन्हा सामान्य स्वरूपात मिळेल."},
}
PAPERS = {"en": ("**Papers to start with**", "Newer papers about {place}, as ready-made searches", "I picked these {n} sources and checked that they exist, but I do not browse the web, so newer work may be missing."),
          "hi": ("**पढ़ने के लिए शोधपत्र**", "{place} पर नए शोधपत्रों की तैयार खोज", "ये {n} स्रोत चुने हुए हैं और उनका होना जाँचा गया है। मैं इंटरनेट नहीं खोलता, इसलिए नए शोध छूट सकते हैं।"),
          "mr": ("**वाचण्यासाठी शोधनिबंध**", "{place} बद्दल नव्या शोधनिबंधांचे तयार शोध", "हे {n} स्रोत निवडलेले आहेत आणि ते अस्तित्वात असल्याचे तपासले आहे. मी इंटरनेट उघडत नाही, म्हणून नवे संशोधन राहू शकते.")}
LAWS = {"en": "**Laws for acting on air pollution in Mumbai**", "hi": "**मुंबई में वायु प्रदूषण पर कार्रवाई के कानून**", "mr": "**मुंबईतील वायुप्रदूषणावर कारवाईचे कायदे**"}
TAIL = {
    "researcher": {"en": "### 📚 For your paper\nThe map's RMSE against CPCB stations is {rmse}, so do not compare neighbourhoods with it. The PDF is laid out as a paper, with references. To read first:",
                   "hi": "### 📚 आपके शोधपत्र के लिए\nCPCB स्टेशनों के मुकाबले नक्शे का RMSE {rmse} है, इसलिए इससे इलाकों की तुलना न करें। PDF शोधपत्र के रूप में है, संदर्भों के साथ। पहले पढ़ें:",
                   "mr": "### 📚 तुमच्या शोधनिबंधासाठी\nCPCB केंद्रांच्या तुलनेत नकाशाचा RMSE {rmse} आहे, म्हणून त्यावरून भागांची तुलना करू नका. PDF शोधनिबंधाच्या स्वरूपात आहे, संदर्भांसह. आधी वाचा:"},
    "officer": {"en": "### ⚖️ For your file\nThe PDF is a note for the file, ready to check and sign. The steps the law gives you first:",
                "hi": "### ⚖️ आपकी फ़ाइल के लिए\nPDF एक फ़ाइल नोट है, जाँच और हस्ताक्षर के लिए तैयार। कानून के पहले कदम:",
                "mr": "### ⚖️ तुमच्या फाइलसाठी\nPDF ही फाइल टीप आहे, तपासणी आणि सहीसाठी तयार. कायद्यातील पहिल्या पायऱ्या:"},
}


def said(text: str) -> str | None:
    """The reader a message names ("I am a researcher"); None when it names none."""
    if _NOT.search(text):
        return "general"
    return next((who for who, pattern in _SAYS.items() if pattern.search(text)), None)


def of_role(role: str | None) -> str | None:
    """The reader behind a form's role field ("Environmental Scientist")."""
    return next((who for who, pattern in _ROLE.items() if pattern.search(role or "")), None)


def wants_report(text: str) -> bool:
    """"Write a research paper for Mumbai on 23 Nov": a report in that layout."""
    return bool(_MAKE_PAPER.search(text))


def _paper(key: str) -> str:
    _, authors, year, title, _, link, use = ref.PAPERS[key]
    return f"- [{title}]({link}), {authors.split(',')[0]}{' et al.' if authors.count(',') > 1 else ''} {year}: {use}"


def papers(place: str, language: str = "en") -> str:
    head, newer, note = PAPERS[language]
    parts = [head]
    for topic, title in ref.TOPICS.items():
        parts.append(f"**{title}**\n" + "\n".join(_paper(k) for k, p in ref.PAPERS.items() if p[0] == topic))
    links = " · ".join(f"[{name}]({link})" for name, link in ref.search_links(place))
    return "\n\n".join([*parts, f"{newer.format(place=place)}: {links}", note.format(n=len(ref.PAPERS))]).replace("NO2", "NO₂")


def _law(row: tuple, language: str) -> str:
    provision, link, words = row
    return f"- [{provision}]({link}): {words[language][0]}. *{words[language][1]}*"


def laws(language: str = "en") -> str:
    return "\n\n".join([LAWS[language], "\n".join(_law(row, language) for row in ref.LAWS), "\n".join(f"- {n}" for n in ref.LAW_NOTES[language])]).replace("NO2", "NO₂")


def answer(query: str, language: str, location: str | None = None) -> str | None:
    """Papers, laws, or a word of confirmation when the message only says who is asking; None for anything else."""
    language = language if language in LAWS else "en"
    if _LAWS.search(query):
        return laws(language)
    if _PAPERS.search(query) and not wants_report(query):
        return papers((places.find(query) or [location or "Mumbai"])[0], language)
    who = said(query)
    alone = who and not wants_report(query) and not re.search(r"\d|\?", query) and len(query.split()) <= 12 \
        and not re.search(r"\b(?:report|map|case|forecast|show|make|build|give|find|get|want|need|data|download|where|what|which|how)\b|रिपोर्ट|अहवाल|नक्शा|नकाशा|केस", query, re.IGNORECASE)
    return WELCOME[who][language] if alone else None


RESEARCH_HEAD = {"en": "### 🔬 Your research starting point", "hi": "### 🔬 आपके शोध की शुरुआत (अंग्रेज़ी में, जैसे शोधपत्र)", "mr": "### 🔬 तुमच्या संशोधनाची सुरुवात (इंग्रजीत, शोधनिबंधाप्रमाणे)"}
_RESEARCH = re.compile(r"\b(?:next steps?|steps? (?:to take|should i take)|research (?:questions?|ideas?|gaps?|plan)|hypothes[ie]s|where (?:do|should|can) i (?:start|begin))\b", re.IGNORECASE)
_RESEARCHER_ASKS = re.compile(r"\bwhy\b.{0,40}\b(?:values?|readings?|numbers?|high|low|levels?|concentrations?|no2)\b|\bwhat(?:.?s| is| are| could be| caused?| causes)?\b.{0,25}\b(?:causes?|caused|causing|reasons?)\b"
                              r"|\bwhat (?:should|can|do|to) (?:i |we )?(?:do|take|study|investigate|check|look at)\b.{0,20}\b(?:next|now|first)\b|(?:अगला|आगे) (?:क्या|कदम)|कारण क्या|पुढे काय|कारण काय", re.IGNORECASE)


def asks_for_research(query: str, who: str | None) -> bool:
    """A researcher's three first questions: what next, why these values, what is the cause."""
    return bool(_RESEARCH.search(query) or (who == "researcher" and _RESEARCHER_ASKS.search(query)))


_PARTS = {"1": re.compile(r"\bwhy\b|क्यों", re.IGNORECASE), "2": re.compile(r"\bcaus\w*|\breasons?\b|\bhypothes\w*|कारण", re.IGNORECASE),
          "3": re.compile(r"\bnext\b|\bsteps?\b|\b(?:start|begin|first|now)\b|आगे|अगला|पुढे", re.IGNORECASE)}
OTHER_PARTS = "*You can also ask: \"Why are these values coming?\", \"What is the cause?\" or \"What should I do next?\"*"


def research(place: str, bbox: str, date: str, language: str = "en", query: str = "") -> str:
    """Why the values are as they are, causes to test and next steps, or only the one that ``query`` asks for; empty when nothing is stored for the day."""
    from app.services import research_service

    lines = research_service.start(place, bbox, date)
    asked = [n for n, pattern in _PARTS.items() if pattern.search(query)]
    if len(asked) == 1 and any(line.startswith(f"**{asked[0]}. ") for line in lines):
        starts = [i for i, line in enumerate(lines) if re.match(r"\*\*\d\. ", line)] + [len(lines)]
        part = int(asked[0]) - 1
        lines = [lines[0], "", *([] if part else lines[2:starts[0]]), *lines[starts[part]:starts[part + 1]], "", OTHER_PARTS]
    return "\n".join([RESEARCH_HEAD.get(language, RESEARCH_HEAD["en"]), f"**{place}, {date}**", "", *lines]) if lines else ""


def tail(who: str, language: str) -> str:
    """What a researcher or an officer needs beside the answer about a day."""
    language = language if language in LAWS else "en"
    if who == "officer":
        return "\n".join([TAIL[who][language], *(_law(row, language) for row in ref.LAWS[:3]), f"- {ref.LAW_NOTES[language][0]}"])
    rmse = ", ".join(f"{s['rmse']} µg/m³ ({s['period']})" for s in accuracy.scores())
    return "\n".join([TAIL[who][language].format(rmse=rmse), *(_paper(k) for k in ("mangaraj", "lee", "ploton"))]).replace("NO2", "NO₂")
