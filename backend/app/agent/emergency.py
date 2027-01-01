"""Someone who cannot breathe gets the emergency number, before anything else is looked at."""

import re

# signs in a person; a general question ("is chest pain a symptom of PM2.5?") is not a call for help
_NOT_DATA = r"(?! (?:quality|pollution|data|readings?|samples?|monitor\w*|sensors?|purifiers?|index|info\w*|forecasts?|reports?|conditioners?)\b)"  # "get air quality data" is no call for help
_SIGNS = re.compile(
    r"\b(?:can(?:no|')?t|can not|unable to|struggl\w+ (?:to|for)|hard to|not able to|difficult to|trouble|difficulty|problems?) (?:to |in |with )?breath\w*"
    r"|\b(?:not|stopped|isn't) breathing\b|\bgasping\b|\bshort(?:ness)? of breath\b|\bbreathless\w*|\bchest (?:pain|hurts|is (?:tight|hurting))|\bpain in (?:my |the |his |her )?chest"
    r"|\b(?:lips?|face|skin) (?:is |are |have |has )?(?:turn\w+ |gone |going )?(?:blue|gr[ea]y)\b|\bblue lips\b|\bturn(?:ing|ed) blue\b"
    r"|\b(?:having|has|have) an asthma attack|\bunconscious\b|\bwheez\w+|\bchok(?:ing|ed)\b|\bsuffocat\w+|\binhaler\b.{0,20}(?:\bnot\b|n't\b|\bno longer\b|\bempty\b)|\bstruggl\w+ for (?:any |enough )?air\b" + _NOT_DATA +
    r"|(?:\b(?:not|cannot|barely|hardly|unable to|trouble|difficulty|problems?|struggl\w+(?: to)?)|n't) (?:able to )?get(?:ting)? (?:any |enough |in )?air\b" + _NOT_DATA +
    r"|\bget(?:ting)? (?:any |enough )?air in(?:to)? (?:my|his|her|their|the) (?:lungs?|chest)\b"
    r"|\bsa+ns (?:nahi|nahin|lene me|phool|ful)|\bdam ghut|\bse+ne (?:me|mein) dard|\bbehosh"
    r"|(?:साँस|सांस|श्वास)[^।.?!]{0,25}(?:नहीं|नही|तकलीफ|तकलीफ़|दिक्कत|दिक़्क़त|फूल|परेशानी|येत नाही|त्रास|अडचण|लागल)"
    r"|दम[^।.?!]{0,8}(?:घुट|फूल|लाग)|धाप|गुदमर|घरघरा"
    r"|(?:सीने|छाती)[^।.?!]{0,8}दर्द|छातीत[^।.?!]{0,8}दुख|(?:होंठ|होठ|ओठ)[^।.?!]{0,8}(?:नीले|निळे)|(?:नीले|निळे) (?:होंठ|होठ|ओठ)|बेहोश|बेशुद्ध",
    re.IGNORECASE)
_PEOPLE = r"he|she|baby|child|kid|son|daughter|mother|father|mom|mum|dad|wife|husband|friend|brother|sister|grand\w+|man|woman|boy|girl|someone|somebody|colleague|neighbou?r|patient"
_DOWN = re.compile(rf"\b(?:{_PEOPLE})\b.{{0,30}}\b(?:collapsed|fainted|passed out|not responding|unresponsive|not waking|won't wake)\b"
                   r"|(?:गिर|कोसळ|पड़)[^।.?!]{0,30}(?:होश|उठ नहीं|जवाब नहीं|प्रतिसाद)", re.IGNORECASE)
_PERSON = re.compile(rf"\b(?:i|i'm|i've|me|my|we|our|help|{_PEOPLE}|mera|meri|mere|mujhe|papa|mummy|beta|beti)\b"
                     r"|मेरा|मेरी|मेरे|मुझे|मुझसे|हमार|पापा|मम्मी|पिता|माँ|बेटा|बेटी|बच्चा|बच्ची|बच्चे|माझ|मला|बाबा|आई|बाळ|मुला|मुली|मुलगी|उसे|उसकी|त्याला|तिला|मदद|मदत", re.IGNORECASE)
_GENERAL = re.compile(
    r"\bsymptoms?\b|\bis it\b|\bhow many\b|\bhow (?:does|do|can|often)\b|\bcauses?\b|\bexposure\b|\brisk of\b|\bcan (?:no2|pm|pollution|smog|dust|bad air)|\b(?:does|do|is|are) (?:no2|pm|pollution|smog|dust|bad air)"
    r"|\b(?:city|mumbai|delhi|pune|traffic|smog|pollution|people|citizens|residents|\w*trees?)\b(?: \w+){0,2} (?:can't|cannot|can not|chok\w+|gasping|suffocat\w+|struggl\w+|have trouble)"
    r"|लक्षण|कितने|कितनी|किती|(?:क्या|का)\s.{0,40}(?:प्रदूषण|हवा|धूल|धूळ)|(?:प्रदूषण|हवा|हवे|धूल|धुळी|प्रदूषणा)\S*\s.{0,40}(?:क्या|का\b|होती है\s*\?|होतो का)", re.IGNORECASE)


ANSWER = {
    "en": "**Call 108 now (free ambulance) or go to the nearest hospital.** Do not wait for air-quality information.\n\n"
          "- **Smell of gas or thick smoke:** first get everyone out into fresh air, if you can do it safely.\n"
          "- **Awake but short of breath:** sit them upright, keep them calm, and help them use their own inhaler if they have one.\n"
          "- **Fainted or not responding:** do not sit them up. If they breathe normally, lay them on their side. If not, tell 108 at once and follow their instructions.",
    "hi": "**अभी 108 पर कॉल करें (मुफ़्त एम्बुलेंस) या सबसे पास के अस्पताल जाएँ।** हवा की जानकारी का इंतज़ार न करें।\n\n"
          "- **गैस की गंध या घना धुआँ:** सुरक्षित हो तो पहले सबको खुली हवा में ले जाएँ।\n"
          "- **होश में हैं पर साँस फूल रही है:** सीधा बैठाएँ, शांत रखें, और अपना इनहेलर हो तो लेने में मदद करें।\n"
          "- **बेहोश हैं या जवाब नहीं दे रहे:** उन्हें बैठाएँ नहीं। साँस सामान्य हो तो करवट से लिटाएँ। न हो तो तुरंत 108 को बताएँ और उनके निर्देश मानें।",
    "mr": "**आत्ताच 108 वर कॉल करा (मोफत रुग्णवाहिका) किंवा जवळच्या रुग्णालयात जा.** हवेच्या माहितीची वाट पाहू नका.\n\n"
          "- **गॅसचा वास किंवा दाट धूर:** सुरक्षित असेल तर आधी सर्वांना मोकळ्या हवेत न्या.\n"
          "- **शुद्धीवर आहेत पण दम लागतो:** सरळ बसवा, शांत ठेवा, आणि स्वतःचा इनहेलर असल्यास घेण्यास मदत करा.\n"
          "- **बेशुद्ध आहेत किंवा प्रतिसाद देत नाहीत:** त्यांना बसवू नका. श्वास नीट असेल तर कुशीवर झोपवा. नसेल तर लगेच 108 ला सांगा आणि त्यांच्या सूचना पाळा.",
}


def answer(text: str, language: str = "en") -> str | None:
    text = text.replace("\u2019", "'")
    urgent = _DOWN.search(text) or (_SIGNS.search(text) and (_PERSON.search(text) or not _GENERAL.search(text)))
    return ANSWER.get(language, ANSWER["en"]) if urgent else None
