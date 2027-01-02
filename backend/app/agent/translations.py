"""Hindi and Marathi versions of the sentences the specialists and the mission controller write.

Each row of LINES is an English line as the code writes it, with {placeholders}, then Hindi and Marathi. A line that
matches no row stays in English, so after rewording a sentence in the code, update its row here
(tests/test_chat_translations.py checks whole answers).
"""

from __future__ import annotations

import re
from functools import lru_cache

from app.services import street_readings
from ml_engine.report.texts import BAND, DRIVER, SOURCE

_LANG = {"hi": 0, "mr": 1}

LINES: list[tuple[str, str, str]] = [
    # Mission controller
    ("🔴 CRITICAL — {h}", "🔴 गंभीर — {h}", "🔴 गंभीर — {h}"),
    ("🟠 HIGH — {h}", "🟠 उच्च — {h}", "🟠 उच्च — {h}"),
    ("🟡 MODERATE — {h}", "🟡 मध्यम — {h}", "🟡 मध्यम — {h}"),
    ("🟢 LOW — {h}", "🟢 कम — {h}", "🟢 कमी — {h}"),
    ("⚪ NOT CONFIRMED — {h}", "⚪ पुष्टि नहीं — {h}", "⚪ खात्री नाही — {h}"),
    ("No CPCB reading confirms the map's estimate", "किसी CPCB रीडिंग से नक्शे के अनुमान की पुष्टि नहीं होती", "कोणत्याही CPCB रीडिंगने नकाशाच्या अंदाजाची खात्री होत नाही"),
    ("You named no place I know, so this is about Mumbai.", "आपने ऐसी कोई जगह नहीं बताई जो मैं जानता हूँ, इसलिए यह मुंबई के बारे में है।", "तुम्ही मला माहीत असलेले ठिकाण सांगितले नाही, म्हणून हे मुंबईबद्दल आहे."),
    ("The latest CPCB readings are from {d}, {n} h ago. That is too old for a live forecast.", "CPCB की आख़िरी रीडिंग {d} की है, {n} घंटे पुरानी। ताज़ा पूर्वानुमान के लिए यह बहुत पुरानी है।", "CPCB चे शेवटचे रीडिंग {d} चे आहे, {n} तास जुने. ताज्या अंदाजासाठी ते खूप जुने आहे."),
    ("Hazardous conditions detected — immediate action required", "खतरनाक स्थिति मिली — तुरंत कार्रवाई ज़रूरी", "धोकादायक स्थिती आढळली — त्वरित कारवाई आवश्यक"),
    ("Significant pollution event — investigation recommended", "प्रदूषण की बड़ी घटना — जाँच की सलाह", "प्रदूषणाची मोठी घटना — तपासणीची शिफारस"),
    ("Elevated levels detected — enhanced monitoring advised", "बढ़ा हुआ स्तर मिला — अधिक निगरानी की सलाह", "वाढलेली पातळी आढळली — अधिक देखरेखीचा सल्ला"),
    ("Nothing above the CPCB limit was found", "CPCB सीमा से ऊपर कुछ नहीं मिला", "CPCB मर्यादेपेक्षा जास्त काही आढळले नाही"),
    ("24-hour air-quality limits not checked in this request", "इस अनुरोध में 24-घंटे की सीमाएँ नहीं जाँची गईं", "या विनंतीत 24-तासांच्या मर्यादा तपासल्या नाहीत"),
    ("Case file: {x}", "केस फ़ाइल: {x}", "केस फाइल: {x}"),
    ("The PDF below holds this case file.", "नीचे की PDF में यह केस फ़ाइल है।", "खालील PDF मध्ये ही केस फाइल आहे."),
    ("NO₂ map", "NO₂ का नक्शा", "NO₂ चा नकाशा"),
    ("No stored map for this place and day", "इस जगह और दिन का नक्शा नहीं है", "या ठिकाणाचा आणि दिवसाचा नकाशा नाही"),
    ("These what-if numbers are for the whole Mumbai map, not for this place alone.", "ये क्या-अगर के आँकड़े पूरे मुंबई के नक्शे के लिए हैं, केवल इस जगह के लिए नहीं।", "हे काय-झाले-तर आकडे संपूर्ण मुंबई नकाशासाठी आहेत, फक्त या जागेसाठी नाहीत."),
    ("There is no stored map of the day you asked for, so this answer is about the closest day that has one.", "आपके पूछे गए दिन का नक्शा सहेजा हुआ नहीं है, इसलिए यह जवाब सबसे नज़दीकी दिन का है जिसका नक्शा है।", "तुम्ही विचारलेल्या दिवसाचा नकाशा साठवलेला नाही, म्हणून हे उत्तर नकाशा असलेल्या सर्वात जवळच्या दिवसाचे आहे."),
    ("You named no day, so this is the latest mostly clear day that CPCB stations measured too.", "आपने कोई दिन नहीं बताया, इसलिए यह सबसे नया ज़्यादातर साफ़ दिन है जिसे CPCB स्टेशनों ने भी मापा है।", "तुम्ही दिवस सांगितला नाही, म्हणून हा CPCB स्टेशनांनीही मोजलेला सर्वात अलीकडचा बहुतांश निरभ्र दिवस आहे."),
    ("Preliminary map: it is made from fast satellite data and is replaced when the final data is out.", "**शुरुआती नक्शा:** यह जल्दी मिलने वाले उपग्रह डेटा से बना है और अंतिम डेटा आने पर बदल दिया जाता है।", "**प्राथमिक नकाशा:** तो लवकर मिळणाऱ्या उपग्रह डेटावरून बनवला आहे आणि अंतिम डेटा आल्यावर बदलला जातो."),
    ("Measured above the CPCB limit of 80 µg/m³: {x}", "**CPCB की सीमा 80 µg/m³ से ऊपर मापा गया:** {x}", "**CPCB च्या 80 µg/m³ मर्यादेपेक्षा जास्त मोजले:** {x}"),
    ("Highest measured value: {x} µg/m³ (CPCB limit 80)", "**सबसे ऊँची मापी गई मात्रा:** {x} µg/m³ (CPCB सीमा 80)", "**सर्वाधिक मोजलेले मूल्य:** {x} µg/m³ (CPCB मर्यादा 80)"),
    ("How to read it: the colours are our model's estimate and the circles are measurements. Where they differ, trust the circles.", "**कैसे पढ़ें:** रंग हमारे मॉडल का अनुमान हैं और गोले मापी गई मात्रा। जहाँ फ़र्क हो, गोलों पर भरोसा करें।", "**कसे वाचावे:** रंग आमच्या मॉडेलचा अंदाज आहेत आणि वर्तुळे मोजमाप आहेत. फरक असल्यास वर्तुळांवर विश्वास ठेवा."),
    ("Date: {x}", "**तारीख़:** {x}", "**तारीख:** {x}"),
    ("Location: {x}", "**स्थान:** {x}", "**ठिकाण:** {x}"),
    ("How far to trust the map: against CPCB stations in Mumbai it was off by 13 to 16 µg/m³ on average (Nov-Dec 2025 and 2026). It shows which days are better or worse, but it cannot rank neighbourhoods. For high readings and the legal limit, use the CPCB stations: the map reads too low on those days.",
     "**नक्शे पर कितना भरोसा करें:** मुंबई के CPCB स्टेशनों से औसत अंतर 13 से 16 µg/m³ रहा (नवंबर-दिसंबर 2025 और 2026)। यह बताता है कि कौन से दिन बेहतर या बदतर हैं, पर मोहल्लों की तुलना नहीं कर सकता। ऊँची रीडिंग और कानूनी सीमा के लिए CPCB स्टेशन देखें: ऐसे दिनों में नक्शा बहुत कम दिखाता है।",
     "**नकाशावर किती विश्वास ठेवावा:** मुंबईतील CPCB स्टेशनपेक्षा सरासरी फरक 13 ते 16 µg/m³ होता (नोव्हेंबर-डिसेंबर 2025 आणि 2026). कोणते दिवस चांगले किंवा वाईट आहेत ते तो दाखवतो, पण परिसरांची तुलना करू शकत नाही. जास्त रीडिंग आणि कायदेशीर मर्यादेसाठी CPCB स्टेशन पहा: अशा दिवशी नकाशा खूप कमी दाखवतो."),
    ("Above the WHO guideline for 24 hours", "WHO के 24 घंटे के दिशानिर्देश से ऊपर", "WHO च्या 24 तासांच्या मार्गदर्शक मूल्यापेक्षा जास्त"),
    ("{a} of {n} CPCB station(s) measured more than the limit that day: {l} µg/m³. The map alone does not show this.",
     "उस दिन {n} में से {a} CPCB स्टेशनों ने सीमा से ज़्यादा मापा: {l} µg/m³। केवल नक्शे में यह नहीं दिखता।", "त्या दिवशी {n} पैकी {a} CPCB स्टेशनांनी मर्यादेपेक्षा जास्त मोजले: {l} µg/m³. फक्त नकाशात हे दिसत नाही."),
    ("Highest of {n} CPCB station(s) that day: {l}, {v} µg/m³. Places without a station may differ.",
     "उस दिन {n} CPCB स्टेशनों में सबसे ज़्यादा: {l}, {v} µg/m³। जहाँ स्टेशन नहीं है, वहाँ अलग हो सकता है।", "त्या दिवशी {n} CPCB स्टेशनांपैकी सर्वाधिक: {l}, {v} µg/m³. जिथे स्टेशन नाही तिथे वेगळे असू शकते."),
    ("No CPCB station reading for this area and day, so the map alone cannot confirm the limits.",
     "इस इलाके और दिन की कोई CPCB रीडिंग नहीं है, इसलिए केवल नक्शे से सीमा की पुष्टि नहीं हो सकती।", "या भागासाठी आणि दिवसासाठी CPCB रीडिंग नाही, त्यामुळे फक्त नकाशावरून मर्यादेची खात्री होत नाही."),
    ("ℹ️ Check a CPCB station or measure on site before calling this area safe.", "ℹ️ इस इलाके को सुरक्षित कहने से पहले CPCB स्टेशन देखें या मौके पर मापें।", "ℹ️ हा भाग सुरक्षित म्हणण्यापूर्वी CPCB स्टेशन पहा किंवा प्रत्यक्ष मोजा."),
    ("🔍 Analysis", "🔍 विश्लेषण", "🔍 विश्लेषण"),
    ("💡 Why the AI Decided This (SHAP Explainability)", "💡 AI ने ऐसा क्यों माना (SHAP व्याख्या)", "💡 AI ने असे का ठरवले (SHAP स्पष्टीकरण)"),
    ("📈 Forecast", "📈 पूर्वानुमान", "📈 अंदाज"),
    ("🧪 What-If Scenario Analysis ({n})", "🧪 क्या-अगर विश्लेषण ({n})", "🧪 जर-तर विश्लेषण ({n})"),
    ("📋 Regulatory Compliance", "📋 मानकों का अनुपालन", "📋 मानकांचे पालन"),
    ("🛩️ Drone Assessment", "🛩️ ड्रोन आकलन", "🛩️ ड्रोन मूल्यांकन"),
    ("📄 Report", "📄 रिपोर्ट", "📄 अहवाल"),
    ("⚡ Recommended Actions", "⚡ सुझाए गए कदम", "⚡ सुचवलेल्या कृती"),
    ("*Evidence trail: {x}*", "*साक्ष्य (तकनीकी): {x}*", "*पुरावे (तांत्रिक): {x}*"),
    # Analysis
    ("No map is stored for this place and day. Ready to use: Mumbai, 1 November to 31 December 2025 and 1 November to 20 December 2026. The chat uses stored maps only.",
     "इस जगह और दिन का कोई नक्शा सहेजा हुआ नहीं है। तैयार डेटा: मुंबई, 1 नवंबर से 31 दिसंबर 2025 और 1 नवंबर से 20 दिसंबर 2026। चैट केवल सहेजे हुए नक्शे इस्तेमाल करता है।",
     "या ठिकाणाचा आणि दिवसाचा नकाशा साठवलेला नाही. तयार डेटा: मुंबई, 1 नोव्हेंबर ते 31 डिसेंबर 2025 आणि 1 नोव्हेंबर ते 20 डिसेंबर 2026. चॅट फक्त साठवलेले नकाशे वापरते."),
    ("No analysis data available.", "विश्लेषण का डेटा उपलब्ध नहीं है।", "विश्लेषणाचा डेटा उपलब्ध नाही."),
    ("Area mean {p} is {v} ({s}).", "क्षेत्र में {p} का औसत **{v}** है ({s})।", "क्षेत्रातील {p} ची सरासरी **{v}** आहे ({s})."),
    ("⚠️ Note: Values are {m} data ({u}), NOT surface concentration. Direct NAAQS comparison is not valid.",
     "⚠️ **ध्यान दें:** ये मान {m} डेटा ({u}) हैं, ज़मीनी सांद्रता नहीं। NAAQS से सीधी तुलना मान्य नहीं है।",
     "⚠️ **टीप:** ही मूल्ये {m} डेटा ({u}) आहेत, जमिनीलगतची सांद्रता नाही. NAAQS शी थेट तुलना ग्राह्य नाही."),
    ("This is {p}% {d} the CPCB 24-h limit.", "यह CPCB की 24-घंटे की सीमा से {p}% {d} है।", "हे CPCB च्या 24-तासांच्या मर्यादेपेक्षा {p}% {d} आहे."),
    ("{n} anomalous zone(s) detected covering {a} km².", "**{n} असामान्य क्षेत्र** मिले, कुल {a} km²।", "**{n} असामान्य क्षेत्रे** आढळली, एकूण {a} km²."),
    ("High value {r} on the map (not a proven hotspot), near {n}: {v} ({b} band). Sources: {s}.", "नक्शे पर ऊँचा मान {r} (साबित हॉटस्पॉट नहीं), **{n}** के पास: {v} ({b} श्रेणी)। स्रोत: {s}।",
     "नकाशावरील उच्च मूल्य {r} (सिद्ध हॉटस्पॉट नाही), **{n}** जवळ: {v} ({b} श्रेणी). स्रोत: {s}."),
    ("Anomaly details:", "**असामान्य क्षेत्रों का विवरण:**", "**असामान्य क्षेत्रांचा तपशील:**"),
    ("{n}: {k}. Likely causes: {r}.", "**{n}**: {k}। संभावित कारण: {r}।", "**{n}**: {k}. संभाव्य कारणे: {r}."),
    ("exceeds CPCB 24-h limit ({v})", "CPCB की 24-घंटे की सीमा से ऊपर ({v})", "CPCB च्या 24-तासांच्या मर्यादेपेक्षा जास्त ({v})"),
    ("unusual spike to {v} µg/m³ (baseline {b})", "अचानक {v} µg/m³ तक वृद्धि (सामान्यतः {b})", "अचानक {v} µg/m³ पर्यंत वाढ (सामान्यतः {b})"),
    ("unusual spike to {v} µg/m³", "अचानक {v} µg/m³ तक वृद्धि", "अचानक {v} µg/m³ पर्यंत वाढ"),
    # Last 24 hours at the CPCB stations
    ("{p} measured in the 24 hours to {t}, {w}:", "{t} तक के 24 घंटों में मापा गया {p}, {w}:", "{t} पर्यंतच्या 24 तासांत मोजलेले {p}, {w}:"),
    ("{n} CPCB station", "{n} CPCB स्टेशन", "{n} CPCB केंद्र"),
    ("Average: {v} µg/m³", "औसत: {v} µg/m³", "सरासरी: {v} µg/m³"),
    ("Highest daily averages: {x}", "सबसे ऊँचे दैनिक औसत: {x}", "सर्वाधिक दैनिक सरासरी: {x}"),
    ("Worst hour: {a} ({b} µg/m³), cleanest hour: {c} ({d} µg/m³)", "सबसे प्रदूषित घंटा: {a} ({b} µg/m³), सबसे साफ़ घंटा: {c} ({d} µg/m³)",
     "सर्वाधिक प्रदूषित तास: {a} ({b} µg/m³), सर्वात स्वच्छ तास: {c} ({d} µg/m³)"),
    ("Highest level expected: {v} µg/m³ at {t}.", "अनुमानित अधिकतम स्तर: {t} पर {v} µg/m³।", "अपेक्षित कमाल पातळी: {t} वाजता {v} µg/m³."),
    ("Average of the 24 hours to {t}: {a} of {n} station(s) above the CPCB limit, {b} of {m} above the WHO guideline.",
     "{t} तक के 24 घंटों का औसत: {n} में से {a} स्टेशन CPCB सीमा से ऊपर, {m} में से {b} WHO दिशानिर्देश से ऊपर।",
     "{t} पर्यंतच्या 24 तासांची सरासरी: {n} पैकी {a} केंद्रे CPCB मर्यादेपेक्षा वर, {m} पैकी {b} WHO मार्गदर्शक मूल्यापेक्षा वर."),
    ("The CPCB limit for {p} is for 8 hours, so the daily average is not held against it.", "{p} की CPCB सीमा 8 घंटे की है, इसलिए दैनिक औसत की उससे तुलना नहीं की गई।",
     "{p} ची CPCB मर्यादा 8 तासांची आहे, म्हणून दैनिक सरासरीची तिच्याशी तुलना केलेली नाही."),
    ("🔍 Look for sources first around: {x}.", "🔍 पहले इन जगहों के आसपास स्रोत खोजें: {x}।", "🔍 आधी या ठिकाणांजवळ स्रोत शोधा: {x}."),
    ("📋 Notify CPCB/SPCB regional office of the {p} exceedance.", "📋 {p} सीमा पार होने की सूचना CPCB/SPCB के क्षेत्रीय कार्यालय को दें।",
     "📋 {p} मर्यादा ओलांडल्याची माहिती CPCB/SPCB च्या प्रादेशिक कार्यालयाला द्या."),
    ("{n} CPCB stations measure {c}. A drone adds most more than {k} km from a station: ask about one neighbourhood to see whether it has one.",
     "{n} CPCB स्टेशन {c} में माप रहे हैं। ड्रोन वहाँ सबसे उपयोगी है जहाँ {k} km के भीतर स्टेशन नहीं है: किसी एक इलाके के बारे में पूछें।",
     "{n} CPCB केंद्रे {c} मध्ये मोजत आहेत. जिथे {k} km च्या आत केंद्र नाही तिथे ड्रोन सर्वात उपयोगी: एखाद्या भागाबद्दल विचारा."),
    ("No drone needed: {s} CPCB station is {k} km away and measures this area.", "ड्रोन की ज़रूरत नहीं: {s} CPCB स्टेशन {k} km दूर है और इस इलाके को मापता है।",
     "ड्रोनची गरज नाही: {s} CPCB केंद्र {k} km अंतरावर आहे आणि या भागाचे मोजमाप करते."),
    ("The nearest CPCB station, {s}, is {k} km away. A drone flight here would add new information.",
     "सबसे नज़दीकी CPCB स्टेशन, {s}, {k} km दूर है। यहाँ ड्रोन उड़ान से नई जानकारी मिलेगी।",
     "सर्वात जवळचे CPCB केंद्र, {s}, {k} km अंतरावर आहे. येथे ड्रोन उड्डाणातून नवीन माहिती मिळेल."),
    # SHAP
    ("Near {n} the model estimates {v} µg/m³, {d} {w} its average of {b}. Pushing it up: {u}. Pulling it down: {l}.",
     "{n} के पास मॉडल का अनुमान {v} µg/m³ है, जो उसके औसत {b} से {d} {w} है। बढ़ाने वाले कारक: {u}। घटाने वाले कारक: {l}।",
     "{n} जवळ मॉडेलचा अंदाज {v} µg/m³ आहे, जो त्याच्या सरासरी {b} पेक्षा {d} ने {w} आहे. वाढवणारे घटक: {u}. कमी करणारे घटक: {l}."),
    ("Near {n} the model estimates {v} µg/m³, {d} {w} its average of {b}. Pushing it up: {u}.",
     "{n} के पास मॉडल का अनुमान {v} µg/m³ है, जो उसके औसत {b} से {d} {w} है। बढ़ाने वाले कारक: {u}।",
     "{n} जवळ मॉडेलचा अंदाज {v} µg/m³ आहे, जो त्याच्या सरासरी {b} पेक्षा {d} ने {w} आहे. वाढवणारे घटक: {u}."),
    ("Near {n} the model estimates {v} µg/m³, {d} {w} its average of {b}. Pulling it down: {l}.",
     "{n} के पास मॉडल का अनुमान {v} µg/m³ है, जो उसके औसत {b} से {d} {w} है। घटाने वाले कारक: {l}।",
     "{n} जवळ मॉडेलचा अंदाज {v} µg/m³ आहे, जो त्याच्या सरासरी {b} पेक्षा {d} ने {w} आहे. कमी करणारे घटक: {l}."),
    ("These are exact SHAP values of the model that made this map. They show what the model relied on, not measured emission shares.",
     "ये इस नक्शे को बनाने वाले मॉडल के सटीक SHAP मान हैं। ये बताते हैं कि मॉडल ने किस पर भरोसा किया, उत्सर्जन की मापी गई हिस्सेदारी नहीं।",
     "ही हा नकाशा बनवणाऱ्या मॉडेलची अचूक SHAP मूल्ये आहेत. मॉडेलने कशावर भर दिला ते यातून दिसते, उत्सर्जनाचा मोजलेला वाटा नाही."),
    # Forecast
    ("⚠️ CPCB exceedance persists through +{h}h ({s}% of area above limit).", "⚠️ CPCB सीमा का उल्लंघन +{h} घंटे तक **बना रहेगा** ({s}% क्षेत्र सीमा से ऊपर)।",
     "⚠️ CPCB मर्यादेचे उल्लंघन +{h} तासांपर्यंत **कायम राहील** ({s}% क्षेत्र मर्यादेपेक्षा वर)."),
    ("⚠️ CPCB exceedance expected by +{h}h ({s}% of area).", "⚠️ +{h} घंटे तक CPCB सीमा पार होने की **संभावना** ({s}% क्षेत्र)।",
     "⚠️ +{h} तासांपर्यंत CPCB मर्यादा ओलांडण्याची **शक्यता** ({s}% क्षेत्र)."),
    ("✅ Conditions improving — exceedance share dropping to {s}% by +{h}h.", "✅ स्थिति **सुधर रही है** — +{h} घंटे तक सीमा से ऊपर का हिस्सा घटकर {s}% होगा।",
     "✅ स्थिती **सुधारत आहे** — +{h} तासांपर्यंत मर्यादेवरील भाग {s}% पर्यंत कमी होईल."),
    ("⚠️ Localized peak expected near {n} by +{h}h.", "⚠️ +{h} घंटे तक **{n}** के पास स्थानीय शिखर की संभावना।", "⚠️ +{h} तासांपर्यंत **{n}** जवळ स्थानिक उच्चांकाची शक्यता."),
    ("The map's forecast stays below the CPCB limit; it can miss peaks at single stations.", "नक्शे का पूर्वानुमान CPCB सीमा से नीचे है; किसी एक स्टेशन की ऊँची रीडिंग इससे छूट सकती है।",
     "नकाशाचा अंदाज CPCB मर्यादेखाली आहे; एखाद्या स्टेशनची जास्त रीडिंग त्यातून सुटू शकते."),
    ("Wind from {c} ({d}°) at {v} m/s.", "हवा {c} ({d}°) से {v} m/s की गति से।", "वारा {c} ({d}°) कडून {v} m/s वेगाने."),
    ("Stagnant conditions — pollutants will accumulate locally.", "**हवा ठहरी हुई है** — प्रदूषक यहीं जमा होंगे।", "**हवा स्थिर आहे** — प्रदूषक स्थानिक पातळीवर साचतील."),
    ("Moderate-to-strong wind — plume dispersal expected downwind.", "मध्यम से तेज़ हवा — प्रदूषण हवा की दिशा में फैलेगा।", "मध्यम ते जोरदार वारा — प्रदूषण वाऱ्याच्या दिशेने पसरेल."),
    ("Mean NO₂ rising from {a} to {b} µg/m³ over {h}h.", "{h} घंटे में औसत NO₂ {a} से {b} µg/m³ तक **बढ़ेगा**।", "{h} तासांत सरासरी NO₂ {a} वरून {b} µg/m³ पर्यंत **वाढेल**."),
    ("Mean NO₂ falling from {a} to {b} µg/m³ over {h}h.", "{h} घंटे में औसत NO₂ {a} से {b} µg/m³ तक **घटेगा**।", "{h} तासांत सरासरी NO₂ {a} वरून {b} µg/m³ पर्यंत **कमी होईल**."),
    ("Mean NO₂ stable around {a} µg/m³.", "औसत NO₂ {a} µg/m³ के आसपास **स्थिर** है।", "सरासरी NO₂ {a} µg/m³ च्या आसपास **स्थिर** आहे."),
    ("{p} forecast from CPCB readings, {w}:", "CPCB रीडिंग से {p} का पूर्वानुमान, {w}:", "CPCB नोंदींवरून {p} चा अंदाज, {w}:"),
    ("There is no forecast for {p} yet, only CPCB readings, {w}:", "{p} का पूर्वानुमान अभी नहीं है, केवल CPCB रीडिंग, {w}:",
     "{p} चा अंदाज अजून नाही, फक्त CPCB नोंदी, {w}:"),
    ("This analysis is about NO₂: there are no {p} maps in the chat. For recent readings ask for a {q} forecast of Mumbai or Delhi.",
     "यह विश्लेषण NO₂ का है: चैट में {p} के नक्शे नहीं हैं। ताज़ा रीडिंग के लिए मुंबई या दिल्ली का {q} पूर्वानुमान पूछें।",
     "हे विश्लेषण NO₂ चे आहे: चॅटमध्ये {p} चे नकाशे नाहीत. ताज्या नोंदींसाठी मुंबई किंवा दिल्लीचा {q} अंदाज विचारा."),
    ("average of {n} CPCB stations in {c}", "{c} के {n} CPCB स्टेशनों का औसत", "{c} मधील {n} CPCB केंद्रांची सरासरी"),
    ("{n} CPCB stations in {c}", "{c} के {n} CPCB स्टेशन", "{c} मधील {n} CPCB केंद्रे"),
    ("{n} CPCB station ({k} km from the centre of the area)", "{n} CPCB स्टेशन (क्षेत्र के केंद्र से {k} km)", "{n} CPCB केंद्र (क्षेत्राच्या मध्यापासून {k} km)"),
    ("{t}: {v} µg/m³ (latest reading, {a} h old)", "{t}: {v} µg/m³ (ताज़ा रीडिंग, {a} घंटे पुरानी)", "{t}: {v} µg/m³ (नवीनतम नोंद, {a} तासांपूर्वीची)"),
    ("{t}: {v} µg/m³ (latest reading)", "{t}: {v} µg/m³ (ताज़ा रीडिंग)", "{t}: {v} µg/m³ (नवीनतम नोंद)"),
    ("{t}: {v} µg/m³ expected", "{t}: {v} µg/m³ अनुमानित", "{t}: {v} µg/m³ अपेक्षित"),
    ("Highest expected at {t}: {l}.", "{t} पर सबसे अधिक अनुमान: {l}।", "{t} वाजता सर्वाधिक अपेक्षित: {l}."),
    ("Typical error for one station {h} h after its reading: ±{e} µg/m³.", "रीडिंग के {h} घंटे बाद एक स्टेशन की सामान्य त्रुटि: ±{e} µg/m³।",
     "नोंदीनंतर {h} तासांनी एका केंद्राची सामान्य त्रुटी: ±{e} µg/m³."),
    ("It also uses weather forecasts from [Open-Meteo](https://open-meteo.com/).", "इसमें [Open-Meteo](https://open-meteo.com/) के मौसम पूर्वानुमान भी इस्तेमाल हुए हैं।",
     "यात [Open-Meteo](https://open-meteo.com/) चे हवामान अंदाजही वापरले आहेत."),
    ("Typical error for the city average {h} h after the readings: ±{e} µg/m³ (±{g} if we took the usual level of that hour).",
     "रीडिंग के {h} घंटे बाद शहर के औसत की सामान्य त्रुटि: ±{e} µg/m³ (उस घंटे का सामान्य स्तर मानने पर ±{g})।",
     "नोंदीनंतर {h} तासांनी शहराच्या सरासरीची सामान्य त्रुटी: ±{e} µg/m³ (त्या तासाची नेहमीची पातळी मानल्यास ±{g})."),
    ("Note: this forecast ends on {t}, {h} hours after the latest CPCB reading. It covers only part of {d}.",
     "**ध्यान दें:** यह पूर्वानुमान {t} पर खत्म होता है, यानी आख़िरी CPCB रीडिंग के {h} घंटे बाद। इसमें {d} का केवल कुछ हिस्सा शामिल है।",
     "**टीप:** हा अंदाज {t} वाजता संपतो, म्हणजे शेवटच्या CPCB नोंदीनंतर {h} तासांनी. यात {d} चा फक्त काही भाग येतो."),
    ("Note: this forecast ends on {t}, {h} hours after the latest CPCB reading. It does not reach {d}.",
     "**ध्यान दें:** यह पूर्वानुमान {t} पर खत्म होता है, यानी आख़िरी CPCB रीडिंग के {h} घंटे बाद। यह {d} तक नहीं पहुँचता।",
     "**टीप:** हा अंदाज {t} वाजता संपतो, म्हणजे शेवटच्या CPCB नोंदीनंतर {h} तासांनी. तो {d} पर्यंत पोहोचत नाही."),
    ("Too few CPCB readings for a high-NO₂ warning.", "ज़्यादा NO₂ की चेतावनी के लिए CPCB रीडिंग बहुत कम हैं।", "जास्त NO₂ च्या इशाऱ्यासाठी CPCB नोंदी खूप कमी आहेत."),
    ("Warning: NO₂ may stay high until {t} at: {l}. These stations averaged above {v} µg/m³ in the 24 hours to {u}.",
     "**चेतावनी:** {t} तक NO₂ ज़्यादा रह सकता है: {l}। {u} तक के 24 घंटों में इन स्टेशनों का औसत {v} µg/m³ से ज़्यादा था।",
     "**इशारा:** {t} पर्यंत NO₂ जास्त राहू शकतो: {l}. {u} पर्यंतच्या 24 तासांत या केंद्रांची सरासरी {v} µg/m³ पेक्षा जास्त होती."),
    ("No high-NO₂ warning: none of the {n} station(s) with enough readings averaged above {v} µg/m³ in the 24 hours to {u}. A new high day can still start.",
     "ज़्यादा NO₂ की चेतावनी नहीं: {u} तक के 24 घंटों में पर्याप्त रीडिंग वाले {n} स्टेशनों में से किसी का औसत {v} µg/m³ से ज़्यादा नहीं था। फिर भी नया ज़्यादा प्रदूषण वाला दिन शुरू हो सकता है।",
     "जास्त NO₂ चा इशारा नाही: {u} पर्यंतच्या 24 तासांत पुरेशा नोंदी असलेल्या {n} केंद्रांपैकी एकाचीही सरासरी {v} µg/m³ पेक्षा जास्त नव्हती. तरीही नवा जास्त प्रदूषणाचा दिवस सुरू होऊ शकतो."),
    ("This warning is a simple rule, not AI: in {c}, {p}, {r}% of its warnings were right and it caught {f}% of the high periods.",
     "यह चेतावनी एक सरल नियम है, AI नहीं: {c} में, {p}, इसकी {r}% चेतावनियाँ सही निकलीं और इसने ज़्यादा NO₂ वाले {f}% समय को पकड़ा।",
     "हा इशारा एक साधा नियम आहे, AI नाही: {c} मध्ये, {p}, त्याचे {r}% इशारे बरोबर ठरले आणि जास्त NO₂ च्या {f}% कालावधी त्याने ओळखले."),
    ("The CPCB station forecast is not available right now.", "CPCB स्टेशनों का पूर्वानुमान अभी उपलब्ध नहीं है।", "CPCB केंद्रांचा अंदाज सध्या उपलब्ध नाही."),
    ("NO₂ forecast (wind and dispersion physics) from the {d} map, {s} km, in hours after the satellite pass (about 13:30):",
     "{d} के नक्शे से NO₂ पूर्वानुमान (हवा और फैलाव की भौतिकी), {s} km, उपग्रह के गुज़रने (लगभग 13:30) के बाद के घंटों में:",
     "{d} च्या नकाशावरून NO₂ अंदाज (वारा आणि प्रसाराचे भौतिकशास्त्र), {s} km, उपग्रह गेल्यानंतरच्या (सुमारे 13:30) तासांत:"),
    ("+{h} h: average {m} µg/m³, highest spot {x} µg/m³", "+{h} घंटे: औसत {m} µg/m³, सबसे अधिक {x} µg/m³", "+{h} तास: सरासरी {m} µg/m³, सर्वाधिक {x} µg/m³"),
    ("⚠️ There is no map for {a} yet, so this uses the closest stored one, from {b}. If the satellite data allows, the right map is being made now: ask again in a few minutes.",
     "⚠️ {a} का नक्शा अभी नहीं है, इसलिए सबसे नज़दीकी, **{b}** का नक्शा इस्तेमाल हुआ है। उपग्रह डेटा मिला तो सही नक्शा अभी बन रहा है: कुछ मिनट बाद फिर पूछें।",
     "⚠️ {a} चा नकाशा अजून नाही, म्हणून सर्वात जवळचा, **{b}** चा नकाशा वापरला आहे. उपग्रह डेटा मिळाल्यास योग्य नकाशा आता तयार होत आहे: काही मिनिटांनी पुन्हा विचारा."),
    ("The map for this place and date is being made now. Ask again in a few minutes.", "इस जगह और तारीख का नक्शा अभी बन रहा है। कुछ मिनट बाद फिर पूछें।",
     "या ठिकाणाचा आणि तारखेचा नकाशा आता तयार होत आहे. काही मिनिटांनी पुन्हा विचारा."),
    ("No forecast data available.", "पूर्वानुमान का डेटा उपलब्ध नहीं है।", "अंदाजाचा डेटा उपलब्ध नाही."),
    # Simulator
    ("With this change, the highest NO₂ value on the map shows a {p}% {d} ({v} µg/m³). On the map, residents above the CPCB limit: {a}; above the WHO guideline: {b}.",
     "इस बदलाव से नक्शे के सबसे ऊँचे NO₂ मान में {p}% की {d} ({v} µg/m³)। CPCB सीमा से ऊपर रहने वाले लोग: {a}; WHO दिशानिर्देश से ऊपर: {b}।",
     "या बदलामुळे नकाशावरील सर्वाधिक NO₂ मूल्यात {p}% {d} ({v} µg/m³). CPCB मर्यादेपेक्षा वर राहणारे लोक: {a}; WHO मार्गदर्शक मूल्यापेक्षा वर: {b}."),
    ("Before any change, {a} of {n} CPCB station(s) measured more than the limit that day: {x} µg/m³. The map reads too low on such days, so its count of residents misses people.",
     "बदलाव से पहले, उस दिन {n} में से {a} CPCB स्टेशन ने सीमा से ज़्यादा मापा: {x} µg/m³। ऐसे दिनों में नक्शा असल से कम दिखाता है, इसलिए लोगों की उसकी गिनती अधूरी है।",
     "बदलापूर्वी, त्या दिवशी {n} पैकी {a} CPCB स्टेशनने मर्यादेपेक्षा जास्त मोजले: {x} µg/m³. अशा दिवशी नकाशा प्रत्यक्षापेक्षा कमी दाखवतो, म्हणून लोकांची त्याची मोजणी अपुरी आहे."),
    ("With this change, the highest NO₂ value on the map shows a {p}% {d} ({v} µg/m³).",
     "इस बदलाव से नक्शे के सबसे ऊँचे NO₂ मान में {p}% की {d} ({v} µg/m³)।",
     "या बदलामुळे नकाशावरील सर्वाधिक NO₂ मूल्यात {p}% {d} ({v} µg/m³)."),
    ("What-if result: the highest value on the map drops by {x} µg/m³, with {n} fewer residents above the CPCB limit. It uses Mumbai's 2023 NOx emission shares everywhere: traffic 27.1%, industry 16.2%, power plants 33.4%, homes, aircraft and other 23.3% (unchanged). Construction adds dust, not NO₂. At ground level traffic may count for more and the power plant for less.",
     "**परिणाम:** नक्शे का सबसे ऊँचा मान {x} µg/m³ घटता है और CPCB सीमा से ऊपर रहने वाले {n} लोग कम होते हैं। इसमें हर जगह मुंबई के 2023 के NOx उत्सर्जन के हिस्से लिए गए हैं: यातायात 27.1%, उद्योग 16.2%, बिजलीघर 33.4%, घर, विमान और बाकी 23.3% (अपरिवर्तित)। निर्माण से धूल होती है, NO₂ नहीं। ज़मीनी स्तर पर यातायात का असर ज़्यादा और बिजलीघर का कम हो सकता है।",
     "**परिणाम:** नकाशावरील सर्वाधिक मूल्य {x} µg/m³ ने कमी होते आणि CPCB मर्यादेपेक्षा जास्त भागात राहणारे {n} लोक कमी होतात. यात सर्वत्र मुंबईचे 2023 चे NOx उत्सर्जनाचे वाटे वापरले आहेत: वाहतूक 27.1%, उद्योग 16.2%, वीज प्रकल्प 33.4%, घरे, विमाने आणि इतर 23.3% (न बदलणारे). बांधकामामुळे धूळ होते, NO₂ नाही. जमिनीलगत वाहतुकीचा परिणाम जास्त आणि वीज प्रकल्पाचा कमी असू शकतो."),
    ("What-if result: the highest value on the map drops by {x} µg/m³. It uses Mumbai's 2023 NOx emission shares everywhere: traffic 27.1%, industry 16.2%, power plants 33.4%, homes, aircraft and other 23.3% (unchanged). Construction adds dust, not NO₂. At ground level traffic may count for more and the power plant for less.", "**परिणाम:** नक्शे का सबसे ऊँचा मान {x} µg/m³ घटता है। इसमें हर जगह मुंबई के 2023 के NOx उत्सर्जन के हिस्से लिए गए हैं: यातायात 27.1%, उद्योग 16.2%, बिजलीघर 33.4%, घर, विमान और बाकी 23.3% (अपरिवर्तित)। निर्माण से धूल होती है, NO₂ नहीं। ज़मीनी स्तर पर यातायात का असर ज़्यादा और बिजलीघर का कम हो सकता है।",
     "**परिणाम:** नकाशावरील सर्वाधिक मूल्य {x} µg/m³ ने कमी होते. यात सर्वत्र मुंबईचे 2023 चे NOx उत्सर्जनाचे वाटे वापरले आहेत: वाहतूक 27.1%, उद्योग 16.2%, वीज प्रकल्प 33.4%, घरे, विमाने आणि इतर 23.3% (न बदलणारे). बांधकामामुळे धूळ होते, NO₂ नाही. जमिनीलगत वाहतुकीचा परिणाम जास्त आणि वीज प्रकल्पाचा कमी असू शकतो."),
    ("What-if result: the highest value on the map does not drop in this scenario. It uses Mumbai's 2023 NOx emission shares everywhere: traffic 27.1%, industry 16.2%, power plants 33.4%, homes, aircraft and other 23.3% (unchanged). Construction adds dust, not NO₂. At ground level traffic may count for more and the power plant for less.", "**परिणाम:** इस स्थिति में नक्शे का सबसे ऊँचा मान नहीं घटता। इसमें हर जगह मुंबई के 2023 के NOx उत्सर्जन के हिस्से लिए गए हैं: यातायात 27.1%, उद्योग 16.2%, बिजलीघर 33.4%, घर, विमान और बाकी 23.3% (अपरिवर्तित)। निर्माण से धूल होती है, NO₂ नहीं। ज़मीनी स्तर पर यातायात का असर ज़्यादा और बिजलीघर का कम हो सकता है।",
     "**परिणाम:** या परिस्थितीत नकाशावरील सर्वाधिक मूल्य कमी होत नाही. यात सर्वत्र मुंबईचे 2023 चे NOx उत्सर्जनाचे वाटे वापरले आहेत: वाहतूक 27.1%, उद्योग 16.2%, वीज प्रकल्प 33.4%, घरे, विमाने आणि इतर 23.3% (न बदलणारे). बांधकामामुळे धूळ होते, NO₂ नाही. जमिनीलगत वाहतुकीचा परिणाम जास्त आणि वीज प्रकल्पाचा कमी असू शकतो."),
    ("⚠️ CRITICAL: Input data is {m} — atmospheric column data (µmol/m²). This CANNOT be directly compared to CPCB NAAQS surface concentration thresholds. A surface-level downscaling or ground-station measurement is required for compliance assessment. Results below are indicative only and do NOT constitute a compliance determination.",
     "⚠️ महत्वपूर्ण: यह डेटा {m} है — पूरे वायुमंडल का कॉलम डेटा (µmol/m²)। इसकी CPCB NAAQS की ज़मीनी सीमाओं से सीधी तुलना नहीं हो सकती। अनुपालन के लिए ज़मीनी स्तर का नक्शा या स्टेशन की माप चाहिए। नीचे के परिणाम केवल संकेत हैं, अनुपालन का निर्णय नहीं।",
     "⚠️ महत्त्वाचे: हा डेटा {m} आहे — संपूर्ण वातावरणाचा कॉलम डेटा (µmol/m²). त्याची CPCB NAAQS च्या जमिनीलगतच्या मर्यादांशी थेट तुलना करता येत नाही. पालन तपासण्यासाठी जमिनीलगतचा नकाशा किंवा केंद्राचे मोजमाप हवे. खालील निकाल केवळ सूचक आहेत, पालनाचा निर्णय नाही."),
    ("Classification: {c} ({p})", "**वर्गीकरण: {c}** ({p})", "**वर्गीकरण: {c}** ({p})"),
    ("CPCB NAAQS 24-h ({l}): {s}", "CPCB NAAQS 24-घंटे ({l}): **{s}**", "CPCB NAAQS 24-तास ({l}): **{s}**"),
    ("WHO 24-h ({l}): {s}", "WHO 24-घंटे ({l}): **{s}**", "WHO 24-तास ({l}): **{s}**"),
    ("The map's average is {p}% {d} CPCB limit.", "मौजूदा स्तर CPCB सीमा से {p}% {d} है।", "सध्याची पातळी CPCB मर्यादेपेक्षा {p}% {d} आहे."),
    ("📡 Surface concentration measurement (ground station or downscaled raster) required before issuing any compliance determination.",
     "📡 अनुपालन का निर्णय देने से पहले ज़मीनी सांद्रता की माप (स्टेशन या बारीक नक्शा) ज़रूरी है।", "📡 पालनाचा निर्णय देण्यापूर्वी जमिनीलगतच्या सांद्रतेचे मोजमाप (केंद्र किंवा बारीक नकाशा) आवश्यक आहे."),
    ("🚨 Issue public health advisory for the affected area immediately.", "🚨 प्रभावित क्षेत्र के लिए तुरंत स्वास्थ्य सलाह जारी करें।", "🚨 बाधित क्षेत्रासाठी त्वरित आरोग्य सूचना जारी करा."),
    ("📋 Notify CPCB/SPCB regional office of sustained {p} exceedance.", "📋 लगातार {p} सीमा उल्लंघन की सूचना CPCB/SPCB के क्षेत्रीय कार्यालय को दें।",
     "📋 सततच्या {p} मर्यादा उल्लंघनाची माहिती CPCB/SPCB च्या प्रादेशिक कार्यालयाला द्या."),
    ("🚫 Consider temporary emission restrictions (construction, traffic diversions).", "🚫 उत्सर्जन पर अस्थायी रोक पर विचार करें (निर्माण, यातायात मोड़ना)।",
     "🚫 उत्सर्जनावर तात्पुरत्या निर्बंधांचा विचार करा (बांधकाम, वाहतूक वळवणे)."),
    ("🏥 Alert healthcare facilities for increased respiratory cases.", "🏥 साँस के मरीज़ बढ़ने की संभावना पर अस्पतालों को सतर्क करें।", "🏥 श्वसनाचे रुग्ण वाढण्याच्या शक्यतेबाबत रुग्णालयांना सतर्क करा."),
    ("🔍 Dispatch field inspection team to identified hotspot(s).", "🔍 पहचाने गए हॉटस्पॉट पर जाँच दल भेजें।", "🔍 ओळखलेल्या हॉटस्पॉटवर तपासणी पथक पाठवा."),
    ("📊 Cross-reference with industrial emission permits in the area ({p} sources).", "📊 क्षेत्र के औद्योगिक उत्सर्जन परमिट से मिलान करें ({p} स्रोत)।",
     "📊 क्षेत्रातील औद्योगिक उत्सर्जन परवान्यांशी पडताळणी करा ({p} स्रोत)."),
    ("⚡ Investigate unlisted emission sources — spike detected against baseline.", "⚡ सूची से बाहर के उत्सर्जन स्रोतों की जाँच करें — सामान्य से अचानक वृद्धि मिली।",
     "⚡ यादीबाहेरील उत्सर्जन स्रोतांची तपासणी करा — सामान्यपेक्षा अचानक वाढ आढळली."),
    ("⏰ Pre-position monitoring equipment before forecast exceedance window.", "⏰ सीमा पार होने के अनुमानित समय से पहले निगरानी उपकरण लगाएँ।",
     "⏰ मर्यादा ओलांडण्याच्या अंदाजित वेळेपूर्वी देखरेख उपकरणे बसवा."),
    ("✅ Continue routine monitoring. No immediate action required.", "✅ सामान्य निगरानी जारी रखें। तुरंत किसी कार्रवाई की ज़रूरत नहीं।", "✅ नेहमीची देखरेख सुरू ठेवा. त्वरित कारवाईची गरज नाही."),
    ("ℹ️ Ask for an analysis of a date to check the 24-hour CPCB and WHO limits.", "ℹ️ 24-घंटे की CPCB और WHO सीमाएँ जाँचने के लिए किसी तारीख का विश्लेषण माँगें।",
     "ℹ️ 24-तासांच्या CPCB आणि WHO मर्यादा तपासण्यासाठी एखाद्या तारखेचे विश्लेषण मागा."),
    ("📈 Trend is rising — increase monitoring frequency.", "📈 स्तर बढ़ रहा है — निगरानी बढ़ाएँ।", "📈 पातळी वाढत आहे — देखरेख वाढवा."),
    ("⚠️ No validated model is available for {p}. Predictions shown are not scientifically validated.", "⚠️ {p} के लिए कोई प्रमाणित मॉडल नहीं है। दिखाए गए अनुमान वैज्ञानिक रूप से प्रमाणित नहीं हैं।",
     "⚠️ {p} साठी प्रमाणित मॉडेल उपलब्ध नाही. दाखवलेले अंदाज वैज्ञानिकदृष्ट्या प्रमाणित नाहीत."),
    ("🔬 {p} model is experimental. Results should be treated as indicative only.", "🔬 {p} का मॉडल प्रायोगिक है। परिणामों को केवल संकेत मानें।", "🔬 {p} चे मॉडेल प्रायोगिक आहे. निकाल केवळ सूचक समजा."),
    # Drone
    ("🛩️ Drone flight suggested at {n} place(s)", "🛩️ {n} जगहों पर ड्रोन उड़ान का सुझाव", "🛩️ {n} ठिकाणी ड्रोन उड्डाणाची सूचना"),
    ("🛩️ No drone flight needed", "🛩️ ड्रोन उड़ान की ज़रूरत नहीं", "🛩️ ड्रोन उड्डाणाची गरज नाही"),
    ("🏭 What adds NO₂ here", "🏭 यहाँ NO₂ किससे बढ़ता है", "🏭 येथे NO₂ कशामुळे वाढतो"),
    ("The PDF below holds these shares and hotspots.", "नीचे की PDF में ये हिस्से और हॉटस्पॉट हैं।", "खालील PDF मध्ये हे वाटे आणि हॉटस्पॉट आहेत."),
    ("Drone flight suggested at {n} place(s)", "{n} जगहों पर ड्रोन उड़ान का सुझाव", "{n} ठिकाणी ड्रोन उड्डाणाची सूचना"),
    ("No drone flight needed", "ड्रोन उड़ान की ज़रूरत नहीं", "ड्रोन उड्डाणाची गरज नाही"),
    ("Places for a drone can only be searched in Mumbai, on a day with a stored map: 1 November to 31 December 2025 or 1 November to 20 December 2026. Name one of these days.",
     "ड्रोन के लिए जगहें केवल मुंबई में और उन दिनों के लिए खोजी जा सकती हैं जिनका नक्शा मौजूद है: 1 नवंबर से 31 दिसंबर 2025 या 1 नवंबर से 20 दिसंबर 2026। इनमें से कोई दिन बताएँ।",
     "ड्रोनसाठी ठिकाणे फक्त मुंबईत आणि नकाशा उपलब्ध असलेल्या दिवसांसाठी शोधता येतात: 1 नोव्हेंबर ते 31 डिसेंबर 2025 किंवा 1 नोव्हेंबर ते 20 डिसेंबर 2026. यापैकी एक दिवस सांगा."),
    ("The PDF below holds, for each place: the nearest measurement, sites to check, what a cut would change, a flight plan and the pre-flight checklist.",
     "नीचे की PDF में हर जगह के लिए है: सबसे नज़दीकी रीडिंग, जाँचने की जगहें, कटौती से क्या बदलेगा, उड़ान योजना और उड़ान से पहले की जाँच सूची।",
     "खालील PDF मध्ये प्रत्येक ठिकाणासाठी आहे: सर्वात जवळचे रीडिंग, तपासायची ठिकाणे, कपातीने काय बदलेल, उड्डाण योजना आणि उड्डाणपूर्व तपासणी यादी."),
    ("The PDF below only says that no flight was needed here. Ask \"where in Mumbai was a drone needed\" to search the whole city.",
     "नीचे की PDF में केवल यह है कि यहाँ उड़ान की ज़रूरत नहीं थी। पूरे शहर में खोजने के लिए पूछें: \"मुंबई में ड्रोन कहाँ चाहिए था\"।",
     "खालील PDF मध्ये फक्त एवढेच आहे की इथे उड्डाणाची गरज नव्हती. संपूर्ण शहरात शोधण्यासाठी विचारा: \"मुंबईत ड्रोन कुठे हवा होता\"."),
    ("On {t} a drone flight would have added most at {n} place(s) in {c}. Each is usually dirtier than its surroundings, was above the city's median that day, and had no CPCB reading within {k} km.",
     "{t} को {c} में {n} जगहों पर ड्रोन उड़ान सबसे उपयोगी होती। हर जगह आमतौर पर आसपास से ज़्यादा प्रदूषित रहती है, उस दिन शहर के मध्यमान से ऊपर थी, और {k} km के भीतर कोई CPCB रीडिंग नहीं थी।",
     "{t} रोजी {c} मध्ये {n} ठिकाणी ड्रोन उड्डाण सर्वात उपयोगी ठरले असते. प्रत्येक ठिकाण सहसा आजूबाजूपेक्षा जास्त प्रदूषित असते, त्या दिवशी शहराच्या मध्यकापेक्षा वर होते, आणि {k} km च्या आत CPCB नोंद नव्हती."),
    ("On {t} no place in {c} met all three conditions for a flight: usually dirtier than its surroundings, above the city's median that day in a clear satellite view, and no CPCB reading within {k} km.",
     "{t} को {c} में कोई जगह उड़ान की तीनों शर्तें पूरी नहीं करती थी: आमतौर पर आसपास से ज़्यादा प्रदूषित, उस दिन साफ़ उपग्रह दृश्य में शहर के मध्यमान से ऊपर, और {k} km के भीतर कोई CPCB रीडिंग नहीं।",
     "{t} रोजी {c} मधील कोणतेही ठिकाण उड्डाणाच्या तिन्ही अटी पूर्ण करत नव्हते: सहसा आजूबाजूपेक्षा जास्त प्रदूषित, त्या दिवशी स्वच्छ उपग्रह दृश्यात शहराच्या मध्यकापेक्षा वर, आणि {k} km च्या आत CPCB नोंद नाही."),
    ("{i}. Around {x} ({y}°N, {z}°E): {p}% above the city's median in the satellite view; dirtier than its surroundings on {a} of {d} clear days; nearest reading: {s}, {k} km away.",
     "{i}. {x} के आसपास ({y}°N, {z}°E): उपग्रह दृश्य में शहर के मध्यमान से {p}% ऊपर; {d} में से {a} साफ़ दिनों में आसपास से ज़्यादा प्रदूषित; सबसे नज़दीकी रीडिंग: {s}, {k} km दूर।",
     "{i}. {x} च्या आसपास ({y}°N, {z}°E): उपग्रह दृश्यात शहराच्या मध्यकापेक्षा {p}% वर; {d} पैकी {a} निरभ्र दिवशी आजूबाजूपेक्षा जास्त प्रदूषित; सर्वात जवळची नोंद: {s}, {k} km अंतरावर."),
    *[(f"Flight {{i}}: {en}{e2}{e3}", f"उड़ान {{i}}: {hi}{h2}{h3}", f"उड्डाण {{i}}: {mr}{m2}{m3}")
      for en, hi, mr in (
          ("{t} minutes, {b}% battery left with that day's wind ({w} m/s). ", "{t} मिनट, उस दिन की हवा ({w} m/s) में {b}% बैटरी बाकी। ",
           "{t} मिनिटे, त्या दिवशीच्या वाऱ्यात ({w} m/s) {b}% बॅटरी शिल्लक. "),
          ("that day's wind is not stored, so the battery is not checked. ", "उस दिन की हवा उपलब्ध नहीं, इसलिए बैटरी नहीं जाँची गई। ",
           "त्या दिवशीचा वारा उपलब्ध नाही, म्हणून बॅटरी तपासलेली नाही. "))
      for e2, h2, m2 in (("Launch from {l} km away. ", "{l} km दूर से उड़ान भरें। ", "{l} km अंतरावरून उड्डाण करा. "), ("", "", ""))
      for e3, h3, m3 in (("Airport rule: stay below {h} m.", "हवाई अड्डा नियम: {h} m से नीचे उड़ें।", "विमानतळ नियम: {h} m च्या खाली उडवा."),
                         ("An airport's edge is about {k} km away: air traffic control must allow it.", "हवाई अड्डे की सीमा लगभग {k} km दूर है: हवाई यातायात नियंत्रण की अनुमति चाहिए।",
                          "विमानतळाची हद्द सुमारे {k} km अंतरावर आहे: हवाई वाहतूक नियंत्रणाची परवानगी हवी."))],
    ("Left out although it also met the conditions, because it is a restricted site: {x}.", "शर्तें पूरी होने पर भी छोड़ा गया, क्योंकि यह प्रतिबंधित स्थल है: {x}।",
     "अटी पूर्ण होऊनही वगळले, कारण हे प्रतिबंधित ठिकाण आहे: {x}."),
    ("Above the 80 µg/m³ limit at CPCB stations that day: {x}. The level there is already measured, so look for the source on the ground.",
     "उस दिन CPCB स्टेशनों पर 80 µg/m³ की सीमा से ऊपर: {x}। वहाँ स्तर पहले से मापा गया है, इसलिए ज़मीन पर स्रोत खोजें।",
     "त्या दिवशी CPCB केंद्रांवर 80 µg/m³ मर्यादेपेक्षा वर: {x}. तिथली पातळी आधीच मोजलेली आहे, म्हणून जमिनीवर स्रोत शोधा."),
    ("The names are landmarks, not proven sources: one satellite cell is about 3.9 km wide, so a flight has to find the exact spot. Before flying, check the wind, the visibility and the no-fly zones on the Digital Sky map.",
     "ये नाम पहचान के लिए हैं, साबित स्रोत नहीं: उपग्रह का एक खाना लगभग 3.9 km चौड़ा है, इसलिए सही जगह उड़ान से ही मिलेगी। उड़ान से पहले हवा, दृश्यता और Digital Sky नक्शे पर उड़ान-निषिद्ध क्षेत्र जाँचें।",
     "ही नावे ओळखीसाठी आहेत, सिद्ध स्रोत नाहीत: उपग्रहाचा एक चौकोन सुमारे 3.9 km रुंद आहे, म्हणून नेमके ठिकाण उड्डाणातूनच कळेल. उड्डाणापूर्वी वारा, दृश्यमानता आणि Digital Sky नकाशावरील उड्डाण-निषिद्ध क्षेत्रे तपासा."),
    ("No area analysis in this request, so no inspection targets were looked for.", "इस अनुरोध में क्षेत्र का विश्लेषण नहीं था, इसलिए जाँच की जगहें नहीं खोजी गईं।",
     "या विनंतीत क्षेत्राचे विश्लेषण नव्हते, म्हणून तपासणीची ठिकाणे शोधली नाहीत."),
    ("No anomalies requiring physical inspection detected.", "मौके पर जाँच लायक कोई असामान्यता नहीं मिली।", "प्रत्यक्ष तपासणीची गरज असलेली असामान्यता आढळली नाही."),
    ("Drone deployment RECOMMENDED (GO). {f} flight plan(s) generated for {n} anomalous site(s). Wind {w} m/s (below 10 m/s limit), visibility suitable for VLOS.",
     "ड्रोन भेजने की **सलाह है** (GO)। {n} असामान्य जगहों के लिए {f} उड़ान योजनाएँ बनीं। हवा {w} m/s (10 m/s की सीमा से कम), दृश्यता VLOS के लिए ठीक है।",
     "ड्रोन पाठवण्याची **शिफारस आहे** (GO). {n} असामान्य ठिकाणांसाठी {f} उड्डाण योजना तयार झाल्या. वारा {w} m/s (10 m/s मर्यादेपेक्षा कमी), दृश्यमानता VLOS साठी योग्य."),
    ("Drone deployment RECOMMENDED (GO). {f} flight plan(s) generated for {n} anomalous site(s). Wind {w} m/s (below 10 m/s limit), visibility not measured, check it on site.",
     "ड्रोन भेजने की **सलाह है** (GO)। {n} असामान्य जगहों के लिए {f} उड़ान योजनाएँ बनीं। हवा {w} m/s (10 m/s की सीमा से कम)। दृश्यता मापी नहीं गई, मौके पर जाँचें।",
     "ड्रोन पाठवण्याची **शिफारस आहे** (GO). {n} असामान्य ठिकाणांसाठी {f} उड्डाण योजना तयार झाल्या. वारा {w} m/s (10 m/s मर्यादेपेक्षा कमी). दृश्यमानता मोजलेली नाही, जागेवर तपासा."),
    ("{n} CPCB stations measure {c}. A drone adds most around {p}: usually above its surroundings ({a} of {d} clear days), {k} km from the nearest station.",
     "{n} CPCB स्टेशन {c} में माप रहे हैं। ड्रोन {p} के आसपास सबसे उपयोगी है: यहाँ प्रदूषण अक्सर आसपास से ज़्यादा रहता है ({d} में से {a} साफ़ दिन) और सबसे नज़दीकी स्टेशन {k} km दूर है।",
     "{n} CPCB केंद्रे {c} मध्ये मोजत आहेत. ड्रोन {p} जवळ सर्वात उपयोगी: येथे प्रदूषण सहसा आजूबाजूपेक्षा जास्त असते ({d} पैकी {a} निरभ्र दिवस) आणि सर्वात जवळचे केंद्र {k} km अंतरावर आहे."),
    ("Flight check: wind {w} m/s (limit {l} m/s), {b}% battery left after landing, {t} minutes in the air.",
     "उड़ान जाँच: हवा {w} m/s (सीमा {l} m/s), उतरने के बाद {b}% बैटरी बाकी, {t} मिनट की उड़ान।",
     "उड्डाण तपासणी: वारा {w} m/s (मर्यादा {l} m/s), उतरल्यावर {b}% बॅटरी शिल्लक, {t} मिनिटांचे उड्डाण."),
    ("The wind could not be read, so wind and battery are not checked.", "हवा की जानकारी नहीं मिली, इसलिए हवा और बैटरी की जाँच नहीं हुई।",
     "वाऱ्याची माहिती मिळाली नाही, म्हणून वारा आणि बॅटरी तपासलेली नाही."),
    ("The ground station is {k} km away, too far for the battery: launch from {l} km away.", "ग्राउंड स्टेशन {k} km दूर है, बैटरी के लिए बहुत दूर: {l} km की दूरी से उड़ान भरें।",
     "ग्राउंड स्टेशन {k} km अंतरावर आहे, बॅटरीसाठी खूप दूर: {l} km अंतरावरून उड्डाण करा."),
    ("The nearest airport's edge is about {k} km away: stay below {h} m.", "सबसे नज़दीकी हवाई अड्डे की सीमा लगभग {k} km दूर है: {h} m से नीचे उड़ें।",
     "सर्वात जवळच्या विमानतळाची हद्द सुमारे {k} km अंतरावर आहे: {h} m च्या खाली उडवा."),
    ("The nearest airport's edge is about {k} km away: only the Central Government can allow drones there, so no flight is suggested.",
     "सबसे नज़दीकी हवाई अड्डे की सीमा लगभग {k} km दूर है: वहाँ केवल केंद्र सरकार ड्रोन की अनुमति दे सकती है, इसलिए उड़ान का सुझाव नहीं है।",
     "सर्वात जवळच्या विमानतळाची हद्द सुमारे {k} km अंतरावर आहे: तिथे फक्त केंद्र सरकार ड्रोनला परवानगी देऊ शकते, म्हणून उड्डाण सुचवलेले नाही."),
    ("The nearest airport's edge is about {k} km away: air traffic control must allow the flight.",
     "सबसे नज़दीकी हवाई अड्डे की सीमा लगभग {k} km दूर है: हवाई यातायात नियंत्रण की अनुमति चाहिए।",
     "सर्वात जवळच्या विमानतळाची हद्द सुमारे {k} km अंतरावर आहे: हवाई वाहतूक नियंत्रणाची परवानगी हवी."),
    ("City police can also ban drones for weeks at a time: ask them for the orders in force before any flight.",
     "शहर पुलिस भी कई हफ़्तों के लिए ड्रोन पर रोक लगा सकती है: किसी भी उड़ान से पहले उनसे लागू आदेश पूछें।",
     "शहर पोलीसही अनेक आठवड्यांसाठी ड्रोनवर बंदी घालू शकतात: कोणत्याही उड्डाणापूर्वी त्यांना लागू आदेश विचारा."),
    ("Flight {i} is close to a restricted site ({x}): the Digital Sky map may close this area too, so ask before planning it.",
     "उड़ान {i} एक प्रतिबंधित स्थल ({x}) के पास है: Digital Sky नक्शे पर यह इलाका भी बंद हो सकता है, इसलिए योजना से पहले पूछें।",
     "उड्डाण {i} एका प्रतिबंधित ठिकाणाजवळ ({x}) आहे: Digital Sky नकाशावर हा भागही बंद असू शकतो, म्हणून नियोजनापूर्वी विचारा."),
    ("On {t} no drone flight can be suggested in {c}: every place that met the conditions is closed to drones.",
     "{t} को {c} में किसी ड्रोन उड़ान का सुझाव नहीं दिया जा सकता: शर्तें पूरी करने वाली हर जगह ड्रोन के लिए बंद है।",
     "{t} रोजी {c} मध्ये ड्रोन उड्डाण सुचवता येत नाही: अटी पूर्ण करणारे प्रत्येक ठिकाण ड्रोनसाठी बंद आहे."),
    ("Left out although it also met the conditions, because a flight would come within {k} km of an airport, where only the Central Government can allow drones: {x}. Measure there from the ground.",
     "शर्तें पूरी होने पर भी छोड़ा गया, क्योंकि उड़ान हवाई अड्डे से {k} km के भीतर आती, जहाँ केवल केंद्र सरकार ड्रोन की अनुमति दे सकती है: {x}। वहाँ ज़मीन से मापें।",
     "अटी पूर्ण होऊनही वगळले, कारण उड्डाण विमानतळापासून {k} km च्या आत आले असते, जिथे फक्त केंद्र सरकार ड्रोनला परवानगी देऊ शकते: {x}. तिथे जमिनीवरून मोजा."),
    ("No flight suggested, because it would come within {k} km of an airport, where only the Central Government can allow drones: {x}. Measure there from the ground.",
     "उड़ान का सुझाव नहीं, क्योंकि वह हवाई अड्डे से {k} km के भीतर आती, जहाँ केवल केंद्र सरकार ड्रोन की अनुमति दे सकती है: {x}। वहाँ ज़मीन से मापें।",
     "उड्डाण सुचवलेले नाही, कारण ते विमानतळापासून {k} km च्या आत आले असते, जिथे फक्त केंद्र सरकार ड्रोनला परवानगी देऊ शकते: {x}. तिथे जमिनीवरून मोजा."),
    ("The PDF below explains why no flight can be suggested here.", "नीचे की PDF बताती है कि यहाँ उड़ान का सुझाव क्यों नहीं दिया जा सकता।", "इथे उड्डाण का सुचवता येत नाही हे खालील PDF सांगते."),
    ("Visibility is not measured: check it on site before take-off.", "दृश्यता मापी नहीं गई: उड़ान से पहले मौके पर जाँचें।", "दृश्यमानता मोजलेली नाही: उड्डाणापूर्वी जागेवर तपासा."),
    ("Drone deployment NOT RECOMMENDED (NO-GO): {r}. Resolve conditions before dispatch.", "ड्रोन भेजने की **सलाह नहीं है** (NO-GO): {r}। भेजने से पहले इन्हें ठीक करें।",
     "ड्रोन पाठवण्याची **शिफारस नाही** (NO-GO): {r}. पाठवण्यापूर्वी हे सोडवा."),
    ("No drone needed: a CPCB station is close enough to check.", "ड्रोन की ज़रूरत नहीं: जाँच के लिए CPCB स्टेशन पास में ही है।", "ड्रोनची गरज नाही: तपासणीसाठी CPCB केंद्र जवळच आहे."),
    ("{n}: {s} CPCB station is {k} km away, measured {r} µg/m³ that day (our map: {m}).", "{n}: {s} CPCB स्टेशन {k} km दूर है, उस दिन {r} µg/m³ मापा गया (हमारे नक्शे में {m})।",
     "{n}: {s} CPCB केंद्र {k} km अंतरावर आहे, त्या दिवशी {r} µg/m³ मोजले (आमच्या नकाशात {m})."),
    ("{n}: {s} CPCB station is {k} km away, check its reading first.", "{n}: {s} CPCB स्टेशन {k} km दूर है, पहले उसकी रीडिंग देखें।", "{n}: {s} CPCB केंद्र {k} km अंतरावर आहे, आधी त्याची नोंद पहा."),
    ("wind speed {v} m/s exceeds 10 m/s limit", "हवा की गति {v} m/s, 10 m/s की सीमा से ज़्यादा", "वाऱ्याचा वेग {v} m/s, 10 m/s मर्यादेपेक्षा जास्त"),
    # Report
    ("PDF regulatory report generated for {n}. Classification: {c}. Report includes hotspot analysis, CPCB/WHO compliance, forecast, anomaly investigation, drone pre-inspection plans, and recommendations.",
     "**{n}** की PDF रिपोर्ट तैयार है। वर्गीकरण: **{c}**। इसमें हॉटस्पॉट, CPCB/WHO अनुपालन, पूर्वानुमान, असामान्यताओं की जाँच, ड्रोन योजना और सुझाव शामिल हैं।",
     "**{n}** चा PDF अहवाल तयार आहे. वर्गीकरण: **{c}**. त्यात हॉटस्पॉट, CPCB/WHO पालन, अंदाज, असामान्यतांची तपासणी, ड्रोन योजना आणि शिफारसी आहेत."),
    ("⚠️ Automatic report generated due to {c} classification. PDF includes full regulatory documentation for {n}.",
     "⚠️ {c} वर्गीकरण के कारण **रिपोर्ट अपने-आप बनी**। PDF में {n} के पूरे नियामक दस्तावेज़ हैं।", "⚠️ {c} वर्गीकरणामुळे **अहवाल आपोआप तयार झाला**. PDF मध्ये {n} ची संपूर्ण नियामक कागदपत्रे आहेत."),
    # Follow-up questions
    ("To proceed with {i}, I still need: {l}. Could you provide those details?", "आगे बढ़ने के लिए ({i}) मुझे यह जानकारी चाहिए: {l}। क्या आप बता सकते हैं?",
     "पुढे जाण्यासाठी ({i}) मला ही माहिती हवी: {l}. तुम्ही सांगू शकाल का?"),
    ("Live forecasts are only available for Mumbai and Delhi. For other places I need a past date with a satellite map. Which date (YYYY-MM-DD) should I use?",
     "लाइव पूर्वानुमान केवल **मुंबई** और **दिल्ली** के लिए है। दूसरी जगहों के लिए मुझे उपग्रह नक्शे वाली कोई पुरानी तारीख चाहिए। कौन सी तारीख लूँ?",
     "थेट अंदाज फक्त **मुंबई** आणि **दिल्लीसाठी** आहे. इतर ठिकाणांसाठी मला उपग्रह नकाशा असलेली मागील तारीख हवी. कोणती तारीख वापरू?"),
]

# Words that fill a placeholder
TERMS: dict[str, tuple[str, str]] = {
    "above": ("ज़्यादा", "जास्त"), "below": ("कम", "कमी"), "reduction": ("कमी", "घट"), "increase": ("बढ़ोतरी", "वाढ"),
    "NORMAL": ("सामान्य", "सामान्य"), "ELEVATED": ("बढ़ा हुआ", "वाढलेले"), "CRITICAL": ("गंभीर", "गंभीर"), "HAZARDOUS": ("खतरनाक", "धोकादायक"),
    "ADVISORY": ("सलाह", "सूचना"), "INVESTIGATION": ("जाँच ज़रूरी", "तपासणी आवश्यक"),
    "EXCEEDED": ("सीमा पार", "मर्यादा ओलांडली"), "WITHIN LIMITS": ("सीमा के भीतर", "मर्यादेत"), "NOT CONFIRMED": ("पुष्टि नहीं", "खात्री नाही"), "NO STATION ABOVE": ("कोई स्टेशन सीमा से ऊपर नहीं", "एकही स्टेशन मर्यादेपेक्षा जास्त नाही"), "AT RISK": ("जोखिम में", "जोखमीत"),
    "NOT ASSESSED": ("जाँचा नहीं गया", "तपासले नाही"), "CANNOT_ASSESS (column data)": ("जाँच संभव नहीं (कॉलम डेटा)", "तपासणी शक्य नाही (कॉलम डेटा)"),
    "no 24-h standard": ("24-घंटे का मानक नहीं", "24-तासांचे मानक नाही"), "no 24-h guideline": ("24-घंटे का दिशानिर्देश नहीं", "24-तासांचे मार्गदर्शक मूल्य नाही"),
    "satellite_column": ("उपग्रह कॉलम", "उपग्रह कॉलम"),
    "pollution produced locally (higher than upwind air)": ("प्रदूषण यहीं बना (आने वाली हवा से ज़्यादा)", "प्रदूषण स्थानिक (येणाऱ्या हवेपेक्षा जास्त)"),
    "heavy traffic corridor": ("भारी यातायात वाला मार्ग", "जास्त वाहतुकीचा मार्ग"), "nearby power plant": ("पास का बिजलीघर", "जवळचे वीज केंद्र"),
    "dense urban activity": ("घनी शहरी गतिविधि", "दाट शहरी क्रियाकलाप"), "possible unlisted emission source": ("सूची से बाहर का संभावित स्रोत", "यादीबाहेरील संभाव्य स्रोत"),
    "stagnant wind trapping pollutants": ("ठहरी हवा में फँसे प्रदूषक", "स्थिर हवेत अडकलेले प्रदूषक"),
    "shallow boundary layer concentrating emissions": ("कम ऊँची वायु-परत में जमा उत्सर्जन", "कमी उंचीच्या हवेच्या थरात साचलेले उत्सर्जन"),
    "Feb 2025 to Dec 2026": ("फ़र 2025 से दिस 2026", "फेब्रु 2025 ते डिसें 2026"),
    "under investigation": ("जाँच जारी", "तपास सुरू"), "unlisted": ("सूची से बाहर का स्रोत", "यादीबाहेरील स्रोत"),
    "heavy haze reduces visibility below VLOS minimum": ("घनी धुंध से दृश्यता VLOS सीमा से कम", "दाट धुक्यामुळे दृश्यमानता VLOS मर्यादेपेक्षा कमी"),
    "one or more flights come within 8 km of an airport's edge: air traffic control must allow them": ("कुछ उड़ानें हवाई अड्डे से 8 km के भीतर हैं: हवाई यातायात नियंत्रण की अनुमति चाहिए", "काही उड्डाणे विमानतळापासून 8 km च्या आत आहेत: हवाई वाहतूक नियंत्रणाची परवानगी हवी"),
    "wind, battery or airspace could not be checked": ("हवा, बैटरी या हवाई क्षेत्र की जाँच नहीं हो सकी", "वारा, बॅटरी किंवा हवाई क्षेत्र तपासता आले नाही"),
    "insufficient battery for round trip at one or more targets": ("कुछ जगहों तक आने-जाने के लिए बैटरी कम", "काही ठिकाणी ये-जा करण्यासाठी बॅटरी अपुरी"),
    "bounding box (or city/region name)": ("शहर या क्षेत्र का नाम", "शहर किंवा क्षेत्राचे नाव"), "location or region name": ("जगह का नाम", "ठिकाणाचे नाव"),
    "observation date (YYYY-MM-DD)": ("तारीख (जैसे 23 नवंबर 2025)", "तारीख (उदा. 23 नोव्हेंबर 2025)"),
    "analysis": ("विश्लेषण", "विश्लेषण"), "forecast": ("पूर्वानुमान", "अंदाज"), "report": ("रिपोर्ट", "अहवाल"), "downscale": ("नक्शा", "नकाशा"), "hotspot": ("हॉटस्पॉट", "हॉटस्पॉट"),
    "Odd-Even / Clean Air Zone (-40% Traffic)": ("सम-विषम / स्वच्छ वायु क्षेत्र, यातायात -40%", "सम-विषम / स्वच्छ हवा क्षेत्र, वाहतूक -40%"),
    "Industrial Shutdown (-70% Industry, -40% Power)": ("उद्योग बंद, उद्योग -70%, बिजली -40%", "उद्योग बंद, उद्योग -70%, वीज -40%"),
    "Monsoon Washout (15 mm/h Rain, +30% Wind)": ("मानसून की बारिश, 15 mm/h, हवा +30%", "मान्सूनचा पाऊस, 15 mm/h, वारा +30%"),
    "Severe Winter Inversion Trap (BLH -50%, Stagnant)": ("सर्दियों में ठहरी हवा, वायु-परत -50%", "हिवाळ्यातील स्थिर हवा, हवेचा थर -50%"),
    **{key: (BAND["hi"][key], BAND["mr"][key]) for key in BAND["en"]},
    **{key: (SOURCE["hi"][key], SOURCE["mr"][key]) for key in SOURCE["en"]},
}
_DRIVERS = [(label[0].lower() + label[1:], (DRIVER["hi"][key], DRIVER["mr"][key])) for key, label in DRIVER["en"].items()]
_MONTHS = {
    "Jan": ("जन", "जाने"), "Feb": ("फ़र", "फेब्रु"), "Mar": ("मार्च", "मार्च"), "Apr": ("अप्रैल", "एप्रिल"), "May": ("मई", "मे"), "Jun": ("जून", "जून"),
    "Jul": ("जुल", "जुलै"), "Aug": ("अग", "ऑग"), "Sep": ("सित", "सप्टें"), "Oct": ("अक्टू", "ऑक्टो"), "Nov": ("नव", "नोव्हें"), "Dec": ("दिस", "डिसें"),
}


LINES += zip(*(street_readings.TEXT[language] for language in ("en", "hi", "mr")))


@lru_cache(maxsize=1)
def _patterns() -> list[tuple[re.Pattern, tuple[str, str]]]:
    return [(re.compile(re.sub(r"\\\{(\w)\\\}", r"(?P<\1>.+?)", re.escape(english))), (hi, mr)) for english, hi, mr in LINES]


def _part(text: str, i: int) -> str:
    """One filled placeholder: a known word, a sentence of its own, or a list of them; numbers and names stay."""
    if text in TERMS:
        return TERMS[text][i]
    for pattern, translated in _patterns():
        if match := pattern.fullmatch(text):
            return translated[i].format(**{k: _part(v, i) for k, v in match.groupdict().items()})
    for label, translated in _DRIVERS:  # these labels hold commas themselves
        text = text.replace(f"{label} (", f"{translated[i]} (")
    for separator in ("; ", ", "):
        if separator in text:
            return separator.join(_part(p, i) for p in text.split(separator))
    return re.sub(rf"(?<=\d )({'|'.join(_MONTHS)})\b", lambda m: _MONTHS[m[1]][i], text)


def translate(text: str, language: str) -> str:
    """``text`` line by line in Hindi ("hi") or Marathi ("mr"); any other language returns it unchanged."""
    if language not in _LANG or not text:
        return text
    lines = []
    for line in text.split("\n"):
        mark, body = re.match(r"((?:#+ |[-•] )?)(.*)", line).groups()
        plain = body.replace("**", "")
        done = _part(plain, _LANG[language])
        lines.append(mark + ((done if "**" in body or "**" not in done else done.replace("**", "")) if done != plain else body))
    return "\n".join(lines)


def translate_card(card: dict, language: str) -> dict:
    """The sentences of a mission card; its codes ("EXCEEDED") stay, as the page chooses colours and labels by them."""
    if language not in _LANG:
        return card
    card = {**card, **{k: translate(card[k], language) for k in ("headline", "summary", "executive_summary", "detailed_narrative",
                                                                 "decision_reason") if card.get(k)}}
    if card.get("recommended_actions"):
        card["recommended_actions"] = [translate(a, language) for a in card["recommended_actions"]]
    if card.get("top_contributors"):
        card["top_contributors"] = [{**c, "feature_label": DRIVER[language].get(c["feature"], c["feature_label"])} for c in card["top_contributors"]]
    if card.get("impact"):
        card["impact"] = {**card["impact"], "executive_summary": translate(card["impact"]["executive_summary"], language)}
        card["request"] = {**card["request"], "language": language}  # the card's sliders ask the simulator again
    return card
