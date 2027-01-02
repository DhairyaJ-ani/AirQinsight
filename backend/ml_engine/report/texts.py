"""Predefined report text in English, Hindi and Marathi.

The report is complete from these templates alone; the language model (optional) only rewrites the
executive summary, risk context and recommendations. Strings use ReportLab paragraph markup
(``NO<sub>2</sub>``). Numbers are always Western digits.
"""

from __future__ import annotations

import pandas as pd

LANGUAGES = {"en": "English", "hi": "Hindi", "mr": "Marathi"}
NO2 = "NO<sub>2</sub>"
UG = "µg/m³"

MONTHS = {
    "en": ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
           "November", "December"],
    "hi": ["जनवरी", "फ़रवरी", "मार्च", "अप्रैल", "मई", "जून", "जुलाई", "अगस्त", "सितंबर", "अक्टूबर", "नवंबर", "दिसंबर"],
    "mr": ["जानेवारी", "फेब्रुवारी", "मार्च", "एप्रिल", "मे", "जून", "जुलै", "ऑगस्ट", "सप्टेंबर", "ऑक्टोबर", "नोव्हेंबर",
           "डिसेंबर"],
}
COMPASS = {
    "en": ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"],
    "hi": ["उत्तर", "उत्तर-पूर्व", "पूर्व", "दक्षिण-पूर्व", "दक्षिण", "दक्षिण-पश्चिम", "पश्चिम", "उत्तर-पश्चिम"],
    "mr": ["उत्तर", "ईशान्य", "पूर्व", "आग्नेय", "दक्षिण", "नैऋत्य", "पश्चिम", "वायव्य"],
}

T = {
    "en": {
        "title": f"Air Quality Report — {NO2}",
        "subtitle": "Satellite-based ground-level nitrogen dioxide assessment",
        "area": "Area", "report_date": "Report date", "window": "Analysis window", "generated": "Generated",
        "status": "Status", "bbox": "Bounding box",
        "h_summary": "Executive Summary",
        "h_comparison": "Comparison with Air Quality Standards",
        "h_map": f"{NO2} Map and Hotspots",
        "h_exposure": "Population Exposure",
        "h_forecast": "Forecast Alerts (next 24 hours)",
        "h_trend": "Weather-Adjusted Trend",
        "h_risk": "Risk and Impact Context",
        "h_reco": "Recommendations and Alerts",
        "h_method": "Data, Method and Limitations",
        "kpi_mean": "Area average", "kpi_vs": "vs 24-h standard", "kpi_area": "Area above standard",
        "kpi_people": "People above standard",
        "metric": "Metric", "current": "Current", "standard": "Standard", "difference": "Difference",
        "row_mean": "Area average (report day)", "row_p95": "95th percentile (250 m cells)",
        "row_max": "Highest 250 m cell", "row_window": "Period average (vs annual standard)",
        "row_share_naaqs": f"Area above 80 {UG}", "row_share_who": f"Area above WHO guideline (25 {UG})",
        "band": "Band", "range": f"Range ({UG})", "share_area": "Share of area", "people": "People",
        "advice": "Health guidance",
        "hotspot": "#", "location": "Location", "value": f"{NO2} ({UG})", "sources": "Likely contributors",
        "horizon": "Time ahead", "fc_mean": f"Area average ({UG})", "fc_max": f"Highest cell ({UG})",
        "fc_share": "Area above standard",
        "above": "above", "below": "below",
        "map_caption": "Ground-level {no2} on {date}, coloured by SRS hazard band; numbers mark the main hotspots. "
                       "Highest cell: {max} {ug} near {near}.",
        "trend_legend": "Blue: observed daily area average · Green: weather-adjusted · Red: 80 {ug} standard",
        "no_population": "Population data is not available for this area.",
        "no_trend": "Too few days in the analysis window to separate weather from emission changes.",
        "narrative_ai": "Narrative sections: AI summary (Gemini). All numbers are computed by the model, not by the AI.",
        "narrative_template": "Narrative sections: standard template. All numbers are computed by the model.",
        "lang_fallback": "Hindi and Marathi reports need a Devanagari font on the server; this report is in English.",
        "h_column": "Satellite Measurement (Sentinel-5P tropospheric NO<sub>2</sub> column)",
        "col_obs": "Observed column, clear pixels (area mean)",
        "col_max": "Highest observed pixel",
        "col_filled": "Area mean after cloud gap-filling",
        "col_cloud": "Cloud-covered share of the area",
        "col_note": "The satellite measures the NO<sub>2</sub> column above the ground in mol/m² (1 mol/m² = 10<super>6</super> µmol/m²). The model converts it to ground-level concentrations in µg/m³, the unit of the CPCB and WHO limits used in the rest of this report.",
        "h_notice": "Data notice",
        "notice_cached": "New satellite data for {requested} could not be processed ({reason}). This report uses the "
                         "model's most recent map for this area, for {used}.",
        "notice_unavailable": "The model could not produce a map for this area on {requested} ({reason}), and no earlier "
                              "map of the area is stored. This document gives the reference standards and health "
                              "guidance; generate the report again later for measured values.",
        "h_standards": "Reference Standards",
        "no_forecast": "The forecast could not be computed for this day.",
        "no_map": "The map image could not be drawn for this day.",
        "page": "Page",
    },
    "hi": {
        "title": f"वायु गुणवत्ता रिपोर्ट — {NO2}",
        "subtitle": "उपग्रह-आधारित ज़मीनी स्तर नाइट्रोजन डाइऑक्साइड आकलन",
        "area": "क्षेत्र", "report_date": "रिपोर्ट की तिथि", "window": "विश्लेषण अवधि", "generated": "तैयार किया गया",
        "status": "स्थिति", "bbox": "सीमा (बाउंडिंग बॉक्स)",
        "h_summary": "कार्यकारी सारांश",
        "h_comparison": "वायु गुणवत्ता मानकों से तुलना",
        "h_map": f"{NO2} मानचित्र और हॉटस्पॉट",
        "h_exposure": "जनसंख्या पर प्रभाव",
        "h_forecast": "पूर्वानुमान चेतावनी (अगले 24 घंटे)",
        "h_trend": "मौसम-समायोजित रुझान",
        "h_risk": "जोखिम और प्रभाव",
        "h_reco": "सिफारिशें और चेतावनियाँ",
        "h_method": "डेटा, पद्धति और सीमाएँ",
        "kpi_mean": "क्षेत्र का औसत", "kpi_vs": "24-घंटे मानक की तुलना में", "kpi_area": "मानक से ऊपर क्षेत्र",
        "kpi_people": "मानक से ऊपर क्षेत्रों में लोग",
        "metric": "मापदंड", "current": "वर्तमान", "standard": "मानक", "difference": "अंतर",
        "row_mean": "क्षेत्र का औसत (रिपोर्ट दिवस)", "row_p95": "95वाँ प्रतिशतक (250 मी. सेल)",
        "row_max": "सर्वाधिक मान (250 मी. सेल)", "row_window": "अवधि का औसत (वार्षिक मानक से तुलना)",
        "row_share_naaqs": f"80 {UG} से ऊपर क्षेत्र", "row_share_who": f"WHO दिशानिर्देश (25 {UG}) से ऊपर क्षेत्र",
        "band": "श्रेणी", "range": f"सीमा ({UG})", "share_area": "क्षेत्र का हिस्सा", "people": "लोग",
        "advice": "स्वास्थ्य सलाह",
        "hotspot": "#", "location": "स्थान", "value": f"{NO2} ({UG})", "sources": "संभावित स्रोत",
        "horizon": "आगामी समय", "fc_mean": f"क्षेत्र औसत ({UG})", "fc_max": f"सर्वाधिक ({UG})",
        "fc_share": "मानक से ऊपर क्षेत्र",
        "above": "अधिक", "below": "कम",
        "map_caption": "{date} को ज़मीनी स्तर {no2}, SRS खतरा श्रेणी के अनुसार रंगों में; अंक मुख्य हॉटस्पॉट दर्शाते हैं। "
                       "सर्वाधिक मान: {max} {ug}, {near} के पास।",
        "trend_legend": "नीला: प्रतिदिन क्षेत्र का मापा गया औसत · हरा: मौसम-समायोजित · लाल: 80 {ug} मानक",
        "no_population": "इस क्षेत्र के लिए जनसंख्या डेटा उपलब्ध नहीं है।",
        "no_trend": "मौसम और उत्सर्जन के प्रभाव को अलग करने के लिए विश्लेषण अवधि में पर्याप्त दिन नहीं हैं।",
        "narrative_ai": "विवरण खंड: AI सारांश (Gemini)। सभी आँकड़े मॉडल द्वारा गणना किए गए हैं, AI द्वारा नहीं।",
        "narrative_template": "विवरण खंड: मानक टेम्पलेट। सभी आँकड़े मॉडल द्वारा गणना किए गए हैं।",
        "h_column": "उपग्रह मापन (Sentinel-5P क्षोभमंडलीय NO<sub>2</sub> कॉलम)",
        "col_obs": "मापा गया कॉलम, साफ़ पिक्सेल (क्षेत्र औसत)",
        "col_max": "सर्वाधिक मापा गया पिक्सेल",
        "col_filled": "बादल-अंतराल भरने के बाद क्षेत्र औसत",
        "col_cloud": "बादलों से ढका क्षेत्र",
        "col_note": "उपग्रह ज़मीन के ऊपर NO<sub>2</sub> कॉलम को mol/m² में मापता है (1 mol/m² = 10<super>6</super> µmol/m²)। मॉडल इसे ज़मीनी स्तर की सांद्रता µg/m³ में बदलता है, जो इस रिपोर्ट के बाकी हिस्से में प्रयुक्त CPCB और WHO सीमाओं की इकाई है।",
        "h_notice": "डेटा सूचना",
        "notice_cached": "{requested} का नया उपग्रह डेटा संसाधित नहीं हो सका ({reason})। यह रिपोर्ट इस क्षेत्र के लिए "
                         "मॉडल के सबसे हाल के मानचित्र ({used}) पर आधारित है।",
        "notice_unavailable": "मॉडल {requested} के लिए इस क्षेत्र का मानचित्र नहीं बना सका ({reason}), और इस क्षेत्र का कोई "
                              "पुराना मानचित्र संग्रहीत नहीं है। इस दस्तावेज़ में संदर्भ मानक और स्वास्थ्य मार्गदर्शन दिए गए हैं; "
                              "मापे गए मानों के लिए बाद में रिपोर्ट फिर से बनाएँ।",
        "h_standards": "संदर्भ मानक",
        "no_forecast": "इस दिन के लिए पूर्वानुमान की गणना नहीं हो सकी।",
        "no_map": "इस दिन का मानचित्र चित्र नहीं बन सका।",
        "lang_fallback": "",
        "page": "पृष्ठ",
    },
    "mr": {
        "title": f"हवा गुणवत्ता अहवाल — {NO2}",
        "subtitle": "उपग्रह-आधारित जमिनीलगत नायट्रोजन डायऑक्साइड मूल्यांकन",
        "area": "क्षेत्र", "report_date": "अहवालाची तारीख", "window": "विश्लेषण कालावधी", "generated": "तयार केले",
        "status": "स्थिती", "bbox": "सीमा (बाउंडिंग बॉक्स)",
        "h_summary": "कार्यकारी सारांश",
        "h_comparison": "हवा गुणवत्ता मानकांशी तुलना",
        "h_map": f"{NO2} नकाशा आणि हॉटस्पॉट",
        "h_exposure": "लोकसंख्येवरील परिणाम",
        "h_forecast": "अंदाज इशारे (पुढील 24 तास)",
        "h_trend": "हवामान-समायोजित कल",
        "h_risk": "धोका आणि परिणाम",
        "h_reco": "शिफारसी आणि इशारे",
        "h_method": "माहिती, पद्धत आणि मर्यादा",
        "kpi_mean": "क्षेत्राची सरासरी", "kpi_vs": "24-तास मानकाच्या तुलनेत", "kpi_area": "मानकापेक्षा जास्त क्षेत्र",
        "kpi_people": "मानकापेक्षा जास्त भागांतील लोक",
        "metric": "मापदंड", "current": "सध्याचे", "standard": "मानक", "difference": "फरक",
        "row_mean": "क्षेत्राची सरासरी (अहवाल दिवस)", "row_p95": "95 वे शतमक (250 मी. सेल)",
        "row_max": "सर्वाधिक मूल्य (250 मी. सेल)", "row_window": "कालावधीची सरासरी (वार्षिक मानकाशी तुलना)",
        "row_share_naaqs": f"80 {UG} पेक्षा जास्त क्षेत्र", "row_share_who": f"WHO मार्गदर्शक (25 {UG}) पेक्षा जास्त क्षेत्र",
        "band": "श्रेणी", "range": f"मर्यादा ({UG})", "share_area": "क्षेत्राचा हिस्सा", "people": "लोक",
        "advice": "आरोग्य सल्ला",
        "hotspot": "#", "location": "ठिकाण", "value": f"{NO2} ({UG})", "sources": "संभाव्य स्रोत",
        "horizon": "पुढील कालावधी", "fc_mean": f"क्षेत्र सरासरी ({UG})", "fc_max": f"सर्वाधिक ({UG})",
        "fc_share": "मानकापेक्षा जास्त क्षेत्र",
        "above": "जास्त", "below": "कमी",
        "map_caption": "{date} रोजी जमिनीलगत {no2}, SRS धोका श्रेणीनुसार रंगांत; अंक मुख्य हॉटस्पॉट दर्शवतात. "
                       "सर्वाधिक मूल्य: {max} {ug}, {near} जवळ.",
        "trend_legend": "निळा: दररोजची मोजलेली क्षेत्र सरासरी · हिरवा: हवामान-समायोजित · लाल: 80 {ug} मानक",
        "no_population": "या क्षेत्रासाठी लोकसंख्येची माहिती उपलब्ध नाही.",
        "no_trend": "हवामान आणि उत्सर्जनाचा परिणाम वेगळा करण्यासाठी विश्लेषण कालावधीत पुरेसे दिवस नाहीत.",
        "narrative_ai": "वर्णनात्मक विभाग: AI सारांश (Gemini). सर्व आकडे मॉडेलने मोजले आहेत, AI ने नाहीत.",
        "narrative_template": "वर्णनात्मक विभाग: मानक साचा. सर्व आकडे मॉडेलने मोजले आहेत.",
        "h_column": "उपग्रह मापन (Sentinel-5P तपांबरीय NO<sub>2</sub> स्तंभ)",
        "col_obs": "मोजलेला स्तंभ, स्वच्छ पिक्सेल (क्षेत्र सरासरी)",
        "col_max": "सर्वाधिक मोजलेला पिक्सेल",
        "col_filled": "ढग-अंतर भरल्यानंतर क्षेत्र सरासरी",
        "col_cloud": "ढगांनी झाकलेला क्षेत्राचा भाग",
        "col_note": "उपग्रह जमिनीवरील NO<sub>2</sub> स्तंभ mol/m² मध्ये मोजतो (1 mol/m² = 10<super>6</super> µmol/m²). मॉडेल त्याचे जमिनी पातळीवरील µg/m³ संहतीत रूपांतर करते, जे या अहवालात वापरलेल्या CPCB आणि WHO मर्यादांचे एकक आहे.",
        "h_notice": "डेटा सूचना",
        "notice_cached": "{requested} चा नवीन उपग्रह डेटा प्रक्रिया करता आला नाही ({reason}). हा अहवाल या क्षेत्रासाठी "
                         "मॉडेलच्या सर्वात अलीकडील नकाशावर ({used}) आधारित आहे.",
        "notice_unavailable": "मॉडेल {requested} साठी या क्षेत्राचा नकाशा तयार करू शकले नाही ({reason}), आणि या क्षेत्राचा "
                              "कोणताही जुना नकाशा साठवलेला नाही. या दस्तऐवजात संदर्भ मानके आणि आरोग्य मार्गदर्शन दिले आहे; "
                              "मोजलेल्या मूल्यांसाठी नंतर अहवाल पुन्हा तयार करा.",
        "h_standards": "संदर्भ मानके",
        "no_forecast": "या दिवसासाठी अंदाज मोजता आला नाही.",
        "no_map": "या दिवसाचा नकाशा काढता आला नाही.",
        "lang_fallback": "",
        "page": "पान",
    },
}

STATUS = {
    "en": {"normal": "Normal", "elevated": "Elevated (Warning)", "critical": "Critical", "critical_spike": "Critical Spike"},
    "hi": {"normal": "सामान्य", "elevated": "बढ़ा हुआ (चेतावनी)", "critical": "गंभीर", "critical_spike": "अत्यंत गंभीर उछाल"},
    "mr": {"normal": "सामान्य", "elevated": "वाढलेले (इशारा)", "critical": "गंभीर", "critical_spike": "अतिगंभीर वाढ"},
}
STATUS_DESC = {
    "en": {
        "normal": f"On the map, {NO2} is below the national 24-hour standard. The map alone cannot confirm that the air met it.",
        "elevated": f"{NO2} is above the Normal band, or exceeds the standard in parts of the area.",
        "critical": f"The area-average {NO2} exceeds the national 24-hour standard of 80 {UG}.",
        "critical_spike": f"The area-average {NO2} is in the Hazardous band (above 180 {UG}).",
    },
    "hi": {
        "normal": f"नक्शे पर {NO2} राष्ट्रीय 24-घंटे के मानक से नीचे है। केवल नक्शे से यह पक्का नहीं होता कि हवा मानक के भीतर थी।",
        "elevated": f"{NO2} सामान्य श्रेणी से ऊपर है, या क्षेत्र के कुछ हिस्सों में मानक से अधिक है।",
        "critical": f"क्षेत्र का औसत {NO2} राष्ट्रीय 24-घंटे के मानक 80 {UG} से अधिक है।",
        "critical_spike": f"क्षेत्र का औसत {NO2} खतरनाक श्रेणी (180 {UG} से अधिक) में है।",
    },
    "mr": {
        "normal": f"नकाशावर {NO2} राष्ट्रीय 24-तासांच्या मानकापेक्षा कमी आहे. फक्त नकाशावरून हवा मानकात होती याची खात्री होत नाही.",
        "elevated": f"{NO2} सामान्य श्रेणीपेक्षा जास्त आहे, किंवा क्षेत्राच्या काही भागांत मानकापेक्षा अधिक आहे.",
        "critical": f"क्षेत्राची सरासरी {NO2} राष्ट्रीय 24-तासांच्या 80 {UG} मानकापेक्षा जास्त आहे.",
        "critical_spike": f"क्षेत्राची सरासरी {NO2} धोकादायक श्रेणीत (180 {UG} पेक्षा जास्त) आहे.",
    },
}
BAND = {
    "en": {"normal": "Normal", "moderate": "Moderate", "unhealthy": "Unhealthy", "hazardous": "Hazardous"},
    "hi": {"normal": "सामान्य", "moderate": "मध्यम", "unhealthy": "अस्वास्थ्यकर", "hazardous": "खतरनाक"},
    "mr": {"normal": "सामान्य", "moderate": "मध्यम", "unhealthy": "आरोग्यास अपायकारक", "hazardous": "धोकादायक"},
}
BAND_ADVICE = {  # SRS section 3.3 guidance
    "en": {"normal": "Below the CPCB daily limit of 80 on the map, which can miss high readings; WHO's guideline is 25.", "moderate": "Acceptable; sensitive individuals should take caution.",
           "unhealthy": "Prolonged exposure causes respiratory discomfort.",
           "hazardous": "Trigger industrial and traffic reduction alerts."},
    "hi": {"normal": "नक्शे पर CPCB की दैनिक सीमा 80 से नीचे; नक्शा ऊँची रीडिंग चूक सकता है। WHO का दिशानिर्देश 25 है।", "moderate": "स्वीकार्य; संवेदनशील लोगों को सावधानी बरतनी चाहिए।",
           "unhealthy": "लंबे समय तक संपर्क में रहने से साँस लेने में तकलीफ़ होती है।",
           "hazardous": "औद्योगिक और यातायात कटौती की चेतावनी जारी करें।"},
    "mr": {"normal": "नकाशावर CPCB च्या दैनिक मर्यादेपेक्षा (80) कमी; नकाशा जास्त रीडिंग चुकवू शकतो. WHO ची मार्गदर्शक पातळी 25 आहे.", "moderate": "स्वीकारार्ह; संवेदनशील व्यक्तींनी काळजी घ्यावी.",
           "unhealthy": "दीर्घकाळ संपर्कामुळे श्वसनास त्रास होतो.",
           "hazardous": "औद्योगिक व वाहतूक कपात इशारे जारी करा."},
}
SOURCE = {
    "en": {"traffic": "major road traffic", "power_plant": "power plant / industrial combustion",
           "dense_urban": "dense urban and commercial activity", "background": "general urban background"},
    "hi": {"traffic": "प्रमुख सड़कों का यातायात", "power_plant": "बिजली संयंत्र / औद्योगिक दहन",
           "dense_urban": "घनी शहरी और व्यावसायिक गतिविधि", "background": "सामान्य शहरी पृष्ठभूमि"},
    "mr": {"traffic": "प्रमुख रस्त्यांवरील वाहतूक", "power_plant": "वीज प्रकल्प / औद्योगिक ज्वलन",
           "dense_urban": "दाट शहरी व व्यावसायिक क्रियाकलाप", "background": "सामान्य शहरी पार्श्वभूमी"},
}

# Drivers of the ground-level model (groups of its inputs, see ml_engine.xai.surface_shap)
DRIVER = {
    "en": {"satellite": "Satellite NO₂ signal", "roads": "Road density", "urban": "Buildings and night lights",
           "population": "Population density", "power_plants": "Power plants nearby", "wind": "Wind",
           "mixing": "Air mixing height", "weather": "Temperature, sun, rain, pressure", "calendar": "Day of the week",
           "terrain": "Terrain"},
    "hi": {"satellite": "उपग्रह का NO₂ संकेत", "roads": "सड़कों का घनत्व", "urban": "इमारतें और रात की रोशनी",
           "population": "जनसंख्या घनत्व", "power_plants": "पास के बिजली संयंत्र", "wind": "हवा",
           "mixing": "वायु मिश्रण की ऊँचाई", "weather": "तापमान, धूप, वर्षा, दाब", "calendar": "सप्ताह का दिन",
           "terrain": "भू-आकृति"},
    "mr": {"satellite": "उपग्रहाचा NO₂ संकेत", "roads": "रस्त्यांची घनता", "urban": "इमारती आणि रात्रीचे दिवे",
           "population": "लोकसंख्येची घनता", "power_plants": "जवळील वीज प्रकल्प", "wind": "वारा",
           "mixing": "हवेच्या मिश्रणाची उंची", "weather": "तापमान, ऊन, पाऊस, दाब", "calendar": "आठवड्याचा दिवस",
           "terrain": "भूरचना"},
}
DRIVER_TXT = {
    "en": {"h": "Why the Model Shows High Values Here", "up": "Raises the estimate (µg/m³)", "down": "Lowers the estimate (µg/m³)",
           "note": "SHAP values of the ground-level model for this date, relative to its average of {base} µg/m³. They show what "
                   "the model relied on; they are not measured emission shares. Values here are for the cell at the centre; the hotspot table shows the highest cell around it."},
    "hi": {"h": "मॉडल यहाँ अधिक मान क्यों दिखाता है", "up": "अनुमान बढ़ाते हैं (µg/m³)", "down": "अनुमान घटाते हैं (µg/m³)",
           "note": "इस तिथि के लिए भू-स्तर मॉडल के SHAP मान, उसके औसत {base} µg/m³ की तुलना में। ये बताते हैं कि मॉडल किन बातों पर "
                   "निर्भर रहा; ये उत्सर्जन के मापे गए हिस्से नहीं हैं। यहाँ मान बीच के सेल का है; हॉटस्पॉट तालिका में आसपास का सबसे ऊँचा सेल है।"},
    "mr": {"h": "मॉडेल येथे जास्त मूल्ये का दाखवते", "up": "अंदाज वाढवतात (µg/m³)", "down": "अंदाज कमी करतात (µg/m³)",
           "note": "या दिनांकासाठी भू-स्तर मॉडेलची SHAP मूल्ये, त्याच्या {base} µg/m³ सरासरीच्या तुलनेत. मॉडेल कशावर अवलंबून होते ते ही "
                   "मूल्ये दाखवतात; हे उत्सर्जनाचे मोजलेले वाटे नाहीत. येथील मूल्य मधल्या सेलचे आहे; हॉटस्पॉट तक्त्यात आसपासचा सर्वाधिक सेल आहे."},
}

SUMMARY = {
    "en": "On {date}, the average ground-level {no2} across {area} was {mean} {ug}, {pct}% {dir} the national "
          "24-hour standard of 80 {ug} (status: {status}). {share}% of the area exceeded the standard, and the "
          "highest 250 m cell reached {max} {ug} near {near}.",
    "hi": "{date} को {area} में ज़मीनी स्तर पर {no2} का औसत {mean} {ug} रहा, जो राष्ट्रीय 24-घंटे के मानक 80 {ug} से "
          "{pct}% {dir} है (स्थिति: {status})। क्षेत्र का {share}% हिस्सा मानक से ऊपर रहा, और सबसे अधिक मान {max} {ug} "
          "{near} के पास दर्ज हुआ।",
    "mr": "{date} रोजी {area} मध्ये जमिनीलगत {no2} ची सरासरी {mean} {ug} होती, जी राष्ट्रीय 24-तासांच्या 80 {ug} "
          "मानकापेक्षा {pct}% {dir} आहे (स्थिती: {status}). क्षेत्राचा {share}% भाग मानकापेक्षा जास्त होता, आणि सर्वाधिक "
          "मूल्य {max} {ug} {near} जवळ नोंदवले गेले.",
}
POPULATION = {
    "en": {"some": "About {people} people ({share}% of residents) live where {no2} exceeds the standard; the "
                   "population-weighted average is {pw} {ug}.",
           "none": "No residents live in cells above the standard; the population-weighted average is {pw} {ug}."},
    "hi": {"some": "लगभग {people} लोग (निवासियों का {share}%) ऐसे क्षेत्रों में रहते हैं जहाँ {no2} मानक से अधिक है; "
                   "जनसंख्या-भारित औसत {pw} {ug} है।",
           "none": "मानक से अधिक {no2} वाले क्षेत्रों में कोई आबादी नहीं है; जनसंख्या-भारित औसत {pw} {ug} है।"},
    "mr": {"some": "सुमारे {people} लोक (रहिवाशांपैकी {share}%) अशा भागांत राहतात जिथे {no2} मानकापेक्षा जास्त आहे; "
                   "लोकसंख्या-भारित सरासरी {pw} {ug} आहे.",
           "none": "मानकापेक्षा जास्त {no2} असलेल्या भागांत कोणतीही लोकसंख्या नाही; लोकसंख्या-भारित सरासरी {pw} {ug} आहे."},
}
TREND = {
    "en": {"rising": "After removing the effect of weather, {no2} has been rising by about {slope} {ug} per week over "
                     "the last {n} days, which points to increasing emissions.",
           "falling": "After removing the effect of weather, {no2} has been falling by about {slope} {ug} per week "
                      "over the last {n} days, which points to decreasing emissions.",
           "stable": "After removing the effect of weather, {no2} shows no clear trend over the last {n} days.",
           "raised": "Weather on the report day (mixing height, wind) raised {no2} by about {x} {ug} compared with a "
                     "typical day in this period.",
           "lowered": "Weather on the report day (mixing height, wind) lowered {no2} by about {x} {ug} compared with "
                      "a typical day in this period.",
           "neutral": "Weather on the report day had little effect on {no2}.",
           "r2": "Weather explains about {r2}% of the day-to-day variation.",
           "r2_low": "In this period, day-to-day changes are not explained by the weather variables."},
    "hi": {"rising": "मौसम के प्रभाव को हटाने के बाद, पिछले {n} दिनों में {no2} लगभग {slope} {ug} प्रति सप्ताह बढ़ रहा है, "
                     "जो उत्सर्जन में वृद्धि का संकेत है।",
           "falling": "मौसम के प्रभाव को हटाने के बाद, पिछले {n} दिनों में {no2} लगभग {slope} {ug} प्रति सप्ताह घट रहा है, "
                      "जो उत्सर्जन में कमी का संकेत है।",
           "stable": "मौसम के प्रभाव को हटाने के बाद, पिछले {n} दिनों में {no2} में कोई स्पष्ट रुझान नहीं दिखता।",
           "raised": "रिपोर्ट के दिन के मौसम (मिश्रण ऊँचाई, हवा) ने इस अवधि के सामान्य दिन की तुलना में {no2} को लगभग "
                     "{x} {ug} बढ़ाया।",
           "lowered": "रिपोर्ट के दिन के मौसम (मिश्रण ऊँचाई, हवा) ने इस अवधि के सामान्य दिन की तुलना में {no2} को लगभग "
                      "{x} {ug} कम किया।",
           "neutral": "रिपोर्ट के दिन मौसम का {no2} पर बहुत कम प्रभाव रहा।",
           "r2": "दैनिक उतार-चढ़ाव का लगभग {r2}% हिस्सा मौसम से समझाया जा सकता है।",
           "r2_low": "इस अवधि में दैनिक उतार-चढ़ाव को मौसम के कारकों से नहीं समझाया जा सकता।"},
    "mr": {"rising": "हवामानाचा परिणाम वगळल्यानंतर, मागील {n} दिवसांत {no2} दर आठवड्याला सुमारे {slope} {ug} ने वाढत आहे, "
                     "जे उत्सर्जनातील वाढ दर्शवते.",
           "falling": "हवामानाचा परिणाम वगळल्यानंतर, मागील {n} दिवसांत {no2} दर आठवड्याला सुमारे {slope} {ug} ने कमी होत "
                      "आहे, जे उत्सर्जनातील घट दर्शवते.",
           "stable": "हवामानाचा परिणाम वगळल्यानंतर, मागील {n} दिवसांत {no2} मध्ये कोणताही स्पष्ट कल दिसत नाही.",
           "raised": "अहवाल दिवसाच्या हवामानामुळे (मिश्रण उंची, वारा) या कालावधीतील सामान्य दिवसाच्या तुलनेत {no2} सुमारे "
                     "{x} {ug} ने वाढले.",
           "lowered": "अहवाल दिवसाच्या हवामानामुळे (मिश्रण उंची, वारा) या कालावधीतील सामान्य दिवसाच्या तुलनेत {no2} सुमारे "
                      "{x} {ug} ने कमी झाले.",
           "neutral": "अहवाल दिवशी हवामानाचा {no2} वर फारसा परिणाम झाला नाही.",
           "r2": "दैनंदिन चढ-उताराचा सुमारे {r2}% भाग हवामानामुळे स्पष्ट होतो.",
           "r2_low": "या कालावधीत दैनंदिन चढ-उतार हवामान घटकांमुळे स्पष्ट होत नाहीत."},
}
FORECAST = {
    "en": {"no_exceedance": "The map's forecast stays below the 80 {ug} standard for the next 24 hours; it can miss peaks at single stations.",
           "exceedance_expected": "Alert: {no2} is expected to exceed 80 {ug} over {share}% of the area within {h} hours.",
           "persisting": "Alert: the exceedance is expected to persist through the next 24 hours ({share}% of the area "
                         "at +24 h).",
           "localized_peak": "Localized peaks above 80 {ug} are possible within {h} hours near {place}.",
           "improving": "Conditions are expected to improve: the area above the standard falls to {share}% by +24 h.",
           "wind": "Wind: {speed} m/s from the {dir}. The forecast assumes today's wind persists and is indicative."},
    "hi": {"no_exceedance": "नक्शे का पूर्वानुमान अगले 24 घंटों में 80 {ug} मानक से नीचे है; किसी एक स्टेशन की ऊँची रीडिंग इससे छूट सकती है।",
           "exceedance_expected": "चेतावनी: {h} घंटों के भीतर क्षेत्र के {share}% हिस्से में {no2} के 80 {ug} से अधिक होने "
                                  "की संभावना है।",
           "persisting": "चेतावनी: मानक से अधिकता अगले 24 घंटों तक बनी रहने की संभावना है (+24 घंटे पर क्षेत्र का "
                         "{share}%)।",
           "localized_peak": "{h} घंटों के भीतर {place} के पास 80 {ug} से ऊपर स्थानीय उच्च स्तर संभव हैं।",
           "improving": "स्थिति में सुधार की संभावना है: +24 घंटे तक मानक से ऊपर का क्षेत्र घटकर {share}% रह जाएगा।",
           "wind": "हवा: {dir} दिशा से {speed} मी./से.। यह पूर्वानुमान मानता है कि आज की हवा बनी रहेगी, और यह संकेतात्मक है।"},
    "mr": {"no_exceedance": "नकाशाचा अंदाज पुढील 24 तासांत 80 {ug} मानकाखाली आहे; एखाद्या स्टेशनची जास्त रीडिंग त्यातून सुटू शकते.",
           "exceedance_expected": "इशारा: {h} तासांच्या आत क्षेत्राच्या {share}% भागात {no2} 80 {ug} पेक्षा जास्त होण्याची "
                                  "शक्यता आहे.",
           "persisting": "इशारा: मानकापेक्षा जास्त पातळी पुढील 24 तास कायम राहण्याची शक्यता आहे (+24 तासांवर क्षेत्राचा "
                         "{share}%).",
           "localized_peak": "{h} तासांच्या आत {place} जवळ 80 {ug} पेक्षा जास्त स्थानिक उच्च पातळी शक्य आहे.",
           "improving": "परिस्थिती सुधारण्याची शक्यता आहे: +24 तासांपर्यंत मानकापेक्षा जास्त क्षेत्र {share}% पर्यंत कमी होईल.",
           "wind": "वारा: {dir} दिशेकडून {speed} मी./से. हा अंदाज आजचा वारा कायम राहील असे गृहीत धरतो, आणि तो सूचक आहे."},
}
RISK = {
    "en": "{advice} Children, older adults and people with asthma or heart disease are the most sensitive to {no2}. "
          "The main hotspots coincide with {sources}, which suggests these are the leading contributors in this area.",
    "hi": "{advice} बच्चे, बुज़ुर्ग और अस्थमा या हृदय रोग से पीड़ित लोग {no2} के प्रति सबसे अधिक संवेदनशील होते हैं। मुख्य "
          "हॉटस्पॉट {sources} के साथ मेल खाते हैं, जिससे संकेत मिलता है कि इस क्षेत्र में यही प्रमुख स्रोत हैं।",
    "mr": "{advice} लहान मुले, ज्येष्ठ नागरिक आणि दमा किंवा हृदयविकार असलेले लोक {no2} साठी सर्वाधिक संवेदनशील असतात. मुख्य "
          "हॉटस्पॉट {sources} यांच्याशी जुळतात, यावरून या क्षेत्रातील हेच प्रमुख स्रोत असल्याचे दिसते.",
}
RECOMMENDATIONS = {
    "en": {
        "normal": ["Check a CPCB station or measure on site before calling the area safe.",
                   "Use this period as a baseline for comparing future changes.",
                   "Keep traffic and industrial emission controls in place."],
        "elevated": ["Advise sensitive groups to limit prolonged outdoor exertion near busy roads.",
                     "Increase monitoring at the listed hotspots.",
                     "Enforce anti-idling rules and smooth traffic flow on congested corridors.",
                     "Check industrial units near the hotspots for compliance with emission norms."],
        "critical": ["Issue a public health advisory for the affected wards.",
                     "Restrict heavy-vehicle movement on hotspot corridors during peak hours.",
                     "Order inspections of large combustion sources near the hotspots.",
                     "Advise schools and hospitals in affected areas to reduce outdoor activity.",
                     "Review the situation daily until levels fall below the standard."],
        "critical_spike": ["Trigger emergency traffic and industrial reduction measures (SRS Hazardous band).",
                           "Issue an immediate health alert; advise everyone to avoid outdoor exertion.",
                           "Suspend non-essential construction and heavy-vehicle entry in affected zones.",
                           "Coordinate with the pollution control board for on-site inspections today."],
        "forecast": "Prepare advisories now: an exceedance is forecast within {h} hours.",
    },
    "hi": {
        "normal": ["इलाके को सुरक्षित कहने से पहले CPCB स्टेशन देखें या मौके पर मापें।",
                   "भविष्य के बदलावों की तुलना के लिए इस अवधि को आधार के रूप में उपयोग करें।",
                   "यातायात और औद्योगिक उत्सर्जन नियंत्रण लागू रखें।"],
        "elevated": ["संवेदनशील समूहों को व्यस्त सड़कों के पास लंबे समय तक बाहर परिश्रम सीमित करने की सलाह दें।",
                     "सूचीबद्ध हॉटस्पॉट पर निगरानी बढ़ाएँ।",
                     "भीड़भाड़ वाले मार्गों पर एंटी-आइडलिंग नियम लागू करें और यातायात सुचारू रखें।",
                     "हॉटस्पॉट के पास औद्योगिक इकाइयों द्वारा उत्सर्जन मानकों के अनुपालन की जाँच करें।"],
        "critical": ["प्रभावित वार्डों के लिए जन स्वास्थ्य परामर्श जारी करें।",
                     "व्यस्त समय में हॉटस्पॉट मार्गों पर भारी वाहनों की आवाजाही सीमित करें।",
                     "हॉटस्पॉट के पास बड़े दहन स्रोतों के निरीक्षण के आदेश दें।",
                     "प्रभावित क्षेत्रों के स्कूलों और अस्पतालों को बाहरी गतिविधियाँ कम करने की सलाह दें।",
                     "स्तर मानक से नीचे आने तक प्रतिदिन स्थिति की समीक्षा करें।"],
        "critical_spike": ["आपातकालीन यातायात और औद्योगिक कटौती उपाय लागू करें (SRS खतरनाक श्रेणी)।",
                           "तत्काल स्वास्थ्य चेतावनी जारी करें; सभी को बाहरी परिश्रम से बचने की सलाह दें।",
                           "प्रभावित क्षेत्रों में गैर-आवश्यक निर्माण और भारी वाहनों का प्रवेश रोकें।",
                           "आज ही स्थल निरीक्षण के लिए प्रदूषण नियंत्रण बोर्ड से समन्वय करें।"],
        "forecast": "अभी से परामर्श तैयार रखें: {h} घंटों के भीतर मानक से अधिकता का पूर्वानुमान है।",
    },
    "mr": {
        "normal": ["भाग सुरक्षित म्हणण्यापूर्वी CPCB केंद्र पहा किंवा प्रत्यक्ष मोजा.",
                   "भविष्यातील बदलांची तुलना करण्यासाठी हा कालावधी आधाररेषा म्हणून वापरा.",
                   "वाहतूक व औद्योगिक उत्सर्जन नियंत्रणे लागू ठेवा."],
        "elevated": ["संवेदनशील गटांना गर्दीच्या रस्त्यांजवळ दीर्घकाळ बाहेर श्रम टाळण्याचा सल्ला द्या.",
                     "सूचीतील हॉटस्पॉटवर देखरेख वाढवा.",
                     "गर्दीच्या मार्गांवर अँटी-आयडलिंग नियम लागू करा आणि वाहतूक सुरळीत ठेवा.",
                     "हॉटस्पॉटजवळील औद्योगिक युनिट्स उत्सर्जन मानकांचे पालन करतात का ते तपासा."],
        "critical": ["बाधित प्रभागांसाठी सार्वजनिक आरोग्य सूचना जारी करा.",
                     "गर्दीच्या वेळेत हॉटस्पॉट मार्गांवर अवजड वाहनांची वाहतूक मर्यादित करा.",
                     "हॉटस्पॉटजवळील मोठ्या ज्वलन स्रोतांच्या तपासणीचे आदेश द्या.",
                     "बाधित भागांतील शाळा व रुग्णालयांना बाहेरील क्रियाकलाप कमी करण्याचा सल्ला द्या.",
                     "पातळी मानकाखाली येईपर्यंत दररोज परिस्थितीचा आढावा घ्या."],
        "critical_spike": ["आपत्कालीन वाहतूक व औद्योगिक कपात उपाय लागू करा (SRS धोकादायक श्रेणी).",
                           "तत्काळ आरोग्य इशारा जारी करा; सर्वांना बाहेरील श्रम टाळण्याचा सल्ला द्या.",
                           "बाधित भागांत अनावश्यक बांधकाम व अवजड वाहनांचा प्रवेश थांबवा.",
                           "आजच स्थळ तपासणीसाठी प्रदूषण नियंत्रण मंडळाशी समन्वय साधा."],
        "forecast": "आत्ताच सूचना तयार ठेवा: {h} तासांच्या आत मानक ओलांडले जाण्याचा अंदाज आहे.",
    },
}
METHOD = {
    "en": "Maps are produced by the {no2} ML engine from Sentinel-5P satellite data (cloud gaps filled by space-time "
          "kriging, downscaled to about {res} m with {downscaler}) and converted to ground-level concentrations by a model "
          "trained on 212 CPCB stations in 115 cities. On cities it never saw, this model explains about {r2}% of the "
          "variation, with a typical error of ±{rmse} {ug} for a single day at a single location. Use the values for "
          "patterns, hotspots and trends rather than as exact measurements, and confirm critical findings with ground "
          "monitoring. Standards: CPCB NAAQS {no2} 24-hour 80 {ug}, annual 40 {ug}; WHO 2021 24-hour guideline 25 {ug}. "
          "Population: GHSL. Forecast: advection–diffusion model with the day's ERA5 wind.",
    "hi": "मानचित्र {no2} ML इंजन द्वारा Sentinel-5P उपग्रह डेटा से बनाए गए हैं (बादलों से खाली हिस्से space-time kriging से भरे गए, "
          "{downscaler} से लगभग {res} मी. तक सूक्ष्म किए गए) और 115 शहरों के 212 CPCB स्टेशनों पर प्रशिक्षित मॉडल द्वारा ज़मीनी "
          "स्तर की सांद्रता में बदले गए। जिन शहरों को मॉडल ने कभी नहीं देखा, वहाँ यह लगभग {r2}% उतार-चढ़ाव समझाता है, और किसी "
          "एक स्थान पर एक दिन के लिए सामान्य त्रुटि ±{rmse} {ug} है। मानों का उपयोग सटीक माप के बजाय पैटर्न, हॉटस्पॉट और "
          "रुझानों के लिए करें, और गंभीर निष्कर्षों की पुष्टि ज़मीनी निगरानी से करें। मानक: CPCB NAAQS {no2} 24-घंटे 80 {ug}, "
          "वार्षिक 40 {ug}; WHO 2021 24-घंटे दिशानिर्देश 25 {ug}। जनसंख्या: GHSL। पूर्वानुमान: उस दिन की ERA5 हवा के साथ "
          "एडवेक्शन–डिफ्यूज़न मॉडल।",
    "mr": "नकाशे {no2} ML इंजिनद्वारे Sentinel-5P उपग्रह माहितीवरून तयार केले आहेत (ढगांमुळे रिकामे भाग space-time kriging ने "
          "भरले, {downscaler} ने सुमारे {res} मी. पर्यंत सूक्ष्म केले) आणि 115 शहरांतील 212 CPCB स्थानकांवर प्रशिक्षित मॉडेलद्वारे "
          "जमिनीलगतच्या सांद्रतेत रूपांतरित केले आहेत. मॉडेलने कधीही न पाहिलेल्या शहरांमध्ये ते सुमारे {r2}% चढ-उतार स्पष्ट "
          "करते, आणि एका ठिकाणी एका दिवसासाठी सामान्य त्रुटी ±{rmse} {ug} आहे. मूल्यांचा वापर अचूक मोजमापाऐवजी नमुने, "
          "हॉटस्पॉट आणि कल यांसाठी करा, आणि गंभीर निष्कर्षांची खात्री जमिनीवरील देखरेखीने करा. मानके: CPCB NAAQS {no2} "
          "24-तास 80 {ug}, वार्षिक 40 {ug}; WHO 2021 24-तास मार्गदर्शक 25 {ug}. लोकसंख्या: GHSL. अंदाज: त्या दिवसाच्या ERA5 "
          "नोंदींसह वाऱ्यासोबत वाहणे आणि पसरणे दाखवणारे मॉडेल.",
}


ANOMALY = {
    "en": {
        "h": "Unusual Activity and Likely Causes",
        "intro": "Places that break the CPCB limit or rise far above their own recent levels on this day, checked against the wind: NO<sub>2</sub> that is much higher than the air arriving from upwind is being produced locally.",
        "none": "The map shows no place above the 80 {ug} limit or far above its own previous days. The map can miss high readings: CPCB stations decide, see the first page.",
        "col_place": "Location", "col_value": "Today ({ug})", "col_base": "Usual (7 days)", "col_up": "Upwind air",
        "col_flag": "Flags",
        "exceedance": "Above CPCB limit", "spike": "Unusual spike", "local_source": "Local source (against the flow)",
        "line": "{place}: {value} {ug}{what}. Likely cause: {reasons}.",
        "what_exceed": ", above the CPCB 24-hour limit of 80 {ug}",
        "what_spike": ", against {base} {ug} on its previous days (+{pct}%)",
        "what_local": ", and far above the air arriving from upwind ({up} {ug}), so the extra NO<sub>2</sub> is produced here rather than blown in",
        "traffic": "heavy road traffic",
        "power_plant": "a power plant or industrial combustion",
        "dense_urban": "dense commercial and residential activity",
        "unlisted": "no mapped road, plant or dense-activity source here - possibly an unlisted source such as open burning, construction, diesel generators or industrial activity (worth an on-site check)",
        "stagnant": "stagnant wind trapping emissions",
        "low_mixing": "a shallow mixing layer keeping NO<sub>2</sub> near the ground",
        "and": " and ",
    },
    "hi": {
        "h": "असामान्य गतिविधि और संभावित कारण",
        "intro": "वे स्थान जो इस दिन CPCB सीमा को पार करते हैं या अपने हाल के स्तर से बहुत ऊपर उठते हैं, हवा की दिशा के साथ जाँचे गए: जो NO<sub>2</sub> ऊपरी हवा (upwind) से आने वाली हवा से बहुत अधिक है, वह स्थानीय रूप से बन रहा है।",
        "none": "नक्शे पर कोई भी स्थान 80 {ug} की सीमा या अपने पिछले दिनों के स्तर से बहुत ऊपर नहीं है। नक्शा ऊँची रीडिंग चूक सकता है: फ़ैसला CPCB स्टेशन करते हैं, पहला पन्ना देखें।",
        "col_place": "स्थान", "col_value": "आज ({ug})", "col_base": "सामान्य (7 दिन)", "col_up": "ऊपरी हवा",
        "col_flag": "संकेत",
        "exceedance": "CPCB सीमा से ऊपर", "spike": "असामान्य उछाल", "local_source": "स्थानीय स्रोत (हवा के विपरीत)",
        "line": "{place}: {value} {ug}{what}। संभावित कारण: {reasons}।",
        "what_exceed": ", जो 80 {ug} की CPCB 24-घंटे सीमा से अधिक है",
        "what_spike": ", जबकि पिछले दिनों में यह {base} {ug} था (+{pct}%)",
        "what_local": ", और ऊपरी हवा से आने वाली हवा ({up} {ug}) से बहुत अधिक, इसलिए अतिरिक्त NO<sub>2</sub> यहीं बन रहा है, बाहर से नहीं आ रहा",
        "traffic": "भारी सड़क यातायात",
        "power_plant": "बिजली संयंत्र या औद्योगिक दहन",
        "dense_urban": "घनी व्यावसायिक और आवासीय गतिविधि",
        "unlisted": "यहाँ कोई मानचित्रित सड़क, संयंत्र या घनी गतिविधि का स्रोत नहीं है - संभवतः कोई असूचीबद्ध स्रोत जैसे खुले में जलाना, निर्माण कार्य, डीज़ल जनरेटर या औद्योगिक गतिविधि (स्थल पर जाँच योग्य)",
        "stagnant": "स्थिर हवा जो उत्सर्जन को रोके रखती है",
        "low_mixing": "उथली मिश्रण परत जो NO<sub>2</sub> को ज़मीन के पास रोके रखती है",
        "and": " और ",
    },
    "mr": {
        "h": "असामान्य हालचाली आणि संभाव्य कारणे",
        "intro": "या दिवशी CPCB मर्यादा ओलांडणारी किंवा स्वतःच्या अलीकडील पातळीपेक्षा खूप वाढलेली ठिकाणे, वाऱ्याच्या दिशेसह तपासलेली: वाऱ्याच्या वरच्या बाजूने (upwind) येणाऱ्या हवेपेक्षा खूप जास्त असलेले NO<sub>2</sub> स्थानिकरित्या निर्माण होत आहे.",
        "none": "नकाशावर कोणतेही ठिकाण 80 {ug} मर्यादेच्या किंवा स्वतःच्या मागील दिवसांच्या पातळीच्या खूप वर नाही. नकाशा जास्त रीडिंग चुकवू शकतो: निर्णय CPCB स्टेशन देतात, पहिले पान पहा.",
        "col_place": "ठिकाण", "col_value": "आज ({ug})", "col_base": "नेहमीचे (7 दिवस)", "col_up": "वरची हवा",
        "col_flag": "संकेत",
        "exceedance": "CPCB मर्यादेपेक्षा जास्त", "spike": "असामान्य वाढ", "local_source": "स्थानिक स्रोत (वाऱ्याच्या विरुद्ध)",
        "line": "{place}: {value} {ug}{what}. संभाव्य कारण: {reasons}.",
        "what_exceed": ", जे 80 {ug} या CPCB 24-तास मर्यादेपेक्षा जास्त आहे",
        "what_spike": ", मागील दिवसांतील {base} {ug} च्या तुलनेत (+{pct}%)",
        "what_local": ", आणि वरच्या बाजूने येणाऱ्या हवेपेक्षा ({up} {ug}) खूप जास्त, म्हणजे अतिरिक्त NO<sub>2</sub> इथेच निर्माण होत आहे, बाहेरून येत नाही",
        "traffic": "जड रस्ते वाहतूक",
        "power_plant": "वीज प्रकल्प किंवा औद्योगिक ज्वलन",
        "dense_urban": "दाट व्यावसायिक आणि निवासी हालचाल",
        "unlisted": "येथे नकाशावर कोणताही रस्ता, प्रकल्प किंवा दाट हालचालीचा स्रोत नाही - कदाचित न नोंदवलेला स्रोत जसे उघड्यावर जाळणे, बांधकाम, डिझेल जनरेटर किंवा औद्योगिक हालचाल (जागेवर तपासणी करण्याजोगे)",
        "stagnant": "उत्सर्जन अडकवून ठेवणारा स्थिर वारा",
        "low_mixing": "NO<sub>2</sub> जमिनीजवळ ठेवणारा उथळ मिश्रण स्तर",
        "and": " आणि ",
    },
}


def anomaly_lines(facts: dict, lang: str) -> list[str]:
    """One sentence per flagged place: what is unusual and the likely cause."""
    A = ANOMALY[lang]
    lines = []
    for a in facts.get("anomalies") or []:
        what = ""
        if "exceedance" in a["kinds"]:
            what += A["what_exceed"].format(ug=UG)
        if "spike" in a["kinds"] and a.get("baseline"):
            what += A["what_spike"].format(base=f"{a['baseline']:.0f}", ug=UG,
                                           pct=f"{(a['value'] - a['baseline']) / a['baseline'] * 100:.0f}")
        if "local_source" in a["kinds"] and a.get("upwind") is not None:
            what += A["what_local"].format(up=f"{a['upwind']:.0f}", ug=UG)
        reasons = A["and"].join(A[r] for r in a["reasons"]) or A["dense_urban"]
        lines.append(A["line"].format(place=a["near"], value=f"{a['value']:.0f}", ug=UG, what=what, reasons=reasons))
    return lines


FOCUS_TITLE = {
    "case": {"en": "Case File: Evidence for an Inspection", "hi": "केस फ़ाइल: निरीक्षण के लिए सबूत", "mr": "केस फाइल: तपासणीसाठी पुरावे"},
    "drone": {"en": "Drone Survey Report: Where a Flight Was Needed", "hi": "ड्रोन सर्वेक्षण रिपोर्ट: उड़ान कहाँ ज़रूरी थी",
              "mr": "ड्रोन सर्वेक्षण अहवाल: उड्डाण कुठे गरजेचे होते"},
    "sources": {"en": "Pollution Sources Report: What Adds NO<sub>2</sub>", "hi": "प्रदूषण स्रोत रिपोर्ट: NO<sub>2</sub> किससे बढ़ता है",
                "mr": "प्रदूषण स्रोत अहवाल: NO<sub>2</sub> कशामुळे वाढतो"},
}
SOURCES_HOTSPOTS = {
    "en": "**Highest 250 m cells that day, and what moves each from the model's average of {base} µg/m³.** This is our model's explanation (SHAP): it shows where to look. A drone or a sensor on the spot has to confirm it.",
    "hi": "**उस दिन के सबसे ऊँचे 250 m खाने, और मॉडल के औसत {base} µg/m³ से हर एक को क्या बदलता है।** यह हमारे मॉडल की व्याख्या (SHAP) है: यह बताती है कि कहाँ देखना है। पुष्टि ड्रोन या मौके के सेंसर से होगी।",
    "mr": "**त्या दिवशीचे सर्वाधिक 250 m चौकोन, आणि मॉडेलच्या {base} µg/m³ सरासरीपासून प्रत्येकाला काय बदलते.** हे आमच्या मॉडेलचे स्पष्टीकरण (SHAP) आहे: कुठे पाहायचे ते यातून कळते. खात्री ड्रोन किंवा जागेवरील सेन्सरने करावी लागते.",
}
DRONE_TXT = {
    "en": {
        "h_haze": "Haze (Drone Camera, Dark Channel Prior) with the NO<sub>2</sub> Model",
        "haze_none": "No drone camera haze reading in the last 72 hours. Run the camera on the Drone portal to add the haze analysis to reports.",
        "haze_intro": "The drone camera frames are analysed with the Dark Channel Prior (DCP): in clear air most image patches have a colour channel near zero; haze and aerosols lift it towards the sky brightness. The haze index is 1 minus the mean estimated transmission (0 = clear, 1 = opaque).",
        "haze_rows": ["Latest haze index", "Haze class", "Mean transmission", "Share of view under dense haze", "Readings in the last 72 h (mean / max)", "Reading time and position"],
        "haze_class": {"clear": "Clear", "light": "Light haze", "moderate": "Moderate haze", "dense": "Dense haze"},
        "h_combined": "Combined interpretation",
        "combo": {
            "haze_high_no2_high": "Haze and NO<sub>2</sub> are both high: combustion smog is likely (traffic, industry or burning emit NO<sub>2</sub> together with smoke and secondary particles). Treat as a priority for inspection and advise sensitive groups to stay indoors.",
            "haze_high_no2_low": "The air is hazy but NO<sub>2</sub> is not elevated: the haze is more likely fog, humidity, sea salt or dust than fresh combustion. Check visibility and particulate (PM) readings before attributing it to emissions.",
            "haze_low_no2_high": "NO<sub>2</sub> is high while the air looks clear: the pollution is largely invisible gas from traffic or industrial stacks, which a camera alone would miss. Ground or drone NO<sub>2</sub> sensing is needed to confirm.",
            "haze_low_no2_low": "Both haze and NO<sub>2</sub> are low: no visible or gaseous pollution episode is indicated.",
        },
        "h_plan": "Pre-inspection Drone Flight Plan {n}: {place}",
        "plan_intro": "A survey flight the drone can fly before officials visit: it measures NO<sub>2</sub> and takes geo-tagged camera frames (haze analysis) over the site so the inspection team knows what to expect.",
        "decision": {"go": "GO", "conditional": "GO WITH CONDITIONS", "no_go": "NO-GO FROM THIS GROUND STATION"},
        "issue": {"wind": "wind above the airframe limit", "battery": "round trip exceeds the usable battery",
                  "airspace": "route within 8 km of an airport's edge (yellow zone: air traffic control must allow it)",
                  "red_zone": "route within 5 km of an airport's edge (no-drone zone: Central Government only)",
                  "restricted": "close to a restricted site: the Digital Sky map must show the area as open",
                  "visibility": "haze limits visual line of sight"},
        "rows_route": ["Ground station", "Inspection site", "Distance (one way) / round trip", "Outbound bearing / return bearing",
                       "Wind (from)", "Headwind out / back", "Crosswind / crab angle", "Ground speed out / back"],
        "rows_alt": ["Elevation: ground station / site", "Elevation gain", "Highest terrain on the route", "Cruise altitude (AMSL / AGL)",
                     "Survey altitude (AGL)", "Airspace: nearest airport's edge (about)", "Airspace zone / ceiling"],
        "zone": {"green": "Green: up to 120 m without permission", "yellow_8_12": "8-12 km from an airport: up to 60 m",
                 "yellow": "Yellow zone (5-8 km): ATC permission required", "red": "Red zone (<5 km): Central Government only"},
        "rows_batt": ["Total flight time", "Estimated battery use", "Battery capacity / usable (20% reserve)", "Battery left on landing",
                      "Maximum radius with this wind"],
        "phase_head": ["Phase", "Time", "Battery (mAh)"],
        "wp_head": ["Waypoint", "Latitude", "Longitude", "Altitude (AGL)", "Action"],
        "action": {"take_off": "Take off", "climb": "Climb", "arrive": "Arrive at site", "survey": "Survey (orbit)",
                   "depart": "Leave site", "land": "Land"},
        "survey": "Survey: {laps} orbits of {r:.0f} m radius at {alt:.0f} m AGL; {sampling}.",
        "relocation": "The drone cannot fly there from the ground station. Drive to the forward launch point ({lat:.4f}°N, {lon:.4f}°E, {km:.1f} km from the site) and fly this plan:",
        "h_checklist": "Pre-flight checklist",
        "checklist": ["Digital Sky: drone UIN registered, remote pilot certificate valid, flight permission (NPNT) for the zone above",
                      "Weather: wind below 10 m/s, no rain; keep the drone in visual line of sight (check the haze reading)",
                      "Battery fully charged and balanced; spare pack; confirm return-to-home is set at the ground station",
                      "NO<sub>2</sub> sensor warmed up and zeroed; camera lens clean; SD card and telemetry link checked",
                      "Brief the site: avoid flying over crowds or sensitive installations; ask the city police which drone bans are in force",
                      "After landing: upload the NO<sub>2</sub> log and camera frames; compare with this report before the official visit"],
        "forward": "from the forward launch point", "min": "min", "unit_note": "Energy model: {mass} kg quad, {cap:.0f} mAh {v} V pack, hover {hover:.0f} W; values are planning estimates.",
    },
    "hi": {
        "h_haze": "धुंध (ड्रोन कैमरा, डार्क चैनल प्रायर) और NO<sub>2</sub> मॉडल",
        "haze_none": "पिछले 72 घंटों में ड्रोन कैमरे की कोई धुंध रीडिंग नहीं है। रिपोर्ट में धुंध विश्लेषण जोड़ने के लिए ड्रोन पोर्टल पर कैमरा चलाएँ।",
        "haze_intro": "ड्रोन कैमरे के फ्रेम डार्क चैनल प्रायर (DCP) से विश्लेषित किए जाते हैं: साफ़ हवा में अधिकांश हिस्सों में कोई एक रंग चैनल शून्य के पास होता है; धुंध और एरोसोल उसे आकाश की चमक की ओर बढ़ाते हैं। धुंध सूचकांक = 1 − औसत अनुमानित संचरण (0 = साफ़, 1 = अपारदर्शी)।",
        "haze_rows": ["नवीनतम धुंध सूचकांक", "धुंध श्रेणी", "औसत संचरण", "घनी धुंध वाला दृश्य भाग", "पिछले 72 घंटे की रीडिंग (औसत / अधिकतम)", "रीडिंग का समय और स्थान"],
        "haze_class": {"clear": "साफ़", "light": "हल्की धुंध", "moderate": "मध्यम धुंध", "dense": "घनी धुंध"},
        "h_combined": "संयुक्त व्याख्या",
        "combo": {
            "haze_high_no2_high": "धुंध और NO<sub>2</sub> दोनों अधिक हैं: दहन से बना स्मॉग संभावित है (यातायात, उद्योग या जलाने से NO<sub>2</sub> के साथ धुआँ और कण निकलते हैं)। निरीक्षण में प्राथमिकता दें और संवेदनशील लोगों को घर के अंदर रहने की सलाह दें।",
            "haze_high_no2_low": "हवा धुंधली है पर NO<sub>2</sub> अधिक नहीं है: धुंध ताज़ा दहन के बजाय कोहरा, नमी, समुद्री नमक या धूल होने की अधिक संभावना है। उत्सर्जन मानने से पहले दृश्यता और कण (PM) रीडिंग जाँचें।",
            "haze_low_no2_high": "हवा साफ़ दिखती है पर NO<sub>2</sub> अधिक है: प्रदूषण मुख्यतः यातायात या औद्योगिक चिमनियों की अदृश्य गैस है, जिसे केवल कैमरा नहीं पकड़ सकता। पुष्टि के लिए ज़मीनी या ड्रोन NO<sub>2</sub> मापन ज़रूरी है।",
            "haze_low_no2_low": "धुंध और NO<sub>2</sub> दोनों कम हैं: कोई दृश्य या गैसीय प्रदूषण घटना नहीं दिखती।",
        },
        "h_plan": "निरीक्षण-पूर्व ड्रोन उड़ान योजना {n}: {place}",
        "plan_intro": "अधिकारियों के आने से पहले ड्रोन द्वारा की जाने वाली सर्वेक्षण उड़ान: यह स्थल पर NO<sub>2</sub> मापता है और भू-टैग किए कैमरा फ्रेम (धुंध विश्लेषण) लेता है, ताकि निरीक्षण दल को पहले से स्थिति पता हो।",
        "decision": {"go": "उड़ान संभव", "conditional": "शर्तों के साथ संभव", "no_go": "इस ग्राउंड स्टेशन से संभव नहीं"},
        "issue": {"wind": "हवा ड्रोन की सीमा से अधिक", "battery": "आना-जाना उपयोगी बैटरी से अधिक",
                  "airspace": "मार्ग हवाई अड्डे की सीमा से 8 किमी के भीतर (पीला क्षेत्र: ATC अनुमति ज़रूरी)",
                  "red_zone": "मार्ग हवाई अड्डे की सीमा से 5 किमी के भीतर (ड्रोन-निषिद्ध क्षेत्र: केवल केंद्र सरकार की अनुमति)",
                  "restricted": "प्रतिबंधित स्थल के पास: Digital Sky नक्शे पर इलाका खुला होना चाहिए",
                  "visibility": "धुंध दृष्टि-सीमा को सीमित करती है"},
        "rows_route": ["ग्राउंड स्टेशन", "निरीक्षण स्थल", "दूरी (एक तरफ़) / आना-जाना", "जाने / लौटने की दिशा (बेयरिंग)",
                       "हवा (से)", "सामने की हवा जाते / लौटते", "आड़ी हवा / क्रैब कोण", "ज़मीनी गति जाते / लौटते"],
        "rows_alt": ["ऊँचाई: ग्राउंड स्टेशन / स्थल", "ऊँचाई में वृद्धि", "मार्ग पर सबसे ऊँचा भूभाग", "उड़ान ऊँचाई (AMSL / AGL)",
                     "सर्वेक्षण ऊँचाई (AGL)", "वायुक्षेत्र: निकटतम हवाई अड्डे की सीमा (लगभग)", "वायुक्षेत्र ज़ोन / सीमा"],
        "zone": {"green": "हरा: 120 मी. तक बिना अनुमति", "yellow_8_12": "हवाई अड्डे से 8-12 किमी: 60 मी. तक",
                 "yellow": "पीला क्षेत्र (5-8 किमी): ATC अनुमति ज़रूरी", "red": "लाल क्षेत्र (<5 किमी): केवल केंद्र सरकार"},
        "rows_batt": ["कुल उड़ान समय", "अनुमानित बैटरी उपयोग", "बैटरी क्षमता / उपयोगी (20% आरक्षित)", "उतरने पर शेष बैटरी",
                      "इस हवा में अधिकतम त्रिज्या"],
        "phase_head": ["चरण", "समय", "बैटरी (mAh)"],
        "wp_head": ["वेपॉइंट", "अक्षांश", "देशांतर", "ऊँचाई (AGL)", "कार्य"],
        "action": {"take_off": "उड़ान भरना", "climb": "ऊपर चढ़ना", "arrive": "स्थल पर पहुँचना", "survey": "सर्वेक्षण (चक्कर)",
                   "depart": "स्थल छोड़ना", "land": "उतरना"},
        "survey": "सर्वेक्षण: {alt:.0f} मी. AGL पर {r:.0f} मी. त्रिज्या के {laps} चक्कर; {sampling}।",
        "relocation": "ग्राउंड स्टेशन से ड्रोन वहाँ नहीं उड़ सकता। अग्रिम प्रक्षेपण बिंदु ({lat:.4f}°N, {lon:.4f}°E, स्थल से {km:.1f} किमी) तक सड़क से जाएँ और यह योजना उड़ाएँ:",
        "h_checklist": "उड़ान-पूर्व जाँच सूची",
        "checklist": ["Digital Sky: ड्रोन UIN पंजीकृत, रिमोट पायलट प्रमाणपत्र वैध, ऊपर दिए ज़ोन के लिए उड़ान अनुमति (NPNT)",
                      "मौसम: हवा 10 मी./से. से कम, बारिश नहीं; ड्रोन को दृष्टि-सीमा में रखें (धुंध रीडिंग देखें)",
                      "बैटरी पूरी चार्ज और संतुलित; अतिरिक्त पैक; ग्राउंड स्टेशन पर रिटर्न-टू-होम सेट करें",
                      "NO<sub>2</sub> सेंसर गर्म और शून्य पर; कैमरा लेंस साफ़; SD कार्ड और टेलीमेट्री लिंक जाँचें",
                      "स्थल की जानकारी: भीड़ या संवेदनशील स्थानों के ऊपर न उड़ें; शहर पुलिस से पूछें कि ड्रोन पर कौन-सी रोक लागू है",
                      "उतरने के बाद: NO<sub>2</sub> लॉग और कैमरा फ्रेम अपलोड करें; आधिकारिक दौरे से पहले इस रिपोर्ट से तुलना करें"],
        "forward": "अग्रिम प्रक्षेपण बिंदु से", "min": "मिनट", "unit_note": "ऊर्जा मॉडल: {mass} किग्रा क्वाड, {cap:.0f} mAh {v} V पैक, होवर {hover:.0f} W; मान योजना हेतु अनुमान हैं।",
    },
    "mr": {
        "h_haze": "धुके (ड्रोन कॅमेरा, डार्क चॅनल प्रायर) आणि NO<sub>2</sub> मॉडेल",
        "haze_none": "मागील 72 तासांत ड्रोन कॅमेऱ्याचे धुके वाचन नाही. अहवालात धुके विश्लेषण जोडण्यासाठी ड्रोन पोर्टलवर कॅमेरा चालवा.",
        "haze_intro": "ड्रोन कॅमेऱ्याच्या फ्रेमचे डार्क चॅनल प्रायर (DCP) द्वारे विश्लेषण केले जाते: स्वच्छ हवेत बहुतांश भागांमध्ये एखादा रंग चॅनल शून्याजवळ असतो; धुके आणि एरोसोल तो आकाशाच्या तेजाकडे वाढवतात. धुके निर्देशांक = 1 − सरासरी अंदाजित पारेषण (0 = स्वच्छ, 1 = अपारदर्शक).",
        "haze_rows": ["नवीनतम धुके निर्देशांक", "धुके वर्ग", "सरासरी पारेषण", "दाट धुक्याखालील दृश्य भाग", "मागील 72 तासांतील वाचन (सरासरी / कमाल)", "वाचनाची वेळ आणि स्थान"],
        "haze_class": {"clear": "स्वच्छ", "light": "हलके धुके", "moderate": "मध्यम धुके", "dense": "दाट धुके"},
        "h_combined": "एकत्रित अर्थ",
        "combo": {
            "haze_high_no2_high": "धुके आणि NO<sub>2</sub> दोन्ही जास्त आहेत: ज्वलनातून तयार झालेले स्मॉग संभवते (वाहतूक, उद्योग किंवा जाळण्यामुळे NO<sub>2</sub> सोबत धूर आणि कण निघतात). तपासणीत प्राधान्य द्या आणि संवेदनशील व्यक्तींना घरात राहण्याचा सल्ला द्या.",
            "haze_high_no2_low": "हवा धूसर आहे पण NO<sub>2</sub> वाढलेले नाही: धुके ताज्या ज्वलनापेक्षा धुके, आर्द्रता, समुद्री मीठ किंवा धूळ असण्याची शक्यता जास्त आहे. उत्सर्जन मानण्यापूर्वी दृश्यमानता आणि कण (PM) वाचन तपासा.",
            "haze_low_no2_high": "हवा स्वच्छ दिसते पण NO<sub>2</sub> जास्त आहे: प्रदूषण मुख्यतः वाहतूक किंवा औद्योगिक चिमण्यांचा अदृश्य वायू आहे, जो केवळ कॅमेरा पकडू शकत नाही. पुष्टीसाठी जमिनीवरील किंवा ड्रोन NO<sub>2</sub> मोजमाप आवश्यक आहे.",
            "haze_low_no2_low": "धुके आणि NO<sub>2</sub> दोन्ही कमी आहेत: कोणताही दृश्य किंवा वायुरूप प्रदूषण प्रसंग दिसत नाही.",
        },
        "h_plan": "तपासणीपूर्व ड्रोन उड्डाण योजना {n}: {place}",
        "plan_intro": "अधिकारी येण्यापूर्वी ड्रोनने करायचे सर्वेक्षण उड्डाण: ते ठिकाणावर NO<sub>2</sub> मोजते आणि भू-टॅग केलेल्या कॅमेरा फ्रेम (धुके विश्लेषण) घेते, म्हणजे तपासणी पथकाला आधीच परिस्थिती कळते.",
        "decision": {"go": "उड्डाण शक्य", "conditional": "अटींसह शक्य", "no_go": "या ग्राउंड स्टेशनवरून शक्य नाही"},
        "issue": {"wind": "वारा ड्रोनच्या मर्यादेपेक्षा जास्त", "battery": "जाणे-येणे वापरण्यायोग्य बॅटरीपेक्षा जास्त",
                  "airspace": "मार्ग विमानतळाच्या हद्दीपासून 8 किमीच्या आत (पिवळा क्षेत्र: ATC परवानगी आवश्यक)",
                  "red_zone": "मार्ग विमानतळाच्या हद्दीपासून 5 किमीच्या आत (ड्रोन-निषिद्ध क्षेत्र: फक्त केंद्र सरकारची परवानगी)",
                  "restricted": "प्रतिबंधित ठिकाणाजवळ: Digital Sky नकाशावर हा भाग खुला असायला हवा",
                  "visibility": "धुके दृष्टिरेषा मर्यादित करते"},
        "rows_route": ["ग्राउंड स्टेशन", "तपासणी ठिकाण", "अंतर (एकेरी) / जाणे-येणे", "जाण्याची / परतीची दिशा (बेअरिंग)",
                       "वारा (कडून)", "समोरचा वारा जाताना / परतताना", "आडवा वारा / क्रॅब कोन", "जमिनीवरील वेग जाताना / परतताना"],
        "rows_alt": ["उंची: ग्राउंड स्टेशन / ठिकाण", "उंचीतील वाढ", "मार्गावरील सर्वोच्च भूभाग", "उड्डाण उंची (AMSL / AGL)",
                     "सर्वेक्षण उंची (AGL)", "हवाई क्षेत्र: जवळच्या विमानतळाची हद्द (अंदाजे)", "हवाई क्षेत्र झोन / मर्यादा"],
        "zone": {"green": "हिरवा: 120 मी. पर्यंत परवानगीशिवाय", "yellow_8_12": "विमानतळापासून 8-12 किमी: 60 मी. पर्यंत",
                 "yellow": "पिवळा क्षेत्र (5-8 किमी): ATC परवानगी आवश्यक", "red": "लाल क्षेत्र (<5 किमी): फक्त केंद्र सरकार"},
        "rows_batt": ["एकूण उड्डाण वेळ", "अंदाजित बॅटरी वापर", "बॅटरी क्षमता / वापरण्यायोग्य (20% राखीव)", "उतरताना उरलेली बॅटरी",
                      "या वाऱ्यात कमाल त्रिज्या"],
        "phase_head": ["टप्पा", "वेळ", "बॅटरी (mAh)"],
        "wp_head": ["वेपॉइंट", "अक्षांश", "रेखांश", "उंची (AGL)", "कृती"],
        "action": {"take_off": "उड्डाण", "climb": "चढाई", "arrive": "ठिकाणी पोहोचणे", "survey": "सर्वेक्षण (फेरी)",
                   "depart": "ठिकाण सोडणे", "land": "उतरणे"},
        "survey": "सर्वेक्षण: {alt:.0f} मी. AGL वर {r:.0f} मी. त्रिज्येच्या {laps} फेऱ्या; {sampling}.",
        "relocation": "ग्राउंड स्टेशनवरून ड्रोन तिथे उडू शकत नाही. पुढील प्रक्षेपण बिंदूपर्यंत ({lat:.4f}°N, {lon:.4f}°E, ठिकाणापासून {km:.1f} किमी) रस्त्याने जा आणि ही योजना उडवा:",
        "h_checklist": "उड्डाणपूर्व तपासणी यादी",
        "checklist": ["Digital Sky: ड्रोन UIN नोंदणीकृत, रिमोट पायलट प्रमाणपत्र वैध, वरील झोनसाठी उड्डाण परवानगी (NPNT)",
                      "हवामान: वारा 10 मी./से. पेक्षा कमी, पाऊस नाही; ड्रोन दृष्टिरेषेत ठेवा (धुके वाचन पाहा)",
                      "बॅटरी पूर्ण चार्ज आणि संतुलित; अतिरिक्त पॅक; ग्राउंड स्टेशनवर रिटर्न-टू-होम सेट करा",
                      "NO<sub>2</sub> सेन्सर तापवलेला आणि शून्यावर; कॅमेरा लेन्स स्वच्छ; SD कार्ड आणि टेलिमेट्री लिंक तपासा",
                      "ठिकाणाची माहिती: गर्दी किंवा संवेदनशील ठिकाणांवरून उडवू नका; ड्रोनवर कोणती बंदी लागू आहे ते शहर पोलिसांना विचारा",
                      "उतरल्यानंतर: NO<sub>2</sub> लॉग आणि कॅमेरा फ्रेम अपलोड करा; अधिकृत भेटीपूर्वी या अहवालाशी तुलना करा"],
        "forward": "पुढील प्रक्षेपण बिंदूवरून", "min": "मिनिटे", "unit_note": "ऊर्जा मॉडेल: {mass} किग्रा क्वाड, {cap:.0f} mAh {v} V पॅक, होवर {hover:.0f} W; मूल्ये नियोजनासाठी अंदाज आहेत.",
    },
}


def haze_combo_key(facts: dict) -> str | None:
    """Which haze x NO2 interpretation applies (haze from the drone DCP reading, NO2 from the model)."""
    hz = (facts.get("haze") or {}).get("latest")
    if not hz:
        return None
    hazy = hz["class"] in ("moderate", "dense")
    cur = facts["current"]
    no2_high = cur["status"] in ("elevated", "critical", "critical_spike") or bool(facts.get("anomalies"))
    return f"haze_{'high' if hazy else 'low'}_no2_{'high' if no2_high else 'low'}"


def haze_texts(facts: dict, lang: str) -> list[str]:
    D = DRONE_TXT[lang]
    key = haze_combo_key(facts)
    return [D["haze_none"]] if key is None else [D["combo"][key]]


STATION_TXT = {
    "en": {"h": "Checked at a CPCB Station (no drone needed)",
           "read": "{near}: no drone needed. {station} CPCB station is {km} km away and measured {reading:.0f} µg/m³ on average that day (our map says {model:.0f}).",
           "none": "{near}: no drone needed. {station} CPCB station is {km} km away; its reading for that day could not be loaded, so check it there first."},
    "hi": {"h": "CPCB स्टेशन से जाँच (ड्रोन की ज़रूरत नहीं)",
           "read": "{near}: ड्रोन की ज़रूरत नहीं। {station} CPCB स्टेशन {km} km दूर है और उस दिन उसका औसत {reading:.0f} µg/m³ था (हमारे नक्शे में {model:.0f})।",
           "none": "{near}: ड्रोन की ज़रूरत नहीं। {station} CPCB स्टेशन {km} km दूर है; उस दिन की रीडिंग नहीं मिल सकी, इसलिए पहले वहाँ जाँचें।"},
    "mr": {"h": "CPCB केंद्रावरून तपासणी (ड्रोनची गरज नाही)",
           "read": "{near}: ड्रोनची गरज नाही. {station} CPCB केंद्र {km} km अंतरावर आहे आणि त्या दिवशी त्याची सरासरी {reading:.0f} µg/m³ होती (आमच्या नकाशात {model:.0f}).",
           "none": "{near}: ड्रोनची गरज नाही. {station} CPCB केंद्र {km} km अंतरावर आहे; त्या दिवसाची नोंद मिळाली नाही, म्हणून आधी तिथे तपासा."},
}


def station_check_lines(facts: dict, lang: str) -> list[str]:
    """One line per place that a nearby CPCB station already measures, so no drone is planned."""
    return [STATION_TXT[lang]["none" if c["reading"] is None else "read"].format(**c) for c in facts.get("station_checks") or []]


def flight_plan_lines(facts: dict, lang: str) -> list[str]:
    """One line per plan for the web page: site, decision, distance, time, battery."""
    D = DRONE_TXT[lang]
    out = []
    for fp in facts.get("flight_plans") or []:
        use = fp["relocation"] or fp
        where = "" if fp["relocation"] is None else f" ({D['forward']})"
        out.append(f"{fp['target']['near']}: {D['decision'][use['decision']]} - {use['distance_km']:.1f} km, "
                   f"{use['total_time_min']:.0f} {D['min']}, {use['total_mah']} mAh{where}")
    return out + [f"{name}: {D['issue']['red_zone']}" for name in facts.get("red_sites") or []]


def t(lang: str, key: str) -> str:
    return T[lang][key]


def fmt_date(date: str, lang: str) -> str:
    d = pd.Timestamp(date)
    return f"{d.day} {MONTHS[lang][d.month - 1]} {d.year}"


def fmt_people(n: float, lang: str) -> str:
    """Readable population counts (million in English; lakh / crore in Hindi and Marathi)."""
    if lang == "en":
        return f"{n / 1e6:.1f} million" if n >= 1e6 else f"{n:,.0f}"
    crore, lakh = {"hi": ("करोड़", "लाख"), "mr": ("कोटी", "लाख")}[lang]
    if n >= 1e7:
        return f"{n / 1e7:.1f} {crore}"
    if n >= 1e5:
        return f"{n / 1e5:.1f} {lakh}"
    return f"{n:,.0f}"


def pct(share: float) -> str:
    return f"{share * 100:.0f}"


def _sources_phrase(facts: dict, lang: str) -> str:
    keys = []
    for h in facts["hotspots"]:
        for s in h["sources"]:
            if s not in keys:
                keys.append(s)
    names = [SOURCE[lang][k] for k in keys] or [SOURCE[lang]["background"]]
    joiner = {"en": ", ", "hi": ", ", "mr": ", "}[lang]
    return joiner.join(names)


MEASURED = {
    "en": {"over": "{a} of {n} CPCB stations measured more than 80 {ug} that day: {names}.",
           "none_over": "The highest of {n} CPCB stations that day was {names}. Places without a station may differ.",
           "first": "Look for sources first around: {names}."},
    "hi": {"over": "उस दिन {n} में से {a} CPCB स्टेशनों ने 80 {ug} से ज़्यादा मापा: {names}।",
           "none_over": "उस दिन {n} CPCB स्टेशनों में सबसे ज़्यादा {names} था। जहाँ स्टेशन नहीं है, वहाँ अलग हो सकता है।",
           "first": "पहले इन जगहों के आसपास स्रोत खोजें: {names}।"},
    "mr": {"over": "त्या दिवशी {n} पैकी {a} CPCB केंद्रांनी 80 {ug} पेक्षा जास्त मोजले: {names}.",
           "none_over": "त्या दिवशी {n} CPCB केंद्रांपैकी सर्वाधिक {names} होते. जिथे केंद्र नाही तिथे वेगळे असू शकते.",
           "first": "आधी या ठिकाणांजवळ स्रोत शोधा: {names}."},
}


def _measured(facts: dict) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    """(all CPCB station averages in the area that day, those above the limit): the map misses these peaks."""
    from .station_check import measured

    found = measured(facts["date"], facts["area"]["bbox"])
    return found, [f for f in found if f[1] > 80]


def measured_text(facts: dict, lang: str) -> str:
    from app.services import street_readings

    street = street_readings.text(facts["date"], facts["area"]["bbox"], lang)
    found, over = _measured(facts)
    if not found:
        return street
    names = ", ".join(f"{n} {v:.0f}" for n, v in (over[:4] or found[:1]))
    return f"{MEASURED[lang]['over' if over else 'none_over'].format(a=len(over), n=len(found), ug=UG, names=names)} {street}".strip()


def shown_status(facts: dict) -> str:
    """The map's status, but never "normal" on a day when a station or uploaded street readings in the area were above the limit."""
    from app.services import street_readings

    status = facts["current"]["status"]
    return "elevated" if status == "normal" and (_measured(facts)[1] or street_readings.over(facts["date"], facts["area"]["bbox"])) else status


def status_text(facts: dict, lang: str) -> str:
    return f"{STATUS_DESC[lang][shown_status(facts)]} {measured_text(facts, lang)}".strip()


def summary_text(facts: dict, lang: str) -> str:
    cur = facts["current"]
    text = SUMMARY[lang].format(
        date=fmt_date(facts["date"], lang), area=facts["area"]["name"], no2=NO2, ug=UG, mean=f"{cur['mean']:.0f}",
        pct=f"{abs(cur['pct_vs_naaqs']):.0f}", dir=T[lang]["above"] if cur["pct_vs_naaqs"] > 0 else T[lang]["below"],
        status=STATUS[lang][shown_status(facts)], share=pct(cur["share_above_naaqs"]), max=f"{cur['max']:.0f}",
        near=cur["max_near"])
    parts = [text, *filter(None, [measured_text(facts, lang)])]
    if facts.get("population"):
        parts.append(population_text(facts, lang))
    if facts.get("trend"):
        parts.append(TREND[lang][facts["trend"]["direction"]].format(
            no2=NO2, ug=UG, slope=f"{abs(facts['trend']['slope_adjusted_per_week']):.1f}", n=facts["trend"]["days"]))
    return " ".join(parts)


def population_text(facts: dict, lang: str) -> str:
    p = facts["population"]
    key = "some" if p["above_naaqs"] > 0 else "none"
    return POPULATION[lang][key].format(people=fmt_people(p["above_naaqs"], lang), share=pct(p["share_above_naaqs"]),
                                        pw=f"{p['weighted_mean']:.0f}", no2=NO2, ug=UG)


def trend_texts(facts: dict, lang: str) -> list[str]:
    tr = facts.get("trend")
    if not tr:
        return [T[lang]["no_trend"]]
    return [
        TREND[lang][tr["direction"]].format(no2=NO2, ug=UG, slope=f"{abs(tr['slope_adjusted_per_week']):.1f}", n=tr["days"]),
        TREND[lang][tr["weather_role"]].format(no2=NO2, ug=UG, x=f"{abs(tr['weather_effect_today']):.0f}"),
        TREND[lang]["r2"].format(r2=f"{tr['weather_r2'] * 100:.0f}") if tr["weather_r2"] >= 0.05 else TREND[lang]["r2_low"],
    ]


def forecast_texts(facts: dict, lang: str) -> list[str]:
    fc = facts["forecast"]
    if not fc["alerts"]:
        return [T[lang]["no_forecast"]]
    lines = [FORECAST[lang][a["code"]].format(no2=NO2, ug=UG, h=a["hours"], share=pct(a["share"]),
                                               place=a.get("place") or facts["current"]["max_near"])
             for a in fc["alerts"]]
    if fc["wind_speed"] is not None:
        lines.append(FORECAST[lang]["wind"].format(speed=f"{fc['wind_speed']:.1f}", dir=COMPASS[lang][fc["wind_compass"]]))
    return lines


def risk_text(facts: dict, lang: str) -> str:
    return RISK[lang].format(advice=BAND_ADVICE[lang][facts["current"]["band"]], no2=NO2,
                             sources=_sources_phrase(facts, lang))


def recommendations(facts: dict, lang: str) -> list[str]:
    items = list(RECOMMENDATIONS[lang][shown_status(facts)])
    for a in facts["forecast"]["alerts"]:
        if a["code"] == "exceedance_expected":
            items.insert(0, RECOMMENDATIONS[lang]["forecast"].format(h=a["hours"]))
    if over := _measured(facts)[1]:
        items.insert(0, MEASURED[lang]["first"].format(names=", ".join(n for n, _ in over[:4])))
    return items


REASON = {
    "en": {"processing": "new satellite data is still being processed; it continues in the background",
           "quota": "satellite data service usage limit reached", "config": "satellite data service not configured",
           "network": "satellite data service could not be reached",
           "no_data": "no satellite data available for these dates", "error": "processing error",
           "offline": "live satellite updates are paused"},
    "hi": {"processing": "नया उपग्रह डेटा अभी संसाधित हो रहा है; यह पृष्ठभूमि में जारी है",
           "quota": "उपग्रह डेटा सेवा की उपयोग सीमा पूरी हो गई", "config": "उपग्रह डेटा सेवा कॉन्फ़िगर नहीं है",
           "network": "उपग्रह डेटा सेवा से संपर्क नहीं हो सका",
           "no_data": "इन तिथियों के लिए उपग्रह डेटा उपलब्ध नहीं है", "error": "प्रसंस्करण त्रुटि",
           "offline": "लाइव उपग्रह अपडेट रोके गए हैं"},
    "mr": {"processing": "नवीन उपग्रह डेटावर अजून प्रक्रिया सुरू आहे; ती पार्श्वभूमीत चालू राहील",
           "quota": "उपग्रह डेटा सेवेची वापर मर्यादा संपली", "config": "उपग्रह डेटा सेवा कॉन्फिगर केलेली नाही",
           "network": "उपग्रह डेटा सेवेशी संपर्क होऊ शकला नाही",
           "no_data": "या तारखांसाठी उपग्रह डेटा उपलब्ध नाही", "error": "प्रक्रिया त्रुटी",
           "offline": "थेट उपग्रह अद्यतने थांबवली आहेत"},
}


def notice_text(notice: dict, lang: str) -> str:
    """Why a report uses an older map, or has no map at all."""
    key = "notice_cached" if notice["code"] == "cached" else "notice_unavailable"
    used = fmt_date(notice["used_date"], lang) if notice.get("used_date") else ""
    reason = REASON[lang].get(notice["reason"], REASON[lang]["error"])
    return T[lang][key].format(requested=fmt_date(notice["requested_date"], lang), used=used, reason=reason)


CALIBRATION = {
    "en": " In this city the values are multiplied by {factor} to match {n} CPCB stations; at stations and periods "
          "left out of that fit, the typical error is ±{rmse} {ug} and the average offset {bias} {ug}.",
    "hi": " इस शहर में मानों को {n} CPCB स्टेशनों से मिलाने के लिए {factor} से गुणा किया गया है; जो स्टेशन और अवधियाँ इसमें शामिल नहीं थीं, "
          "वहाँ सामान्य त्रुटि ±{rmse} {ug} और औसत अंतर {bias} {ug} है।",
    "mr": " या शहरात मूल्ये {n} CPCB स्थानकांशी जुळवण्यासाठी {factor} ने गुणली आहेत; यात न वापरलेल्या स्थानकांवर आणि कालावधींत "
          "सामान्य त्रुटी ±{rmse} {ug} आणि सरासरी फरक {bias} {ug} आहे.",
}


def method_text(facts: dict, lang: str) -> str:
    m = facts["model"]
    downscaler = "XGBoost + Random Forest + LightGBM" if m.get("ensemble") else "XGBoost"
    text = METHOD[lang].format(no2=NO2, ug=UG, res=facts["data"]["resolution_m"], downscaler=downscaler,
                               r2=f"{(m['unseen_city_r2'] or 0) * 100:.0f}", rmse=m["rmse"] or "—")
    if c := m.get("calibration"):
        after = c["validation"]["after"]
        text += CALIBRATION[lang].format(ug=UG, factor=c["factor"], n=c["stations"], rmse=after["rmse"], bias=after["bias"])
    return text
