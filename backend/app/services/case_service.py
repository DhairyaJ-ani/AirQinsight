"""A case file for one Mumbai neighbourhood: what was measured, its history, places to check with the evidence for and
against each, whether a drone helps, what a cut would change, and what is still unproven. Stored data only."""

from __future__ import annotations

import functools
import json
import re

import numpy as np

from app.agent import places
from app.agent.translations import translate
from app.models.simulator import SimulatorRunRequest
from app.services import flight_service, site_evidence, upload_data
from app.services.pois_service import CACHE_DIR, _emitting
from app.services.simulator_service import simulate
from ml_engine.report import station_hours
from ml_engine.report.flightplan import AIRPORTS
from ml_engine.report.station_check import VERIFY_KM, nearest
from ml_engine.simulator.scenarios import AIRCRAFT_NOX

SITE_KM = 8.0  # further away, a site says little about one neighbourhood
SITES = 5
NEAR_SITES = 8  # sites the satellite cannot separate are only named, in one line
STATION_KM = 5.0  # without a station in the neighbourhood, the hours of one this near are given, with its distance
AIRPORT = "Chhatrapati Shivaji Maharaj Intl (BOM)"
ROAD_KM = 3.0
# MPCB final report, December 2023, Table 3.28: NOx from vehicles in kg a day, (all, heavy diesel)
WARD_NOX = {"A": (609, 188), "B": (184, 47), "C": (180, 72), "D": (592, 179), "E": (530, 209), "F/N": (1765, 1056), "F/S": (1057, 542), "G/N": (1367, 719),
            "G/S": (1529, 763), "H/E": (2187, 1054), "H/W": (1043, 516), "K/E": (2529, 1349), "K/W": (2680, 1447), "L": (2565, 1616), "M/E": (1636, 990),
            "M/W": (2150, 1379), "N": (2071, 1217), "P/N": (1518, 863), "P/S": (1769, 1064), "R/C": (2686, 1674), "R/S": (2699, 1734), "R/N": (1233, 744),
            "S": (4030, 2575), "T": (2243, 1380)}
WARD = {"Chembur": "M/W", "Trombay": "M/E", "Mahul": "M/W", "Deonar": "M/E", "Kurla": "L", "Ghatkopar": "N", "Powai": "S", "Bhandup": "S", "Mulund": "T",
        "Andheri": "K/E", "Andheri West": "K/W", "Malad": "P/N", "Kandivali": "R/S", "Borivali": "R/C", "Bandra Kurla Complex": "H/E", "Bandra": "H/W",
        "Dharavi": "G/N", "Sion": "F/N", "Worli": "G/S", "Sewri": "F/S", "Byculla": "E", "Colaba": "A"}
CUTS = ((0.7, 1.0), (1.0, 0.8), (0.7, 0.8))  # (traffic, industry) factors

TEXT = {
    "en": {
        "heads": ("What was measured", "Two years of satellite maps", "Places to check, with the evidence for and against", "Is a drone needed?",
                  "What a cut would change here", "Before anyone acts"),
        "over": "- That day it was **above the limit** of 80 µg/m³ here.",
        "lead": "**In short:** in November and December of both years NO₂ at {station} was above the typical Mumbai station at almost every hour of the day{evening}. That points to sources close by, not only to the air of the whole city.",
        "lead_evening": ", and most in the evening (17:00 to 22:00)",
        "elsewhere": "- The figures below are from the nearest station with usable NO₂, {station}, **{km} km away**. They do not measure this place.",
        "peak": "- Highest hour that day at {station} ({km} km away): **{value:.0f} µg/m³** at {hour:02d}:00, when the typical Mumbai station had {city:.0f}.",
        "hours": "- By hour, Nov-Dec {year}: highest from {start:02d}:00 to {end:02d}:00. Gap to the typical Mumbai station: {evening:+.0f} µg/m³ in the evening (17:00-22:00), {midday:+.0f} around midday (11:00-16:00).",
        "sunday": "- On Sundays it was {a:+.0f}% in {y1} and {b:+.0f}% in {y2} against other days, so what causes it also runs on Sundays. A weak clue: only about 8 Sundays a year.",
        "pm25": "- PM2.5 in Nov-Dec {year}: average **{mean:.0f} µg/m³**, above the limit of 60 on {over} of {days} days (typical Mumbai station: {city:.0f}).",
        "changed": "- **Check this first:** the gap to the other stations went from {a:+.0f} to {b:+.0f} µg/m³ in one year. Either a source nearby changed, or the station's instrument did. Our data cannot tell which.",
        "airport": "- **Mumbai airport** (centre {km:.1f} km {side}): aircraft give off about **{nox:,} kg of NOₓ a day** (our calculation: the airport authority's 2018-19 flights and the official study's figures per flight). Part of it is released high up, during climb and descent, so not all of it reaches the street. Our maps cannot tell its part here.",
        "ward": "- **Road traffic in ward {ward}:** about **{total:,} kg of NOₓ a day**, {heavy}% of it from heavy diesel vehicles (rank {rank} of 24 wards; official study, 2023).",
        "roads": "- **Main roads and railways nearby:** {rows}.",
        "close": "- **Closer than one satellite cell (3.9 km), so the maps cannot separate them.** Check on the ground: {rows}.",
        "quiet": "- {n} more sites up to {km:.0f} km away were checked: the wind gives no sign that they raise the NO₂ here.",
        "no_history": "- Too few clear days for a pattern.",
        "sites": "These are clues from two years of wind and satellite maps, not proof and not shares of the pollution.",
        "none": "- No named industrial site is mapped within {km:.0f} km.",
        "closed": "- Restricted sites (defence, nuclear) are left out of this list.",
        "site": "- **{name}** ({km:.1f} km {side}): {why}",
        "rare": "**speaks against it.** The wind seldom comes from there when the satellite passes.",
        "few": "**cannot tell.** Too few clear days with wind from there.",
        "supports": "**speaks for it.** With wind from there NO₂ here was {p}% higher, in both years, and the site's own cell is usually dirtier too.",
        "possible": "**weak sign.** With wind from there NO₂ here was {p}% higher, in both years, but the site's own cell does not stand out.",
        "unclear": "**no clear sign.** Wind from there makes no difference that holds in both years.",
        "against": "**speaks against it.** With wind from there the air here was {p}% cleaner.",
        "cell": "- **In this 250 m cell** our model estimates {value:.0f} µg/m³ that day. What moves it from the average of {average:.0f}: {rows}.",
        "no_flight": "**No flight needed.** {why}",
        "closed_flight": "**No flight suggested.** {why}",
        "station": "The CPCB station {station} is {km} km away and measured that day, so look for the source on the ground.",
        "cloudy": "Clouds hid this place from the satellite that day, so there is no fresh sign to follow.",
        "usual": "This place is not usually dirtier than its surroundings.",
        "lower": "The satellite saw less NO₂ here than the city's median that day.",
        "restricted": "The satellite cell holds a restricted site, so a drone may not be proposed here.",
        "cut": "- **{what}:** {change:+.1f} µg/m³ ({pct:+.0f}%)",
        "traffic": "Traffic −{p}%", "industry": "Industry −{p}%",
        "cut_note": "Rough estimate: it uses the city's 2023 emission shares, not this street's.",
        "steps": ("- Visit the places above that speak for it or cannot be told apart, and note what was running and when.",
                  "- Measure on the spot, also in the evening: the satellite passes once a day, around 13:30, and high readings mostly come at night.",
                  "- This file shows where to look. It does not prove who is responsible, so it is not enough for a notice or a fine."),
    },
    "hi": {
        "heads": ("क्या मापा गया", "दो साल के उपग्रह नक्शे", "जाँचने की जगहें, पक्ष और विपक्ष के सबूत के साथ", "क्या ड्रोन चाहिए?",
                  "कटौती से यहाँ क्या बदलेगा", "कार्रवाई से पहले"),
        "over": "- उस दिन यहाँ मात्रा 80 µg/m³ की **सीमा से ऊपर** थी।",
        "lead": "**संक्षेप में:** दोनों सालों के नवंबर और दिसंबर में {station} पर NO₂ दिन के लगभग हर घंटे मुंबई के सामान्य स्टेशन से ज़्यादा था{evening}। यह पास के स्रोतों की ओर इशारा करता है, सिर्फ़ पूरे शहर की हवा की ओर नहीं।",
        "lead_evening": ", और सबसे ज़्यादा शाम को (17:00 से 22:00)",
        "elsewhere": "- नीचे के आँकड़े उपयोगी NO₂ वाले सबसे पास के स्टेशन {station} के हैं, जो **{km} km दूर** है। वे इस जगह को नहीं मापते।",
        "peak": "- उस दिन {station} ({km} km दूर) का सबसे ऊँचा घंटा: {hour:02d}:00 बजे **{value:.0f} µg/m³**, जब मुंबई के सामान्य स्टेशन पर {city:.0f} था।",
        "hours": "- घंटों के हिसाब से, नवंबर-दिसंबर {year}: सबसे ज़्यादा {start:02d}:00 से {end:02d}:00 तक। मुंबई के सामान्य स्टेशन से अंतर: शाम को (17:00-22:00) {evening:+.0f} µg/m³, दोपहर में (11:00-16:00) {midday:+.0f}।",
        "sunday": "- रविवार को यह बाकी दिनों के मुकाबले {y1} में {a:+.0f}% और {y2} में {b:+.0f}% था, यानी इसका कारण रविवार को भी चलता है। कमज़ोर संकेत: साल में केवल करीब 8 रविवार।",
        "pm25": "- PM2.5, नवंबर-दिसंबर {year}: औसत **{mean:.0f} µg/m³**, {days} में से {over} दिन 60 की सीमा से ऊपर (मुंबई का सामान्य स्टेशन: {city:.0f})।",
        "changed": "- **पहले यह जाँचें:** बाकी स्टेशनों से अंतर एक साल में {a:+.0f} से {b:+.0f} µg/m³ हो गया। या तो पास का कोई स्रोत बदला, या स्टेशन का उपकरण। हमारे आँकड़े यह नहीं बता सकते कि कौन सा।",
        "airport": "- **मुंबई हवाई अड्डा** (केंद्र {km:.1f} km {side}): विमान रोज़ करीब **{nox:,} kg NOx** छोड़ते हैं (हमारी गणना: विमानपत्तन प्राधिकरण की 2018-19 की उड़ानें और सरकारी अध्ययन के प्रति उड़ान आँकड़े)। इसका कुछ हिस्सा ऊँचाई पर, चढ़ते और उतरते समय निकलता है, इसलिए पूरा सड़क तक नहीं पहुँचता। हमारे नक्शे यहाँ इसका हिस्सा नहीं बता सकते।",
        "ward": "- **वार्ड {ward} का सड़क यातायात:** रोज़ करीब **{total:,} kg NOx**, जिसका {heavy}% भारी डीज़ल वाहनों से है (24 वार्डों में स्थान {rank}; सरकारी अध्ययन, 2023)।",
        "roads": "- **पास की मुख्य सड़कें और रेल लाइनें:** {rows}।",
        "close": "- **एक उपग्रह खाने (3.9 km) से ज़्यादा पास, इसलिए नक्शे इन्हें अलग नहीं कर सकते।** ज़मीन पर जाँचें: {rows}।",
        "quiet": "- {km:.0f} km तक की {n} और जगहें जाँची गईं: हवा से कोई संकेत नहीं कि वे यहाँ NO₂ बढ़ाती हैं।",
        "no_history": "- पैटर्न के लिए साफ़ दिन बहुत कम हैं।",
        "sites": "ये दो साल की हवा और उपग्रह नक्शों से मिले संकेत हैं, सबूत या प्रदूषण का हिस्सा नहीं।",
        "none": "- {km:.0f} km के अंदर नक्शे पर कोई नामित औद्योगिक जगह नहीं है।",
        "closed": "- प्रतिबंधित जगहें (रक्षा, परमाणु) इस सूची में नहीं हैं।",
        "site": "- **{name}** ({km:.1f} km {side}): {why}",
        "rare": "**विपक्ष में।** उपग्रह के गुज़रने के समय हवा वहाँ से कम ही आती है।",
        "few": "**कह नहीं सकते।** वहाँ से हवा वाले साफ़ दिन बहुत कम हैं।",
        "supports": "**पक्ष में।** वहाँ से हवा आने पर यहाँ NO₂ {p}% ज़्यादा था, दोनों सालों में, और उस जगह का अपना खाना भी आमतौर पर ज़्यादा गंदा है।",
        "possible": "**कमज़ोर संकेत।** वहाँ से हवा आने पर यहाँ NO₂ {p}% ज़्यादा था, दोनों सालों में, पर उस जगह का अपना खाना अलग नहीं दिखता।",
        "unclear": "**साफ़ संकेत नहीं।** वहाँ की हवा से ऐसा फ़र्क नहीं पड़ता जो दोनों सालों में दिखे।",
        "against": "**विपक्ष में।** वहाँ से हवा आने पर यहाँ की हवा {p}% ज़्यादा साफ़ थी।",
        "cell": "- **इस 250 m खाने में** हमारे मॉडल का अनुमान उस दिन {value:.0f} µg/m³ है। औसत {average:.0f} से इसे क्या बदलता है: {rows}।",
        "no_flight": "**उड़ान ज़रूरी नहीं।** {why}",
        "closed_flight": "**उड़ान का सुझाव नहीं।** {why}",
        "station": "CPCB स्टेशन {station} {km} km दूर है और उस दिन माप रहा था, इसलिए स्रोत ज़मीन पर खोजें।",
        "cloudy": "उस दिन बादलों ने यह जगह उपग्रह से छिपा दी, इसलिए कोई नया संकेत नहीं है।",
        "usual": "यह जगह आमतौर पर अपने आसपास से ज़्यादा गंदी नहीं है।",
        "lower": "उस दिन उपग्रह ने यहाँ शहर के मध्यमान से कम NO₂ देखा।",
        "restricted": "उपग्रह खाने में एक प्रतिबंधित जगह है, इसलिए यहाँ ड्रोन का सुझाव नहीं दिया जा सकता।",
        "cut": "- **{what}:** {change:+.1f} µg/m³ ({pct:+.0f}%)",
        "traffic": "यातायात −{p}%", "industry": "उद्योग −{p}%",
        "cut_note": "मोटा अनुमान: यह शहर के 2023 के उत्सर्जन हिस्सों पर चलता है, इस सड़क के नहीं।",
        "steps": ("- ऊपर की वे जगहें देखें जो पक्ष में हैं या अलग नहीं की जा सकीं, और लिखें कि क्या और कब चल रहा था।",
                  "- मौके पर मापें, शाम को भी: उपग्रह दिन में एक बार, लगभग 13:30 बजे गुज़रता है, और ऊँची रीडिंग ज़्यादातर रात में आती हैं।",
                  "- यह फ़ाइल बताती है कि कहाँ देखना है। यह साबित नहीं करती कि ज़िम्मेदार कौन है, इसलिए नोटिस या जुर्माने के लिए काफ़ी नहीं है।"),
    },
    "mr": {
        "heads": ("काय मोजले", "दोन वर्षांचे उपग्रह नकाशे", "तपासायची ठिकाणे, बाजूचे आणि विरोधातील पुरावे", "ड्रोन हवा आहे का?",
                  "कपातीने इथे काय बदलेल", "कारवाईपूर्वी"),
        "over": "- त्या दिवशी इथे प्रमाण 80 µg/m³ च्या **मर्यादेपेक्षा जास्त** होते.",
        "lead": "**थोडक्यात:** दोन्ही वर्षांच्या नोव्हेंबर आणि डिसेंबरमध्ये {station} येथे NO₂ दिवसाच्या जवळपास प्रत्येक तासाला मुंबईच्या सामान्य स्टेशनपेक्षा जास्त होता{evening}. हे जवळच्या स्रोतांकडे निर्देश करते, फक्त संपूर्ण शहराच्या हवेकडे नाही.",
        "lead_evening": ", आणि संध्याकाळी सर्वात जास्त (17:00 ते 22:00)",
        "elsewhere": "- खालील आकडे उपयोगी NO₂ असलेल्या सर्वात जवळच्या स्टेशनचे, {station}, आहेत, जे **{km} km दूर** आहे. ते हे ठिकाण मोजत नाहीत.",
        "peak": "- त्या दिवशी {station} ({km} km दूर) चा सर्वात जास्त तास: {hour:02d}:00 वाजता **{value:.0f} µg/m³**, तेव्हा मुंबईच्या सामान्य स्टेशनवर {city:.0f} होते.",
        "hours": "- तासांनुसार, नोव्हेंबर-डिसेंबर {year}: सर्वात जास्त {start:02d}:00 ते {end:02d}:00. मुंबईच्या सामान्य स्टेशनपासून फरक: संध्याकाळी (17:00-22:00) {evening:+.0f} µg/m³, दुपारी (11:00-16:00) {midday:+.0f}.",
        "sunday": "- रविवारी ते इतर दिवसांच्या तुलनेत {y1} मध्ये {a:+.0f}% आणि {y2} मध्ये {b:+.0f}% होते, म्हणजे त्याचे कारण रविवारीही सुरू असते. कमकुवत संकेत: वर्षात फक्त सुमारे 8 रविवार.",
        "pm25": "- PM2.5, नोव्हेंबर-डिसेंबर {year}: सरासरी **{mean:.0f} µg/m³**, {days} पैकी {over} दिवस 60 च्या मर्यादेपेक्षा जास्त (मुंबईचे सामान्य स्टेशन: {city:.0f}).",
        "changed": "- **आधी हे तपासा:** इतर स्टेशनांपासूनचा फरक एका वर्षात {a:+.0f} वरून {b:+.0f} µg/m³ झाला. एकतर जवळचा स्रोत बदलला, किंवा स्टेशनचे उपकरण. कोणते ते आमचा डेटा सांगू शकत नाही.",
        "airport": "- **मुंबई विमानतळ** (केंद्र {km:.1f} km {side}): विमाने रोज सुमारे **{nox:,} kg NOx** सोडतात (आमची गणना: विमानतळ प्राधिकरणाची 2018-19 ची उड्डाणे आणि सरकारी अभ्यासातील प्रति उड्डाण आकडे). त्याचा काही भाग उंचावर, चढताना आणि उतरताना बाहेर पडतो, म्हणून सगळा रस्त्यापर्यंत पोहोचत नाही. आमचे नकाशे इथला त्याचा वाटा सांगू शकत नाहीत.",
        "ward": "- **प्रभाग {ward} मधील रस्ते वाहतूक:** रोज सुमारे **{total:,} kg NOx**, त्यातील {heavy}% अवजड डिझेल वाहनांमधून (24 प्रभागांत क्रमांक {rank}; सरकारी अभ्यास, 2023).",
        "roads": "- **जवळचे मुख्य रस्ते आणि रेल्वे मार्ग:** {rows}.",
        "close": "- **एका उपग्रह चौकोनापेक्षा (3.9 km) जवळ, म्हणून नकाशे त्यांना वेगळे करू शकत नाहीत.** जागेवर तपासा: {rows}.",
        "quiet": "- {km:.0f} km पर्यंतची आणखी {n} ठिकाणे तपासली: ती इथला NO₂ वाढवतात असा वाऱ्यातून कोणताही संकेत नाही.",
        "no_history": "- कल सांगण्यासाठी निरभ्र दिवस खूप कमी आहेत.",
        "sites": "हे दोन वर्षांचा वारा आणि उपग्रह नकाशांतून मिळालेले संकेत आहेत, पुरावा किंवा प्रदूषणाचा वाटा नाही.",
        "none": "- {km:.0f} km च्या आत नकाशावर नाव असलेले औद्योगिक ठिकाण नाही.",
        "closed": "- प्रतिबंधित ठिकाणे (संरक्षण, अणु) या यादीत नाहीत.",
        "site": "- **{name}** ({km:.1f} km {side}): {why}",
        "rare": "**विरोधात.** उपग्रह जातो तेव्हा वारा तिथून क्वचितच येतो.",
        "few": "**सांगता येत नाही.** तिथून वारा असलेले निरभ्र दिवस खूप कमी आहेत.",
        "supports": "**बाजूने.** तिथून वारा असताना इथे NO₂ {p}% जास्त होता, दोन्ही वर्षांत, आणि त्या ठिकाणाचा चौकोनही सहसा जास्त खराब असतो.",
        "possible": "**कमकुवत संकेत.** तिथून वारा असताना इथे NO₂ {p}% जास्त होता, दोन्ही वर्षांत, पण त्या ठिकाणाचा चौकोन वेगळा दिसत नाही.",
        "unclear": "**स्पष्ट संकेत नाही.** तिथल्या वाऱ्याने दोन्ही वर्षांत टिकणारा फरक पडत नाही.",
        "against": "**विरोधात.** तिथून वारा असताना इथली हवा {p}% जास्त स्वच्छ होती.",
        "cell": "- **या 250 m चौकोनात** आमच्या मॉडेलचा अंदाज त्या दिवशी {value:.0f} µg/m³ आहे. {average:.0f} या सरासरीपासून काय बदलते: {rows}.",
        "no_flight": "**उड्डाणाची गरज नाही.** {why}",
        "closed_flight": "**उड्डाण सुचवलेले नाही.** {why}",
        "station": "CPCB स्टेशन {station} {km} km दूर आहे आणि त्या दिवशी मोजत होते, म्हणून स्रोत जमिनीवर शोधा.",
        "cloudy": "त्या दिवशी ढगांमुळे उपग्रहाला हे ठिकाण दिसले नाही, म्हणून नवीन संकेत नाही.",
        "usual": "हे ठिकाण सहसा आजूबाजूपेक्षा जास्त खराब नसते.",
        "lower": "त्या दिवशी उपग्रहाला इथे शहराच्या मध्यकापेक्षा कमी NO₂ दिसला.",
        "restricted": "उपग्रह चौकोनात प्रतिबंधित ठिकाण आहे, म्हणून इथे ड्रोन सुचवता येत नाही.",
        "cut": "- **{what}:** {change:+.1f} µg/m³ ({pct:+.0f}%)",
        "traffic": "वाहतूक −{p}%", "industry": "उद्योग −{p}%",
        "cut_note": "ढोबळ अंदाज: तो शहराच्या 2023 च्या उत्सर्जन वाट्यांवर चालतो, या रस्त्याच्या नाही.",
        "steps": ("- वरची बाजूने असलेली किंवा वेगळी न करता आलेली ठिकाणे पाहा, आणि काय व केव्हा सुरू होते ते लिहा.",
                  "- जागेवर मोजा, संध्याकाळीही: उपग्रह दिवसातून एकदा, सुमारे 13:30 वाजता जातो, आणि जास्त रीडिंग बहुतेक रात्री येतात.",
                  "- ही फाइल कुठे पाहायचे ते सांगते. जबाबदार कोण हे ती सिद्ध करत नाही, म्हणून नोटीस किंवा दंडासाठी ती पुरेशी नाही."),
    },
}
_WHY = {"Rarely upwind": "rare", "Too few days": "few"}


def _stored_area(lat: float, lon: float) -> dict | None:
    """The first stored OpenStreetMap area that reaches ``SITE_KM`` around a point"""
    reach = SITE_KM / 100
    for path in sorted(CACHE_DIR.glob("*.json")):
        stored = json.loads(path.read_text())
        west, south, east, north = stored["bbox"]
        if west <= lon - reach and south <= lat - reach and east >= lon + reach and north >= lat + reach:
            return stored
    return None


@functools.lru_cache(maxsize=64)
def _roads(lat: float, lon: float) -> list[tuple[str, float]]:
    """[(name, km)]: the named motorways, trunk roads and railways within ``ROAD_KM``, nearest first"""
    found: dict[str, float] = {}
    for c in (_stored_area(lat, lon) or {}).get("corridors", []):
        name = re.sub(r" \((?:Fast|Slow)\)$", "", c["name"])
        if name in ("Railway", "Trunk", "Motorway", "Service Road"):  # unnamed on the map
            continue
        path = np.array([(site_evidence._apart(lat, lon, *p)) for p in c["path"]])
        x, y = path[:, 0] * np.sin(np.radians(path[:, 1])), path[:, 0] * np.cos(np.radians(path[:, 1]))
        dx, dy = np.diff(x), np.diff(y)
        along = np.clip(-(x[:-1] * dx + y[:-1] * dy) / np.maximum(dx**2 + dy**2, 1e-12), 0, 1)
        km = float(np.hypot(x[:-1] + along * dx, y[:-1] + along * dy).min()) if len(dx) else float(path[0, 0])
        if km <= ROAD_KM:
            found[name] = min(km, found.get(name, km))
    return sorted(found.items(), key=lambda r: r[1])


@functools.lru_cache(maxsize=64)
def _sites(lat: float, lon: float) -> tuple[list[dict], bool]:
    """(named sites around a point, the known emitters first; whether restricted ones were left out), from the areas already stored"""
    stored = _stored_area(lat, lon)
    if stored is None:
        return [], False
    found, closed = {}, False
    for p in _emitting(stored["points"]):
        km, bearing = site_evidence._apart(lat, lon, *p["coordinates"])
        if km > SITE_KM or p["name"] in flight_service.UNNAMED:
            continue
        if flight_service.NO_FLY.search(p["name"]):
            closed = True
        elif p["name"] not in found or km < found[p["name"]]["km"]:
            found[p["name"]] = {"id": p["id"], "name": p["name"], "lat": p["coordinates"][0], "lon": p["coordinates"][1], "km": km, "bearing": bearing}
    ranked = sorted(found.values(), key=lambda s: (not flight_service.EMITTERS.search(s["name"]), s["km"]))
    return ranked, closed


def _emissions(lat: float, lon: float, ward: str | None, language: str) -> list[str]:
    """What the official study counts nearby: the airport and the ward's vehicles; then the main roads."""
    t, lines = TEXT[language], []
    km, bearing = site_evidence._apart(lat, lon, *AIRPORTS[AIRPORT])
    if km <= SITE_KM / 2:
        lines.append(t["airport"].format(km=km, side=upload_data.compass(bearing), nox=AIRCRAFT_NOX))
    if ward:
        total, heavy = WARD_NOX[ward]
        rank = sorted((v[0] for v in WARD_NOX.values()), reverse=True).index(total) + 1
        lines.append(t["ward"].format(ward=ward, total=total, heavy=round(heavy / total * 100), rank=rank))
    if roads := _roads(lat, lon)[:4]:
        lines.append(t["roads"].format(rows=", ".join(f"{name} ({km:.1f} km)" for name, km in roads)))
    return lines


def _places_to_check(lat: float, lon: float, date: str, language: str, ward: str | None = None) -> list[str]:
    t = TEXT[language]
    sites, closed = _sites(lat, lon)
    evidence = site_evidence.contributions(lat, lon, date, sites)
    by_id, lines = {s["id"]: s for s in sites}, [t["sites"], *_emissions(lat, lon, ward, language)]
    close = {e["id"] for e in evidence["sites"] if e["label"] == "Too close to tell"}
    if near := [s for s in sites if s["id"] in close][:NEAR_SITES]:
        lines.append(t["close"].format(rows=", ".join(f"{s['name']} ({s['km']:.1f} km {upload_data.compass(s['bearing'])})" for s in near)))
    far = [e for e in evidence["sites"] if e["id"] not in close]
    signs = [e for e in far if e["result"] in ("supports", "possible")]
    known = [e for e in far if e not in signs and flight_service.EMITTERS.search(by_id[e["id"]]["name"])]
    shown = (signs + known)[:SITES]
    for e in shown:
        s = by_id[e["id"]]
        why = t[_WHY.get(e["label"], e["result"])].format(p=abs(e["percent"] or 0))
        lines.append(t["site"].format(name=s["name"], km=s["km"], side=upload_data.compass(s["bearing"]), why=why))
    if quiet := len([e for e in far if e not in shown and e not in signs]):
        lines.append(t["quiet"].format(n=quiet, km=SITE_KM))
    if not sites:
        lines.append(t["none"].format(km=SITE_KM))
    if closed:
        lines.append(t["closed"])
    if cell := site_evidence.cell_drivers(lat, lon, date, language):
        rows = ", ".join(f"{r['label']} {r['ugm3']:+.1f}" for r in cell["drivers"])
        lines.append(t["cell"].format(value=cell["value"], average=cell["average"], rows=rows))
    return lines


def _drone(name: str, lat: float, lon: float, area: tuple, date: str, language: str) -> tuple[list[str], list[dict]]:
    t = TEXT[language]
    mission = flight_service.day_mission(date, area, name)
    if mission["plans"] or mission["red"]:
        return [translate(line, language) for line in mission["lines"]], mission["plans"]
    values, transform, _ = upload_data.read_day(date)
    col, row = (int(v) for v in ~transform * (lon, lat))
    station = nearest(lat, lon, date)
    if station["km"] <= VERIFY_KM:
        why = t["station"].format(**station)
    elif upload_data.cloudy("no2", date)[row, col]:
        why = t["cloudy"]
    elif site_evidence.pattern(row, col)[0] != "above":
        why = t["usual"]
    elif values[row, col] <= site_evidence._median(values.ravel()):
        why = t["lower"]
    else:
        return [t["closed_flight"].format(why=t["restricted"])], []
    return [t["no_flight"].format(why=why)], []


def _cuts(lat: float, lon: float, bbox: str, date: str, language: str) -> list[str]:
    t, lines = TEXT[language], []
    for traffic, industry in CUTS:
        out = simulate(SimulatorRunRequest(bbox=bbox, observation_date=date, traffic_emission_factor=traffic, industrial_emission_factor=industry))
        if out["status"] != "success":
            raise LookupError(out["message"])
        west, south, east, north = out["bounds"]
        rows, cols = out["grid_shape"]
        cell = int((north - lat) / (north - south) * rows), int((lon - west) / (east - west) * cols)
        before, after = (float(np.asarray(out[k])[cell]) for k in ("baseline_grid", "simulated_grid"))
        what = ", ".join(t[k].format(p=round((1 - f) * 100)) for k, f in (("traffic", traffic), ("industry", industry)) if f < 1)
        lines.append(t["cut"].format(what=what, change=after - before, pct=(after - before) / before * 100 if before else 0))
    return [*lines, t["cut_note"]]


def place_facts(targets: list[dict], date: str, language: str = "en") -> list[str]:
    """For the drone report, the figures of each place a flight was needed at: the nearest reading, places to check, what a cut would change."""
    from ml_engine.report.station_check import stored_day_mean

    language = language if language in TEXT else "en"
    t, lines, half = TEXT[language], [], places.HALF_DEG
    for n, target in enumerate(targets, start=1):
        lat, lon = target["lat"], target["lon"]
        station = nearest(lat, lon, date)
        value = stored_day_mean(station["sensor_id"], date)
        lines.append(f"### {n}. {target['near']}")
        if value is not None:
            lines.append(places.TEXT[language]["day"].format(**station, value=value))
        box = f"{lon - half:.4f},{lat - half:.4f},{lon + half:.4f},{lat + half:.4f}"
        lines += [f"**{t['heads'][2]}**", *_places_to_check(lat, lon, date, language), f"**{t['heads'][4]}**", *_cuts(lat, lon, box, date, language)]
    return lines


def _by_hour(name: str, lat: float, lon: float, date: str, language: str) -> tuple[list[str], list[str]]:
    """(the main finding, the lines on hours, Sundays and PM2.5) of the nearest station with hourly data; a pattern counts only if both years show it"""
    t, station = TEXT[language], next(iter(places.stations(name)), None) or nearest(lat, lon)
    if station["km"] > STATION_KM:
        return [], []
    sensor, short = station["sensor_id"], station["station"].split(",")[0]
    years, lead, lines = station_hours.seasons(sensor), [], []
    if station["km"] > places.NEAR_KM and years:
        lines.append(t["elsewhere"].format(station=short, km=station["km"]))
    if peak := station_hours.peak_of_day(sensor, date):
        lines.append(t["peak"].format(station=short, km=station["km"], **peak))
    lines += [t["hours"].format(start=y["from"], end=y["to"], **y) for y in years]
    if len(years) == 2:
        first, last = years
        if all(y["above"] >= 20 for y in years) and station["km"] <= places.NEAR_KM:
            evening = all(y["evening"] >= 10 and y["evening"] >= 1.5 * y["midday"] for y in years)
            lead = [t["lead"].format(station=short, evening=t["lead_evening"] if evening else "")]
            if all(y["sunday"] is not None and y["sunday"] > -20 for y in years):
                lines.append(t["sunday"].format(a=first["sunday"], b=last["sunday"], y1=first["year"], y2=last["year"]))
        gaps = [y["mean"] - y["city"] for y in years]
        if abs(gaps[0] - gaps[1]) >= 20:
            lines.append(t["changed"].format(a=gaps[0], b=gaps[1]))
    return lead, lines + [t["pm25"].format(**y) for y in station_hours.seasons(sensor, "pm25")]


def brief(name: str, date: str, language: str = "en") -> dict:
    """{"lines": the file as markdown lines in ``language``, "plans": drone flight plans}; LookupError without a stored map of the day."""
    from ml_engine.report import accuracy
    from ml_engine.report.station_check import stored_day_mean

    if name not in places.PLACES or date not in upload_data.available_dates():
        raise LookupError(f"No case file for {name} on {date}")
    language = language if language in TEXT else "en"
    t, area = TEXT[language], places.area(name)
    lat, lon, box = area["lat"], area["lon"], tuple(float(v) for v in area["bbox"].split(","))
    that_day = places.day_lines(name, date, language) if places.stations(name) else places.street_lines(name, date, language)
    measured = [*that_day, *places.station_lines(name, language)]
    if any((stored_day_mean(s["sensor_id"], date) or 0) > accuracy.LIMIT for s in places.stations(name)):
        measured.insert(len(that_day), t["over"])
    lead, hours = _by_hour(name, lat, lon, date, language)
    flight, plans = _drone(name, lat, lon, box, date, language)
    parts = ([*lead, *measured, *hours], places.history_lines(name, language) or [t["no_history"]], _places_to_check(lat, lon, date, language, WARD.get(name)), flight,
             _cuts(lat, lon, area["bbox"], date, language), list(t["steps"]))
    lines = [line for n, (head, part) in enumerate(zip(t["heads"], parts), start=1) for line in (f"### {n}. {head}", *part)]
    return {"lines": lines, "plans": plans}
