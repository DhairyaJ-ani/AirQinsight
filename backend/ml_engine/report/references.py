"""Papers and laws the reports and the chat point to. Each paper was looked up in the DOI register (Crossref) and each
law read at the linked text on 2 January 2027, the Air and Motor Vehicles Acts also in India Code's 2026 text; nothing here is fetched while the app runs."""

from __future__ import annotations

import re
from urllib.parse import quote
from xml.sax.saxutils import escape

TOPICS = {"india": "Mumbai and India", "method": "Methods", "data": "Data", "sources": "Finding sources from space", "health": "Health"}

# key: (topic, authors, year, title, where, link, what it is useful for)
PAPERS: dict[str, tuple[str, str, int, str, str, str, str]] = {
    "veefkind": ("data", "Veefkind, J.P., Aben, I., McMullan, K., et al.", 2012,
        "TROPOMI on the ESA Sentinel-5 Precursor: A GMES mission for global observations of the atmospheric composition for climate, air quality and ozone layer applications",
        "Remote Sensing of Environment, 120, 70-83", "https://doi.org/10.1016/j.rse.2011.09.027", "the satellite instrument"),
    "vangeffen": ("data", "van Geffen, J., Eskes, H., Compernolle, S., et al.", 2022,
        "Sentinel-5P TROPOMI NO2 retrieval: impact of version v2.2 improvements and comparisons with OMI and ground-based data",
        "Atmospheric Measurement Techniques, 15(7), 2037-2060", "https://doi.org/10.5194/amt-15-2037-2022", "how its NO2 is derived"),
    "verhoelst": ("data", "Verhoelst, T., Compernolle, S., Pinardi, G., et al.", 2021,
        "Ground-based validation of the Copernicus Sentinel-5P TROPOMI NO2 measurements with the NDACC ZSL-DOAS, MAX-DOAS and Pandonia global networks",
        "Atmospheric Measurement Techniques, 14(1), 481-510", "https://doi.org/10.5194/amt-14-481-2021", "how far its NO2 is off"),
    "era5": ("data", "Muñoz-Sabater, J., Dutra, E., Agustí-Panareda, A., et al.", 2021,
        "ERA5-Land: a state-of-the-art global reanalysis dataset for land applications",
        "Earth System Science Data, 13(9), 4349-4383", "https://doi.org/10.5194/essd-13-4349-2021", "the weather data"),
    "geoscf": ("data", "Keller, C.A., Knowland, K.E., Duncan, B.N., et al.", 2021,
        "Description of the NASA GEOS Composition Forecast Modeling System GEOS-CF v1.0",
        "Journal of Advances in Modeling Earth Systems, 13(4), e2020MS002413", "https://doi.org/10.1029/2020ms002413", "the mixing height data"),
    "lamsal": ("method", "Lamsal, L.N., Martin, R.V., van Donkelaar, A., et al.", 2008,
        "Ground-level nitrogen dioxide concentrations inferred from the satellite-borne Ozone Monitoring Instrument",
        "Journal of Geophysical Research: Atmospheres, 113(D16), 2007JD009235", "https://doi.org/10.1029/2007jd009235", "from satellite column to ground level"),
    "lee": ("method", "Lee, H.J., Liu, Y., Chatfield, R.B.", 2023,
        "Neighborhood-scale ambient NO2 concentrations using TROPOMI NO2 data: Applications for spatially comprehensive exposure assessment",
        "Science of The Total Environment, 857, 159342", "https://doi.org/10.1016/j.scitotenv.2022.159342", "the same aim as our map, in another region"),
    "xgboost": ("method", "Chen, T., Guestrin, C.", 2016,
        "XGBoost: A Scalable Tree Boosting System",
        "Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 785-794", "https://doi.org/10.1145/2939672.2939785", "the downscaling model"),
    "forest": ("method", "Breiman, L.", 2001,
        "Random Forests",
        "Machine Learning, 45(1), 5-32", "https://doi.org/10.1023/a:1010933404324", "the cloud-gap model"),
    "shap": ("method", "Lundberg, S.M., Erion, G., Chen, H., et al.", 2020,
        "From local explanations to global understanding with explainable AI for trees",
        "Nature Machine Intelligence, 2(1), 56-67", "https://doi.org/10.1038/s42256-019-0138-9", "how the map's values are explained"),
    "roberts": ("method", "Roberts, D.R., Bahn, V., Ciuti, S., et al.", 2017,
        "Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure",
        "Ecography, 40(8), 913-929", "https://doi.org/10.1111/ecog.02881", "why hidden stations are needed for a fair test"),
    "ploton": ("method", "Ploton, P., Mortier, F., Réjou-Méchain, M., et al.", 2020,
        "Spatial validation reveals poor predictive performance of large-scale ecological mapping models",
        "Nature Communications, 11(1), 4540", "https://doi.org/10.1038/s41467-020-18321-y", "why maps can score too well"),
    "openair": ("method", "Carslaw, D.C., Ropkins, K.", 2012,
        "openair — An R package for air quality data analysis",
        "Environmental Modelling & Software, 27-28, 52-61", "https://doi.org/10.1016/j.envsoft.2011.09.008", "free tools for hours, wind direction and trends"),
    "grange": ("method", "Grange, S.K., Carslaw, D.C., Lewis, A.C., Boleti, E., Hueglin, C.", 2018,
        "Random forest meteorological normalisation models for Swiss PM10 trend analysis",
        "Atmospheric Chemistry and Physics, 18(9), 6223-6239", "https://doi.org/10.5194/acp-18-6223-2018", "how to take the weather out of a trend"),
    "mangaraj": ("india", "Mangaraj, P., Sahu, S.K., Beig, G.", 2024,
        "Development of emission inventory for air quality assessment and mitigation strategies over most populous Indian megacity, Mumbai",
        "Urban Climate, 55, 101928", "https://doi.org/10.1016/j.uclim.2024.101928", "Mumbai's own emission inventory"),
    "kulkarni": ("india", "Kulkarni, M.M.", 2006,
        "Source Apportionment of Human Exposure to Particulates in Mumbai, India",
        "Aerosol and Air Quality Research, 6(3), 281-294", "https://doi.org/10.4209/aaqr.2006.09.0005", "who breathes what in Mumbai (particles, not NO2)"),
    "saw": ("india", "Saw, G.K., Dey, S., Kaushal, H., Lal, K.", 2021,
        "Tracking NO2 emission from thermal power plants in North India using TROPOMI data",
        "Atmospheric Environment, 259, 118514", "https://doi.org/10.1016/j.atmosenv.2021.118514", "power plants seen from the same satellite"),
    "biswal": ("india", "Biswal, A., Katoch, V., Singh, T., et al.", 2025,
        "Changing tropospheric NO2 dynamics across Indian air pollution hotspots",
        "Environmental Pollution, 373, 126160", "https://doi.org/10.1016/j.envpol.2025.126160", "how NO2 changed over India's hotspots"),
    "siddiqui": ("india", "Siddiqui, A., Chauhan, P., Halder, S., Devadas, V., Kumar, P.", 2022,
        "Effect of COVID-19-induced lockdown on NO2 pollution using TROPOMI and ground-based CPCB observations in Delhi NCR, India",
        "Environmental Monitoring and Assessment, 194(10), 714", "https://doi.org/10.1007/s10661-022-10362-8", "this satellite against CPCB stations, in Delhi"),
    "beirle2011": ("sources", "Beirle, S., Boersma, K.F., Platt, U., Lawrence, M.G., Wagner, T.", 2011,
        "Megacity Emissions and Lifetimes of Nitrogen Oxides Probed from Space",
        "Science, 333(6050), 1737-1739", "https://doi.org/10.1126/science.1207824", "city emissions from wind and satellite"),
    "beirle2019": ("sources", "Beirle, S., Borger, C., Dörner, S., et al.", 2019,
        "Pinpointing nitrogen oxide emissions from space",
        "Science Advances, 5(11), eaax9800", "https://doi.org/10.1126/sciadv.aax9800", "single sources from satellite"),
    "goldberg": ("sources", "Goldberg, D.L., Anenberg, S.C., Kerr, G.H., et al.", 2021,
        "TROPOMI NO2 in the United States: A Detailed Look at the Annual Averages, Weekly Cycles, Effects of Temperature, and Correlation With Surface NO2 Concentrations",
        "Earth's Future, 9(4), e2020EF001665", "https://doi.org/10.1029/2020ef001665", "satellite NO2 against ground stations"),
    "anenberg": ("health", "Anenberg, S.C., Mohegh, A., Goldberg, D.L., et al.", 2022,
        "Long-term trends in urban NO2 concentrations and associated paediatric asthma incidence: estimates from global datasets",
        "The Lancet Planetary Health, 6(1), e49-e58", "https://doi.org/10.1016/s2542-5196(21)00255-2", "NO2 and childhood asthma in cities"),
    "debont": ("health", "de Bont, J., Rajiva, A., Mandal, S., et al.", 2025,
        "Synergistic associations of ambient air pollution and heat on daily mortality in India",
        "Environment International, 199, 109426", "https://doi.org/10.1016/j.envint.2025.109426", "air pollution and deaths in Indian cities"),
    "lightgbm": ("method", "Ke, G., Meng, Q., Finley, T., et al.", 2017,
        "LightGBM: A Highly Efficient Gradient Boosting Decision Tree",
        "Advances in Neural Information Processing Systems, 30",
        "https://papers.nips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html", "the model beside XGBoost"),
    "who": ("health", "World Health Organization", 2021, "WHO global air quality guidelines", "World Health Organization, Geneva",
        "https://www.who.int/publications/i/item/9789240034228", "the 25 µg/m³ daily guideline"),
    "naaqs": ("india", "Central Pollution Control Board", 2009, "National Ambient Air Quality Standards, notification B-29016/20/90/PCI-L",
        "Gazette of India, 18 November 2009", "https://leap.unep.org/akn/in/act/2009/b-29016-20-90-pci-l/eng@2009-11-18", "the 80 and 40 µg/m³ limits"),
    "mpcb": ("india", "NEERI and IIT Bombay, for MPCB", 2023, "Air Quality Monitoring, Emission Inventory and Source Apportionment Studies for Ten Cities in the State of Maharashtra: Mumbai City, final report", "Maharashtra Pollution Control Board",
        "https://www.mpcb.gov.in/sites/default/files/inline-files/Final_SA%20%26%20EI%20Report_Mumbai.pdf", "the official emission shares of the city"),
}


def citation(key: str) -> str:
    """The paper as IEEE prints it (ReportLab markup): initials first, title in quotes, journal in italics, vol., no., pp., doi."""
    _, authors, year, title, where, link, _ = PAPERS[key]
    names = [f"{initials.replace('.', '. ').strip()} {family}" for family, initials in re.findall(r"([^,]+), ((?:[A-Z]\.)+)(?:, |$)", authors)]
    if "et al." in authors:  # six authors or more
        who = f"{names[0]} et al."
    else:
        who = " and ".join(names) if len(names) < 3 else f"{', '.join(names[:-1])}, and {names[-1]}"
    place = f"<i>{escape(where)}</i>"
    if m := re.fullmatch(r"(.+?), (\d+(?:-\d+)?)(?:\((\w+)\))?, (\S+)", where):
        journal, volume, issue, pages = m.groups()
        place = f"<i>{escape(journal)}</i>, vol. {volume}, " + (f"no. {issue}, " if issue else "") + (f"pp. {pages}" if "-" in pages else f"Art. no. {pages}")
    elif m := re.fullmatch(r"(Proceedings .+), (\d+-\d+)", where):
        place = f"in <i>{escape(m[1])}</i>, pp. {m[2]}"
    at = f"doi: {link.removeprefix('https://doi.org/')}" if "doi.org" in link else f"[Online]. Available: {link}"
    return f"{escape(who or authors)}, \u201c{escape(title)},\u201d {place}{'' if str(year) in where else f', {year}'}{', ' if 'doi.org' in link else '. '}{escape(at)}"


def search_links(place: str) -> list[tuple[str, str]]:
    """Ready-made searches for newer papers; the reader opens them, the app does not."""
    words = quote(f'"{place}" nitrogen dioxide air pollution', safe="")
    return [("Google Scholar", f"https://scholar.google.com/scholar?q={words}"), ("OpenAlex", f"https://openalex.org/works?search={words}")]


AIR_ACT = "https://leap.unep.org/akn/in/act/1981/14/eng@2023-08-11"
# (provision, link, {language: (what it allows, who can use it)})
LAWS: list[tuple[str, str, dict[str, tuple[str, str]]]] = [
    ("Air Act 1981, s. 24", AIR_ACT, {
        "en": ("Enter and inspect a plant, its equipment and records", "Person empowered by MPCB"),
        "hi": ("संयंत्र, उसके उपकरण और रिकॉर्ड की जाँच के लिए प्रवेश", "MPCB द्वारा अधिकृत व्यक्ति"),
        "mr": ("कारखाना, त्याची उपकरणे आणि नोंदी तपासण्यासाठी प्रवेश", "MPCB ने अधिकार दिलेली व्यक्ती")}),
    ("Air Act 1981, s. 26", AIR_ACT, {
        "en": ("Take samples from a chimney or outlet. Results count in court only if this section's procedure is followed", "MPCB or its empowered officer"),
        "hi": ("चिमनी या निकास से नमूना लेना। नतीजे अदालत में तभी मान्य हैं जब इसी धारा की प्रक्रिया अपनाई जाए", "MPCB या उसका अधिकृत अधिकारी"),
        "mr": ("चिमणी किंवा निर्गमातून नमुना घेणे. याच कलमाची पद्धत पाळली तरच निकाल न्यायालयात ग्राह्य धरला जातो", "MPCB किंवा त्याने अधिकार दिलेला अधिकारी")}),
    ("Air Act 1981, s. 21, 22", AIR_ACT, {
        "en": ("Check the plant's consent (s. 21) and that it stays within its emission standard (s. 22)", "MPCB"),
        "hi": ("संयंत्र की सहमति (धारा 21) और उत्सर्जन मानक का पालन (धारा 22) जाँचना", "MPCB"),
        "mr": ("कारखान्याची संमती (कलम 21) आणि उत्सर्जन मानकाचे पालन (कलम 22) तपासणे", "MPCB")}),
    ("Air Act 1981, s. 31A", AIR_ACT, {
        "en": ("Give written directions, including closure or stopping electricity or water", "MPCB or CPCB"),
        "hi": ("लिखित निर्देश देना, जिसमें बंद कराना या बिजली-पानी रोकना शामिल है", "MPCB या CPCB"),
        "mr": ("लेखी निर्देश देणे, त्यात बंद करणे किंवा वीज-पाणी थांबवणे येते", "MPCB किंवा CPCB")}),
    ("Air Act 1981, s. 37, 39A", AIR_ACT, {
        "en": ("Penalty of Rs 10,000 to Rs 15 lakh, plus Rs 10,000 for each further day, for breaking s. 22 or a s. 31A direction", "Adjudicating officer, not the inspector"),
        "hi": ("धारा 22 या 31A के निर्देश के उल्लंघन पर रु 10,000 से रु 15 लाख दंड, और हर अगले दिन रु 10,000", "न्यायनिर्णायक अधिकारी, निरीक्षक नहीं"),
        "mr": ("कलम 22 किंवा 31A च्या निर्देशाच्या उल्लंघनासाठी रु 10,000 ते रु 15 लाख दंड, आणि पुढील प्रत्येक दिवसाला रु 10,000", "न्यायनिर्णय अधिकारी, निरीक्षक नाही")}),
    ("Environment (Protection) Act 1986, s. 5", "https://qps.nhsrcindia.org/sites/default/files/2022-01/Environment%20Protection%20Act%2C%201986.pdf", {
        "en": ("Give directions, including closure", "Central Government, or whoever it has delegated this to (s. 23)"),
        "hi": ("निर्देश देना, जिसमें बंद कराना शामिल है", "केंद्र सरकार, या जिसे उसने यह अधिकार सौंपा हो (धारा 23)"),
        "mr": ("निर्देश देणे, त्यात बंद करणे येते", "केंद्र सरकार, किंवा ज्याला तिने हा अधिकार सोपवला आहे (कलम 23)")}),
    ("Motor Vehicles Act 1988, s. 190(2)", "https://indiacode.gov.in/act/2bbbcc40-38f1-4b15-ae94-646b85db4ee7", {
        "en": ("Act against vehicles that break the air-pollution standard", "Traffic police, transport department"),
        "hi": ("वायु प्रदूषण मानक तोड़ने वाले वाहनों पर कार्रवाई", "यातायात पुलिस, परिवहन विभाग"),
        "mr": ("वायुप्रदूषण मानक मोडणाऱ्या वाहनांवर कारवाई", "वाहतूक पोलीस, परिवहन विभाग")}),
    ("Motor Vehicles Act 1988, s. 115", "https://indiacode.gov.in/act/2bbbcc40-38f1-4b15-ae94-646b85db4ee7", {
        "en": ("Restrict vehicles on a road or in an area. Its grounds are public safety or convenience, so take legal advice first", "State Government or authorised authority"),
        "hi": ("किसी सड़क या क्षेत्र में वाहनों पर रोक। इसका आधार जन सुरक्षा या सुविधा है, इसलिए पहले कानूनी सलाह लें", "राज्य सरकार या अधिकृत प्राधिकारी"),
        "mr": ("रस्त्यावर किंवा भागात वाहनांवर निर्बंध. याचा आधार सार्वजनिक सुरक्षा किंवा सोय आहे, म्हणून आधी कायदेशीर सल्ला घ्या", "राज्य सरकार किंवा अधिकृत प्राधिकरण")}),
    ("BMC guidelines, 25 October 2023", "https://portal.mcgm.gov.in/irj/go/km/docs/documents/Environment/Resources/Guidelines%20for%20Air%20Pollution%20Mitigation%20%20-%20MGC-F-1102%20DTD.25.10.2023.pdf", {
        "en": ("Dust rules for building sites: sheets, covers, sprinkling. This is about dust, not NO2", "BMC ward office"),
        "hi": ("निर्माण स्थलों के लिए धूल के नियम: चादर, ढकना, पानी का छिड़काव। यह धूल के लिए है, NO2 के लिए नहीं", "BMC वार्ड कार्यालय"),
        "mr": ("बांधकाम स्थळांसाठी धुळीचे नियम: पत्रे, झाकणे, पाणी फवारणी. हे धुळीसाठी आहे, NO2 साठी नाही", "BMC विभाग कार्यालय")}),
]
LAW_NOTES = {
    "en": ["The 24-hour limit must be met 98% of the time in a year. It may be exceeded 2% of the time, but not on two days of monitoring in a row (NAAQS 2009). One high day is a reason to look, not yet a breach.",
           "Satellite maps and this note are not legal evidence against a unit. That needs a sample taken under s. 26.",
           "The Bombay High Court is hearing Mumbai's air pollution on its own motion (PIL 3 of 2023). Check its latest orders.",
           "This is a guide to the law, not legal advice. Check the current text with your legal cell before acting."],
    "hi": ["24 घंटे की सीमा का साल में 98% समय पालन होना चाहिए। 2% समय यह पार हो सकती है, पर लगातार दो निगरानी दिनों में नहीं (NAAQS 2009)। एक दिन का ऊँचा स्तर जाँच का कारण है, अभी उल्लंघन नहीं।",
           "उपग्रह नक्शे और यह नोट किसी इकाई के ख़िलाफ़ कानूनी सबूत नहीं हैं। उसके लिए धारा 26 के तहत लिया गया नमूना चाहिए।",
           "बॉम्बे हाई कोर्ट मुंबई के वायु प्रदूषण पर स्वतः संज्ञान से सुनवाई कर रहा है (PIL 3/2023)। उसके ताज़ा आदेश देखें।",
           "यह कानून की ओर मार्गदर्शन है, कानूनी सलाह नहीं। कार्रवाई से पहले अपने विधि कक्ष से मौजूदा पाठ जाँच लें।"],
    "mr": ["24 तासांची मर्यादा वर्षातील 98% वेळ पाळली गेली पाहिजे. 2% वेळ ती ओलांडली जाऊ शकते, पण सलग दोन मोजणी दिवशी नाही (NAAQS 2009). एका दिवसाची जास्त पातळी हे तपासणीचे कारण आहे, अजून उल्लंघन नाही.",
           "उपग्रह नकाशे आणि ही टीप एखाद्या कारखान्याविरुद्ध कायदेशीर पुरावा नाही. त्यासाठी कलम 26 नुसार घेतलेला नमुना लागतो.",
           "मुंबई उच्च न्यायालय मुंबईच्या वायुप्रदूषणावर स्वतःहून सुनावणी घेत आहे (PIL 3/2023). त्याचे ताजे आदेश पाहा.",
           "हे कायद्याकडे मार्गदर्शन आहे, कायदेशीर सल्ला नाही. कारवाईपूर्वी तुमच्या विधी कक्षाकडून सध्याचा मजकूर तपासा."],
}
