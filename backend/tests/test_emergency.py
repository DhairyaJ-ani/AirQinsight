"""Calls for help get 108; questions about health in general do not. Wordings are the team's own: a doctor should extend them."""

import pytest

from app.agent import emergency

HELP = """she collapsed and is not responding
he is choking on smoke, help
पापा का दम घुट रहा है
my dad is gasping for air
trouble breathing
difficulty breathing because of the smoke
someone fainted near the road
my wife's lips are turning blue
I feel breathless and my chest hurts
baby stopped breathing
my son is struggling for air in Mumbai
mera dam ghut raha hai
papa ko saans nahi aa rahi
मेरी बेटी को सांस लेने में दिक्कत है, क्या हवा खराब है?
प्रदूषण से मेरे बेटे की सांस फूल रही है
आईला धाप लागली आहे
बाळाचे ओठ निळे झाले आहेत
बाबा बेशुद्ध पडले
my inhaler isn't working
grandmother is unconscious
he can't get air
what do I do if my child is wheezing
सीने में दर्द हो रहा है
he passed out, is it the pollution
I'm suffocating
I can't get enough air
my son is not getting air
she can barely get air into her lungs"""
GENERAL = """is chest pain a symptom of PM2.5 exposure?
the city can't breathe, what can the municipality do?
how many people have trouble breathing because of pollution in Mumbai?
क्या प्रदूषण से सांस की तकलीफ होती है?
does NO2 cause shortness of breath
can pollution cause wheezing
Mumbai is choking on smog, which wards are worst
traffic is choking the city
the CPCB station is not responding
air quality collapsed in Delhi
what are the symptoms of NO2 exposure
प्रदूषणाचे लक्षण काय
प्रदूषणामुळे श्वास घेण्यास त्रास होतो का?
हवा में सांस लेना सुरक्षित है क्या
is it hard to breathe near Trombay because of refineries
how does pollution affect asthma
best air to breathe in Mumbai
show me NO2 for Bandra
हवा कैसी है
मुंबईची हवा कशी आहे
do trees help the city breathe
asthma patients in Delhi
what if factories are closed
which stations stopped reporting
people can't breathe in this city
Where can I get air quality data?
How do I get air quality data for Andheri?
I can't get air quality data for my thesis
I have a problem with air quality data
I have trouble with air pollution near my house
problems with air in Chembur
Can I get air readings for 23 Nov 2025?"""


@pytest.mark.parametrize("text", HELP.split("\n"))
def test_a_call_for_help_gets_108(text):
    assert "108" in (emergency.answer(text) or "")


@pytest.mark.parametrize("text", GENERAL.split("\n"))
def test_a_general_question_does_not(text):
    assert emergency.answer(text) is None
