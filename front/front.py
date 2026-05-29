import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
from mysite.front.emotional_front import emotion_check
from mysite.front.env_front import env_check
from mysite.front.gtzan_front import gtzan_check
from mysite.front.speech_front import audio_check
from mysite.front.urban_front import urban_check
from mysite.front.animals_front import animals_check



with st.sidebar:
    name = st.radio('Deep Learning Models Audio', ['Info', 'Emotional', 'EnvSound', 'Gtzan', 'SpeechCommands', 'Urban', 'Animals'])

if name == 'Info':
    st.title('Welcome')
    st.text('Emotional - Emotional')
    st.text('EnvSound - EnvSound')
    st.text('Gtzan - Gtzan')
    st.text('SpeechCommands - SpeechCommands')
    st.text('Urban - Urban')
    st.text('Animals - Animals')


elif name == 'Emotional':
    emotion_check()

elif name == 'EnvSound':
    env_check()

elif name == 'Gtzan':
    gtzan_check()

elif name == 'SpeechCommands':
    audio_check()

elif name == 'Urban':
    urban_check()

elif name == 'Animals':
    animals_check()
