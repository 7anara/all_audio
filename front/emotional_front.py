import streamlit as st
import requests


def emotion_check():
    st.title('RAVDESS Emotional')
    api_url = 'http://127.0.0.1:8000/emotional'

    st.subheader('Choose mode')
    mode = st.radio('', ['Upload', 'Microphone'])

    if mode == 'Upload':
        st.subheader('Upload Audio')
        file = st.file_uploader('Choose audio', type=['wav', 'mp3', 'ogg', 'flac', 'm4a'])

        if file is not None:
            st.audio(file)

            if st.button('Predict'):
                try:
                    files = {'file': (file.name, file.getvalue(), file.type)}
                    response = requests.post(api_url, files=files, timeout=10)

                    if response.status_code == 200:
                        result = response.json()
                        st.success(f'Class: {result["class"]}')
                        st.write(f'Index: {result["index"]}')
                    else:
                        st.error(f'Ошибка: {response.status_code}')
                except requests.exceptions.RequestException:
                    st.error('Не удалось подключиться к API')

    if mode == 'Microphone':
        st.subheader('Record Audio')
        audio_value = st.audio_input('Record your voice')

        if audio_value is not None:
            st.audio(audio_value)

            if st.button('Predict from microphone'):
                try:
                    files = {'file': ('recorded_audio.wav', audio_value.getvalue(), 'audio/wav')}
                    response = requests.post(api_url, files=files, timeout=10)

                    if response.status_code == 200:
                        result = response.json()
                        st.success(f'Class: {result["class"]}')
                        st.write(f'Index: {result["index"]}')
                    else:
                        st.error(f'Ошибка: {response.status_code}')
                except requests.exceptions.RequestException:
                    st.error('Не удалось подключиться к API')