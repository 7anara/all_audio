import streamlit as st
import requests


def animals_check():
    st.title('Animals')

    api_url = 'http://127.0.0.1:8000/animals'

    st.subheader('Choose mode')

    mode = st.radio(
        '',
        ['Upload', 'Microphone']
    )

    # ======================================
    # Upload Audio
    # ======================================
    if mode == 'Upload':

        st.subheader('Upload Audio')

        file = st.file_uploader(
            'Choose audio',
            type=['wav', 'mp3', 'ogg', 'flac', 'm4a']
        )

        if file is not None:

            st.audio(file)

            if st.button('Predict'):

                try:

                    files = {
                        'file': (
                            file.name,
                            file.getvalue(),
                            file.type
                        )
                    }

                    response = requests.post(
                        api_url,
                        files=files,
                        timeout=10
                    )

                    if response.status_code == 200:

                        result = response.json()

                        # API response көрсөтүү
                        st.write('API response:')
                        st.json(result)

                        # Туура ключтар
                        if 'Class' in result and 'Index' in result:

                            st.success(
                                f'Class: {result["Class"]}'
                            )

                            st.write(
                                f'Index: {result["Index"]}'
                            )

                        else:
                            st.error(
                                'API does not contain "Class" or "Index"'
                            )

                    else:
                        st.error(
                            f'API Error: {response.status_code}'
                        )

                except requests.exceptions.RequestException as e:

                    st.error(
                        f'Connection error: {e}'
                    )

    # ======================================
    # Microphone Audio
    # ======================================
    if mode == 'Microphone':

        st.subheader('Record Audio')

        audio_value = st.audio_input(
            'Record your voice'
        )

        if audio_value is not None:

            st.audio(audio_value)

            if st.button('Predict from microphone'):

                try:

                    files = {
                        'file': (
                            'recorded_audio.wav',
                            audio_value.getvalue(),
                            'audio/wav'
                        )
                    }

                    response = requests.post(
                        api_url,
                        files=files,
                        timeout=10
                    )

                    if response.status_code == 200:

                        result = response.json()

                        # API response көрсөтүү
                        st.write('API response:')
                        st.json(result)

                        # Туура ключтар
                        if 'Class' in result and 'Index' in result:

                            st.success(
                                f'Class: {result["Class"]}'
                            )

                            st.write(
                                f'Index: {result["Index"]}'
                            )

                        else:
                            st.error(
                                'API does not contain "Class" or "Index"'
                            )

                    else:
                        st.error(
                            f'API Error: {response.status_code}'
                        )

                except requests.exceptions.RequestException as e:

                    st.error(
                        f'Connection error: {e}'
                    )