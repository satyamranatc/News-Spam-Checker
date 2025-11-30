import streamlit as st
import pickle
import os
from src.utils import get_text_from_url, get_text_from_image
from src.text_processing import clean_text

@st.cache_resource
def load_model():
    try:
        with open('models/model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('models/vectorizer.pkl', 'rb') as f:
            vectorizer = pickle.load(f)
        return model, vectorizer
    except FileNotFoundError:
        return None, None

model, vectorizer = load_model()

def predict_news(text):
    if not text:
        return "Please provide some text."
    
    cleaned_text = clean_text(text)
    vectorized_text = vectorizer.transform([cleaned_text])
    return model.predict(vectorized_text)[0]

st.set_page_config(
    page_title="News Spam Checker",
    layout="wide",
)

st.markdown("""
<style>
    .main-title {
        text-align: center;
        font-size: 38px;
        font-weight: 700;
        margin-top: 20px;
    }

    .sub-text {
        text-align: center;
        font-size: 18px;
        color: #555;
        margin-bottom: 40px;
    }

    .card {
        background-color: #f8f9fa;
        padding: 3px;
        border-radius: 10px;
        border: 1px solid #e0e0e0;
        margin-bottom: 25px;
    }

    .stTabs [data-baseweb="tab-list"] {
        justify-content: center;
        gap: 10px;
    }

    .stTabs [data-baseweb="tab"] {
        padding: 10px 25px;
        border-radius: 5px;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">News Spam Checker</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-text">Check if a news article is Real or Fake using Machine Learning</div>', unsafe_allow_html=True)

if model is None:
    st.error("Model not found. Please run `python train_model.py` first.")
else:
    tab1, tab2, tab3 = st.tabs(["Check by URL", "Check by Text", "Check by Image"])

    with tab1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.header("Check by URL")
        url = st.text_input("Enter News URL")

        if st.button("Check URL"):
            with st.spinner("Extracting text..."):
                text = get_text_from_url(url)

                if "Error" in text:
                    st.error(text)
                else:
                    st.text_area("Extracted Text", text, height=200)
                    result = predict_news(text)

                    if result == "Real":
                        st.success(f"Result: {result}")
                    else:
                        st.error(f"Result: {result}")
        st.markdown('</div>', unsafe_allow_html=True)

    with tab2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.header("Check by Text")
        text_input = st.text_area("Paste News Text Here", height=200)

        if st.button("Check Text"):
            result = predict_news(text_input)

            if result == "Real":
                st.success(f"Result: {result}")
            else:
                st.error(f"Result: {result}")
        st.markdown('</div>', unsafe_allow_html=True)

    with tab3:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.header("Check by Image")
        uploaded_file = st.file_uploader("Upload an image of the news", type=["jpg", "png", "jpeg"])

        if uploaded_file is not None:
            st.image(uploaded_file, caption="Uploaded Image", use_column_width=True)

            if st.button("Extract and Check"):
                with st.spinner("Extracting text from image..."):
                    text = get_text_from_image(uploaded_file)

                    if "Error" in text:
                        st.error(text)
                    else:
                        st.text_area("Extracted Text", text, height=200)
                        result = predict_news(text)

                        if result == "Real":
                            st.success(f"Result: {result}")
                        else:
                            st.error(f"Result: {result}")
        st.markdown('</div>', unsafe_allow_html=True)
