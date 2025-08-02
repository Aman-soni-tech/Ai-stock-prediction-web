import streamlit as st
from PIL import Image

st.set_page_config(page_title="AI Stock Predictor", layout="wide")

st.sidebar.title("📊 AI Stock Dashboard")
st.sidebar.markdown("---")
st.sidebar.page_link("pages/home.py", label="🏠 Home")
st.sidebar.page_link("pages/about.py", label="ℹ️ About")
st.sidebar.page_link("pages/fetch.py", label="📥 Fetch")
st.sidebar.page_link("pages/predict.py", label="🔮 Predict Price")

st.image("https://cdn-icons-png.flaticon.com/512/1828/1828884.png", width=80)
st.title("Welcome to AI Stock Price Predictor")
st.markdown("Use the sidebar to navigate through the app.")
