import streamlit as st
import numpy as np
import pandas as pd
import yfinance as yf
from keras.models import load_model
import joblib
from sklearn.preprocessing import MinMaxScaler
from datetime import datetime, timedelta
import os

st.set_page_config(page_title="Predict Price", layout="wide")

st.title("🔮 Predict Stock Closing Price (Next Day)")

# User input
ticker = st.text_input("Enter Stock Ticker for Prediction (same as trained)", value="AAPL")
interval = st.selectbox("Interval", ["1d", "1wk", "1mo", "1h"], index=0)

if st.button("🔮 Predict Closing Price"):
    model_path = f"data/{ticker}_lstm_model.h5"
    scaler_path = f"data/{ticker}_scaler.save"

    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        st.error("❌ Model not found! Please train it first in 'Fetch Stock' page.")
    else:
        st.info("📦 Loading model and scaler...")
        model = load_model(model_path)
        scaler = joblib.load(scaler_path)

        # Fetch last 60 days data
        end_date = datetime.now().date()
        start_date = end_date - timedelta(days=90)
        df = yf.download(ticker, start=start_date, end=end_date, interval=interval)

        if df.empty or len(df) < 60:
            st.error("❌ Not enough data to predict. Need at least 60 rows.")
        else:
            # Use last 60 closing prices
            last_60 = df['Close'].values[-60:]
            last_60_scaled = scaler.transform(last_60.reshape(-1, 1))

            X_input = np.array([last_60_scaled])
            X_input = np.reshape(X_input, (X_input.shape[0], X_input.shape[1], 1))

            pred_scaled = model.predict(X_input)
            pred = scaler.inverse_transform(pred_scaled)

            st.success(f"✅ Predicted Closing Price for {ticker} (next {interval}): ₹{pred[0][0]:.2f}")
