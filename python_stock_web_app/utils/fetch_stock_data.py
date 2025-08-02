import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential
from keras.layers import Dense, LSTM
import joblib
import os
from datetime import timedelta

def fetch_and_train(ticker, start_date, end_date, interval="1d"):
    try:
        # ✅ Convert to datetime if needed
        if isinstance(start_date, str):
            start_date = pd.to_datetime(start_date)
        if isinstance(end_date, str):
            end_date = pd.to_datetime(end_date)

        # ✅ Add 1 day to end date to include latest day
        yf_end_date = end_date + timedelta(days=1)

        # ✅ Download data
        df = yf.download(ticker, start=start_date.strftime('%Y-%m-%d'), end=yf_end_date.strftime('%Y-%m-%d'), interval=interval)

        if df.empty or 'Close' not in df.columns:
            return None, "❌ No data found for given parameters or ticker.", None

        df.reset_index(inplace=True)

        # ✅ Preprocess
        data = df[['Close']].values
        scaler = MinMaxScaler()
        scaled_data = scaler.fit_transform(data)

        X_train, y_train = [], []
        for i in range(60, len(scaled_data)):
            X_train.append(scaled_data[i-60:i, 0])
            y_train.append(scaled_data[i, 0])

        if len(X_train) == 0:
            return df, "⚠️ Not enough data to train the model (need at least 60 data points).", None

        X_train = np.array(X_train)
        y_train = np.array(y_train)
        X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))

        # ✅ Train LSTM
        model = Sequential()
        model.add(LSTM(50, return_sequences=True, input_shape=(X_train.shape[1], 1)))
        model.add(LSTM(50))
        model.add(Dense(1))
        model.compile(optimizer='adam', loss='mean_squared_error')
        model.fit(X_train, y_train, epochs=10, batch_size=32, verbose=0)

        # ✅ Save model & scaler
        os.makedirs("data", exist_ok=True)
        model.save(f"data/{ticker}_lstm_model.h5")
        joblib.dump(scaler, f"data/{ticker}_scaler.save")

        return df, "✅ Model trained and data fetched successfully.", None

    except Exception as e:
        return None, f"⚠️ Error: {str(e)}", None
