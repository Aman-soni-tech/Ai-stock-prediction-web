import streamlit as st
from datetime import datetime
from utils.fetch_stock_data import fetch_and_train
import matplotlib.pyplot as plt

st.set_page_config(page_title="Fetch Stock", layout="wide")
st.title("📥 Fetch Stock Data & Train Model")

ticker = st.text_input("Enter Stock Ticker", value="AAPL")
col1, col2 = st.columns(2)
start_date = col1.date_input("Start Date", value=datetime(2020, 1, 1))
end_date = col2.date_input("End Date", value=datetime.now())
interval = st.selectbox("Interval", ["1d", "1wk", "1mo", "1h"], index=0)

if st.button("📤 Fetch & Train"):
    df, message, _ = fetch_and_train(ticker, start_date, end_date, interval)
    st.info(message)

    if df is not None and not df.empty:
        st.dataframe(df)

        fig, ax = plt.subplots(figsize=(7, 3))
        ax.plot(df['Date'], df['Close'], label='Close Price', color='royalblue')
        ax.set_title(f"{ticker.upper()} Closing Price")
        ax.set_xlabel("Date")
        ax.set_ylabel("Price")
        ax.legend()
        st.pyplot(fig)
