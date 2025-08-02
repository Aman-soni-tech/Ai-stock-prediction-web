import yfinance as yf

df = yf.download("AAPL", start="2025-07-15", end="2025-07-16", interval="1d")
print(df)
