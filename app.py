import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet
from sklearn.preprocessing import MinMaxScaler

st.set_page_config(page_title="Quantum Algo", page_icon="📈", layout="wide")
st.title("⚛️ Quantum Algo")
st.caption("Cryptocurrency price forecasting and signal generation")

with st.sidebar:
    ticker = st.selectbox("Cryptocurrency", ["BTC-USD", "ETH-USD", "BNB-USD", "SOL-USD"])
    period = st.selectbox("Historical data", ["1y", "2y", "5y"], index=0)
    horizon = st.slider("Forecast horizon (days)", 1, 30, 7)
    run = st.button("Run forecasting", type="primary")

@st.cache_data(ttl=900)
def load_data(symbol, period):
    df = yf.download(symbol, period=period, interval="1d", auto_adjust=True, progress=False)
    if df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index()
    date_col = "Date" if "Date" in df.columns else df.columns[0]
    df = df.rename(columns={date_col: "Date"})
    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
    return df[["Date", "Close", "Volume"]].dropna()

def metrics(actual, predicted):
    return mean_absolute_error(actual, predicted), np.sqrt(mean_squared_error(actual, predicted))

def signal(last_price, forecast_price):
    change = (forecast_price / last_price - 1) * 100
    label = "BUY" if change > 1 else ("SELL" if change < -1 else "HOLD")
    return label, change

data = load_data(ticker, period)
if data.empty:
    st.error("No market data returned. Try again later or select another asset.")
    st.stop()

latest = float(data["Close"].iloc[-1])
c1, c2, c3 = st.columns(3)
c1.metric("Latest close", f"${latest:,.2f}")
c2.metric("Data points", f"{len(data):,}")
c3.metric("Last updated", data["Date"].iloc[-1].strftime("%d %b %Y"))

st.subheader("Historical price")
st.line_chart(data.set_index("Date")["Close"])

if run:
    if len(data) < 100:
        st.error("At least 100 daily observations are recommended.")
        st.stop()

    train_size = int(len(data) * 0.8)
    train, test = data.iloc[:train_size], data.iloc[train_size:]
    results, forecasts = [], {}

    with st.spinner("Training forecasting models..."):
        # ARIMA
        try:
            arima = ARIMA(train["Close"].astype(float), order=(5, 1, 0)).fit()
            arima_test = arima.forecast(steps=len(test))
            mae, rmse = metrics(test["Close"].values, np.asarray(arima_test))
            results.append(["ARIMA", mae, rmse])
            full_arima = ARIMA(data["Close"].astype(float), order=(5, 1, 0)).fit()
            forecasts["ARIMA"] = np.asarray(full_arima.forecast(steps=horizon))
        except Exception as e:
            st.warning(f"ARIMA failed: {e}")

        # Prophet
        try:
            p_train = train[["Date", "Close"]].rename(columns={"Date": "ds", "Close": "y"})
            p_test = test[["Date", "Close"]].rename(columns={"Date": "ds", "Close": "y"})
            p_model = Prophet(daily_seasonality=False, weekly_seasonality=True, yearly_seasonality=True)
            p_model.fit(p_train)
            p_pred = p_model.predict(pd.DataFrame({"ds": p_test["ds"]}))
            mae, rmse = metrics(p_test["y"].values, p_pred["yhat"].values)
            results.append(["Prophet", mae, rmse])
            p_full = Prophet(daily_seasonality=False, weekly_seasonality=True, yearly_seasonality=True)
            p_full.fit(data[["Date", "Close"]].rename(columns={"Date": "ds", "Close": "y"}))
            future = p_full.make_future_dataframe(periods=horizon)
            forecasts["Prophet"] = p_full.predict(future).tail(horizon)["yhat"].values
        except Exception as e:
            st.warning(f"Prophet failed: {e}")

        # LSTM (optional TensorFlow dependency)
        try:
            from tensorflow.keras.models import Sequential
            from tensorflow.keras.layers import LSTM, Dense, Dropout
            values = data["Close"].values.reshape(-1, 1)
            scaler = MinMaxScaler()
            scaled = scaler.fit_transform(values)
            lookback = 30
            X, y = [], []
            for i in range(lookback, len(scaled)):
                X.append(scaled[i-lookback:i, 0])
                y.append(scaled[i, 0])
            X, y = np.array(X), np.array(y)
            split = int(len(X) * 0.8)
            X_train, X_test = X[:split], X[split:]
            y_train, y_test = y[:split], y[split:]
            model = Sequential([LSTM(48, input_shape=(lookback, 1)), Dropout(0.2), Dense(1)])
            model.compile(optimizer="adam", loss="mse")
            model.fit(X_train.reshape(-1, lookback, 1), y_train, epochs=8, batch_size=32, verbose=0)
            pred_scaled = model.predict(X_test.reshape(-1, lookback, 1), verbose=0)
            pred = scaler.inverse_transform(pred_scaled).ravel()
            actual = scaler.inverse_transform(y_test.reshape(-1, 1)).ravel()
            mae, rmse = metrics(actual, pred)
            results.append(["LSTM", mae, rmse])
            window = scaled[-lookback:].reshape(1, lookback, 1)
            future_scaled = []
            for _ in range(horizon):
                nxt = model.predict(window, verbose=0)[0, 0]
                future_scaled.append(nxt)
                window = np.concatenate([window[:, 1:, :], np.array(nxt).reshape(1, 1, 1)], axis=1)
            forecasts["LSTM"] = scaler.inverse_transform(np.array(future_scaled).reshape(-1, 1)).ravel()
        except Exception as e:
            st.info(f"LSTM unavailable: {e}. Install TensorFlow to enable it.")

    if not forecasts:
        st.error("All models failed. Check dependencies and try again.")
        st.stop()

    st.subheader("Model evaluation (80/20 chronological split)")
    if results:
        st.dataframe(pd.DataFrame(results, columns=["Model", "MAE", "RMSE"]).set_index("Model"), use_container_width=True)

    st.subheader(f"Next {horizon}-day forecast")
    future_dates = pd.date_range(data["Date"].iloc[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    forecast_df = pd.DataFrame({"Date": future_dates})
    for name, vals in forecasts.items():
        forecast_df[name] = vals
    st.dataframe(forecast_df, use_container_width=True)
    st.line_chart(forecast_df.set_index("Date"))

    best = min(results, key=lambda x: x[2])[0] if results else list(forecasts)[0]
    predicted = float(forecasts[best][-1])
    label, pct = signal(latest, predicted)
    st.subheader("Forecast-based signal")
    a, b, c = st.columns(3)
    a.metric("Selected model", best)
    b.metric("Forecast price", f"${predicted:,.2f}", f"{pct:+.2f}%")
    c.metric("Illustrative signal", label)
    st.caption("Educational demonstration only. Signals use forecasted percentage movement, ignore fees/slippage, and are not investment advice.")
else:
    st.info("Choose an asset and click **Run forecasting** to train the models and generate forecasts.")
