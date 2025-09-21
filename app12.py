import warnings
warnings.filterwarnings("ignore")

import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import gradio as gr

from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error
from prophet import Prophet
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

# =========
# Load & prep data
# =========
PATH = "C:/Users/Anoop/Documents/m_codes/merged.csv"

df = pd.read_csv(PATH)
df['Date'] = pd.to_datetime(df['Date'])
df = df[['Date', 'Diesel_price', 'Close_cr']].sort_values('Date')

df = df.rename(columns={"Close_cr": "Crude_price"})

# daily continuity
df = df.set_index('Date').asfreq('D')
df[['Diesel_price','Crude_price']] = df[['Diesel_price','Crude_price']].ffill()
df = df.reset_index()

# =========
# Helpers
# =========
def train_test_split_series(series: pd.Series, periods: int):
    if periods >= len(series):
        raise ValueError("Forecast horizon must be smaller than number of points.")
    return series.iloc[:-periods], series.iloc[-periods:]

def compute_metrics(y_true, y_pred):
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    return mape, rmse

def plot_forecast(ds, y, ds_test, y_test, ds_fc, y_fc, y_lower=None, y_upper=None, title="Forecast"):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(ds.iloc[:-len(y_test)], y.iloc[:-len(y_test)], label="Train", linewidth=1.5, color="black")
    ax.plot(ds_test, y_test, label="Actual (Test)", linewidth=1.5, color="tab:orange")
    ax.plot(ds_fc, y_fc, label="Forecast", linewidth=2, color="tab:blue")
    if y_lower is not None and y_upper is not None:
        ax.fill_between(ds_fc, y_lower, y_upper, alpha=0.2)
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Price")
    ax.grid(True, alpha=0.3)
    ax.legend()
    return fig

# =========
# Model runners
# =========
def run_prophet(series_name: str, periods: int):
    data = df[['Date', series_name]].rename(columns={'Date': 'ds', series_name: 'y'})
    y_train, y_test = train_test_split_series(data['y'], periods)
    ds_train, ds_test = data['ds'].iloc[:-periods], data['ds'].iloc[-periods:]

    m = Prophet()
    m.fit(pd.DataFrame({'ds': ds_train, 'y': y_train}))
    future = m.make_future_dataframe(periods=periods, freq='D', include_history=False)
    fc = m.predict(future)

    y_pred = fc['yhat'].values
    mape, rmse = compute_metrics(y_test.values, y_pred)

    fig = plot_forecast(
        ds=data['ds'], y=data['y'],
        ds_test=ds_test, y_test=y_test,
        ds_fc=fc['ds'], y_fc=fc['yhat'],
        y_lower=fc['yhat_lower'], y_upper=fc['yhat_upper'],
        title=f"Prophet Forecast • {series_name} • {periods} days"
    )

    out_table = pd.DataFrame({
        "Date": fc['ds'],
        "Forecast": fc['yhat'].round(2),
        "Lower": fc['yhat_lower'].round(2),
        "Upper": fc['yhat_upper'].round(2),
        "Actual (if in test window)": list(y_test.values)
    })
    return fig, f"MAPE: {mape:.2f}% | RMSE: {rmse:.2f}", out_table.tail(10)

def run_sma(series_name: str, periods: int, window: int = 7):
    data = df[['Date', series_name]].rename(columns={'Date': 'ds', series_name: 'y'})
    y_train, y_test = train_test_split_series(data['y'], periods)
    ds_test = data['ds'].iloc[-periods:]

    sma_series = pd.Series(y_train).rolling(window=window, min_periods=window).mean()
    last_sma = sma_series.dropna().iloc[-1] if not sma_series.dropna().empty else y_train.iloc[-1]

    fc_dates = pd.date_range(start=ds_test.iloc[0], periods=periods, freq='D')
    y_pred = np.full(periods, last_sma)

    mape, rmse = compute_metrics(y_test.values, y_pred)

    fig = plot_forecast(
        ds=data['ds'], y=data['y'],
        ds_test=ds_test, y_test=y_test,
        ds_fc=fc_dates, y_fc=y_pred,
        title=f"SMA({window}) Forecast • {series_name} • {periods} days"
    )

    out_table = pd.DataFrame({
        "Date": fc_dates,
        "Forecast": np.round(y_pred, 2),
        "Actual": np.round(y_test.values, 2)
    })
    return fig, f"MAPE: {mape:.2f}% | RMSE: {rmse:.2f}", out_table.tail(10)

# =========
# ARIMA / SARIMA helpers (for CV)
# =========
import itertools
from statsmodels.tsa.stattools import adfuller

def select_best_arima(y_train, p_values=range(0, 3), d_values=range(0, 2), q_values=range(0, 3)):
    best_score, best_order = float("inf"), None
    for p, d, q in itertools.product(p_values, d_values, q_values):
        try:
            model = ARIMA(y_train, order=(p, d, q))
            model_fit = model.fit()
            if model_fit.aic < best_score:
                best_score, best_order = model_fit.aic, (p, d, q)
        except:
            continue
    return best_order

def select_best_sarima(y_train,
                       p_values=range(0, 3), d_values=range(0, 2), q_values=range(0, 3),
                       P_values=range(0, 2), D_values=range(0, 2), Q_values=range(0, 2), m=12):
    best_score, best_order, best_sorder = float("inf"), None, None
    for p, d, q in itertools.product(p_values, d_values, q_values):
        for P, D, Q in itertools.product(P_values, D_values, Q_values):
            try:
                model = SARIMAX(y_train, order=(p, d, q),
                                seasonal_order=(P, D, Q, m),
                                enforce_stationarity=False,
                                enforce_invertibility=False)
                model_fit = model.fit(disp=False)
                if model_fit.aic < best_score:
                    best_score, best_order, best_sorder = model_fit.aic, (p, d, q), (P, D, Q, m)
            except:
                continue
    return best_order, best_sorder

# =========
# Full ARIMA / SARIMA runners (for UI)
# =========
def run_arima(series_name: str, periods: int):
    data = df[['Date', series_name]].rename(columns={'Date': 'ds', series_name: 'y'})
    y_train, y_test = train_test_split_series(data['y'], periods)
    ds_test = data['ds'].iloc[-periods:]

    order = select_best_arima(y_train)
    model = ARIMA(y_train, order=order).fit()
    y_pred = model.forecast(steps=periods).values
    mape, rmse = compute_metrics(y_test.values, y_pred)

    fig = plot_forecast(
        ds=data['ds'], y=data['y'],
        ds_test=ds_test, y_test=y_test,
        ds_fc=ds_test, y_fc=y_pred,
        title=f"ARIMA{order} Forecast • {series_name} • {periods} days"
    )

    out_table = pd.DataFrame({
        "Date": ds_test.values,
        "Forecast": np.round(y_pred, 2),
        "Actual": np.round(y_test.values, 2)
    })
    return fig, f"Best ARIMA{order} | MAPE: {mape:.2f}% | RMSE: {rmse:.2f}", out_table.tail(10)

def run_sarima(series_name: str, periods: int):
    data = df[['Date', series_name]].rename(columns={'Date': 'ds', series_name: 'y'})
    y_train, y_test = train_test_split_series(data['y'], periods)
    ds_test = data['ds'].iloc[-periods:]

    order, sorder = select_best_sarima(y_train, m=12)
    model = SARIMAX(y_train, order=order, seasonal_order=sorder,
                    enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
    y_pred = model.forecast(steps=periods).values
    mape, rmse = compute_metrics(y_test.values, y_pred)

    fig = plot_forecast(
        ds=data['ds'], y=data['y'],
        ds_test=ds_test, y_test=y_test,
        ds_fc=ds_test, y_fc=y_pred,
        title=f"SARIMA{order}x{sorder} Forecast • {series_name} • {periods} days"
    )

    out_table = pd.DataFrame({
        "Date": ds_test.values,
        "Forecast": np.round(y_pred, 2),
        "Actual": np.round(y_test.values, 2)
    })
    return fig, f"Best SARIMA{order}x{sorder} | MAPE: {mape:.2f}% | RMSE: {rmse:.2f}", out_table.tail(10)

# =========
# Cross Validation
# =========
def run_cv_for_model(model_name, series_name, horizon=90, folds=5, sma_window=30, auto_order=True):
    data = df[['Date', series_name]].rename(columns={'Date': 'ds', series_name: 'y'})
    y = data['y'].reset_index(drop=True)
    n = len(y)
    fold_results = []

    split_points = np.linspace(horizon + 200, n - horizon, folds, dtype=int)

    for i, split_point in enumerate(split_points):
        train = y.iloc[:split_point]
        test = y.iloc[split_point:split_point + horizon]

        if model_name == "Prophet":
            m = Prophet()
            m.fit(pd.DataFrame({"ds": data['ds'].iloc[:split_point], "y": train}))
            fc = m.predict(pd.DataFrame({"ds": data['ds'].iloc[split_point:split_point + horizon]}))
            y_pred = fc['yhat'].values

        elif model_name == "SMA":
            sma_series = pd.Series(train).rolling(window=sma_window, min_periods=sma_window).mean()
            last_sma = sma_series.dropna().iloc[-1] if not sma_series.dropna().empty else train.iloc[-1]
            y_pred = np.full(len(test), last_sma)

        elif model_name == "ARIMA":
            if auto_order:
                order = select_best_arima(train)
            else:
                order = (5,1,0)
            model = ARIMA(train, order=order).fit()
            y_pred = model.forecast(steps=len(test)).values

        elif model_name == "SARIMA":
            if auto_order:
                order, sorder = select_best_sarima(train, m=12)
            else:
                order, sorder = (1,1,1), (1,1,1,12)
            model = SARIMAX(train, order=order, seasonal_order=sorder,
                            enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
            y_pred = model.forecast(steps=len(test)).values

        else:
            continue

        mape, rmse = compute_metrics(test.values, y_pred)
        fold_results.append({
            "Model": model_name,
            "Fold": i+1,
            "Split_Point": int(split_point),
            "MAPE": mape,
            "RMSE": rmse
        })

    return fold_results

def run_all_cv(series_name="Diesel_price", horizon=90, folds=3, sma_window=100, auto_order=True):
    models = ["Prophet", "SMA", "ARIMA", "SARIMA"]
    all_results = []
    
    for m in models:
        all_results.extend(
            run_cv_for_model(m, series_name, horizon, folds, sma_window, auto_order=auto_order)
        )
    
    results_df = pd.DataFrame(all_results)
    avg_df = results_df.groupby("Model")[["MAPE", "RMSE"]].mean().reset_index()
    
    return results_df, avg_df

from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

def make_stationary(series, max_diff=2):
    """Make series stationary by differencing until p-value < 0.05 (ADF test)."""
    diff_series = series.copy()
    d = 0
    for i in range(max_diff+1):
        adf_result = adfuller(diff_series.dropna())
        if adf_result[1] < 0.05:  # stationary
            return diff_series.dropna(), d
        else:
            diff_series = diff_series.diff().dropna()
            d += 1
    return diff_series, d

def plot_acf_pacf(series, lags=40, title="ACF & PACF"):
    # --- Ensure Stationarity ---
    stationary_series, d = make_stationary(series)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    plot_acf(stationary_series, lags=lags, ax=axes[0])
    axes[0].set_title("Autocorrelation (ACF)")

    plot_pacf(stationary_series, lags=lags, ax=axes[1])
    axes[1].set_title("Partial Autocorrelation (PACF)")

    fig.suptitle(f"{title} (after differencing d={d})", fontsize=14)
    plt.tight_layout()
    return fig

# =========
# Gradio UI
# =========
def run_model(model_name, series_name, periods, sma_window):
    if model_name == "Prophet":
        return run_prophet(series_name, periods)
    elif model_name == "SMA":
        return run_sma(series_name, periods, window=int(sma_window))
    elif model_name == "ARIMA":
        return run_arima(series_name, periods)
    elif model_name == "SARIMA":
        return run_sarima(series_name, periods)
    else:
        return None, "Unknown model.", None

with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# ⛽ Diesel & Crude Price Forecasting")

    with gr.Tab("1️⃣ Data Mart"):
        gr.Dataframe(value=df.head(20), interactive=False)
        gr.Markdown(f"**Rows:** {len(df)} | **Date range:** {df['Date'].min().date()} → {df['Date'].max().date()}")

    with gr.Tab("2️⃣ Data Exploration"):
        with gr.Row():
            gr.LinePlot(value=df, x="Date", y="Diesel_price", title="Diesel Price")
            gr.LinePlot(value=df, x="Date", y="Crude_price", title="Crude Price")
        
        with gr.Row():
            series_dropdown = gr.Dropdown(
                choices=[col for col in df.columns if col != "Date"],
                value="Diesel_price",
                label="Select Series"
            )
            lag_slider = gr.Slider(10, 60, value=40, step=5, label="Number of Lags")

        with gr.Row():
            acf_btn = gr.Button("📈 Show ACF & PACF")
            acf_plot = gr.Plot()

        acf_btn.click(
            lambda col, lags: plot_acf_pacf(df[col], lags=lags, title=f"ACF & PACF - {col}"),
            inputs=[series_dropdown, lag_slider],
            outputs=acf_plot
        )

    with gr.Tab("3️⃣ Model Selection"):
        model_choice = gr.Dropdown(["Prophet", "SMA", "ARIMA", "SARIMA"], label="Model", value="Prophet")
        target = gr.Radio(["Diesel_price", "Crude_price"], label="Target", value="Diesel_price")
        days = gr.Slider(14, 100, step=7, value=90, label="Forecast Horizon (days)")
        sma_win = gr.Slider(3, 200, step=1, value=7, label="SMA Window")
        run_btn = gr.Button("🔮 Run Forecast")

    with gr.Tab("4️⃣ Model Evaluation"):
        forecast_plot = gr.Plot()
        metrics_text = gr.Textbox(label="Performance")
        forecast_table = gr.Dataframe(label="Predictions (last 10)")

    run_btn.click(run_model, inputs=[model_choice, target, days, sma_win],
                  outputs=[forecast_plot, metrics_text, forecast_table])

    with gr.Tab("5️⃣ Cross Validation"):
        cv_target = gr.Radio(["Diesel_price", "Crude_price"], label="Target", value="Diesel_price")
        cv_btn = gr.Button("📊 Run All CV (Prophet, SMA, ARIMA, SARIMA)")
        cv_table = gr.Dataframe(label="Fold-wise Metrics")
        cv_avg = gr.Dataframe(label="Average per Model")

    cv_btn.click(run_all_cv, inputs=[cv_target], outputs=[cv_table, cv_avg])

if __name__ == "__main__":
    demo.launch()
