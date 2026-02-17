from flask import Flask, render_template, request, jsonify
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from datetime import datetime
import io
import base64
import traceback
import logging

app = Flask(__name__)
logging.basicConfig(level=logging.DEBUG)
log = logging.getLogger('stockpulse')

# ---------------------------------------------------------------------------
# 1. DATA PIPELINE  –  pull daily + live, compute rich feature set
# ---------------------------------------------------------------------------
def get_data(symbol):
    try:
        log.info(f'[{symbol}] Downloading 2y daily data...')
        df_raw = yf.download(symbol, period="2y", interval="1d", progress=False)
        log.info(f'[{symbol}] Raw data shape: {df_raw.shape}, columns: {list(df_raw.columns)}, index type: {type(df_raw.index)}')
        if not df_raw.empty:
            log.info(f'[{symbol}] Index tz: {getattr(df_raw.index, "tz", "none")}, first row: {df_raw.head(1).to_dict()}')

        if hasattr(df_raw.index, 'tz') and df_raw.index.tz is not None:
            df_raw.index = df_raw.index.tz_convert(None)
            log.info(f'[{symbol}] Stripped timezone from index')

        if isinstance(df_raw.columns, pd.MultiIndex):
            log.info(f'[{symbol}] MultiIndex columns detected, flattening: {df_raw.columns.tolist()[:5]}')
            df_raw.columns = df_raw.columns.get_level_values(0)

        if df_raw.empty:
            log.warning(f'[{symbol}] df_raw is EMPTY after download')
            return None, None, None, "No data found – check the ticker symbol."

        log.info(f'[{symbol}] Daily data OK: {len(df_raw)} rows, cols: {list(df_raw.columns)}')

        # Try 1-min data for live price; fall back to last daily close
        try:
            log.info(f'[{symbol}] Downloading 1d/1m live data...')
            df_live = yf.download(symbol, period="1d", interval="1m", progress=False)
            log.info(f'[{symbol}] Live data shape: {df_live.shape}')
            if hasattr(df_live.index, 'tz') and df_live.index.tz is not None:
                df_live.index = df_live.index.tz_convert(None)
            if isinstance(df_live.columns, pd.MultiIndex):
                df_live.columns = df_live.columns.get_level_values(0)
            if not df_live.empty:
                live_price = float(df_live['Close'].iloc[-1])
                log.info(f'[{symbol}] Live price from 1m data: {live_price}')
            else:
                live_price = float(df_raw['Close'].iloc[-1])
                log.info(f'[{symbol}] Live data empty, using last daily close: {live_price}')
        except Exception as e_live:
            live_price = float(df_raw['Close'].iloc[-1])
            log.warning(f'[{symbol}] Live data fetch failed ({e_live}), using last daily close: {live_price}')

        try:
            log.info(f'[{symbol}] Fetching ticker info...')
            info = yf.Ticker(symbol).info
            log.info(f'[{symbol}] Info keys: {list(info.keys())[:10]}')
        except Exception as e_info:
            log.warning(f'[{symbol}] Info fetch failed: {e_info}')
            info = {}

        df = df_raw.copy()

        # --- Technical indicators ------------------------------------------------
        close = df['Close']

        # Bollinger Bands
        df['BBM']  = close.rolling(20).mean()
        df['BBSD'] = close.rolling(20).std()
        df['BBU']  = df['BBM'] + 2 * df['BBSD']
        df['BBL']  = df['BBM'] - 2 * df['BBSD']

        # Moving averages
        df['MA20']  = close.rolling(20).mean()
        df['MA50']  = close.rolling(50).mean()
        df['MA200'] = close.rolling(200).mean()
        df['EMA12'] = close.ewm(span=12, adjust=False).mean()
        df['EMA26'] = close.ewm(span=26, adjust=False).mean()

        # MACD
        df['MACD']        = df['EMA12'] - df['EMA26']
        df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
        df['MACD_Hist']   = df['MACD'] - df['MACD_Signal']

        # RSI (Wilder-style)
        delta = close.diff()
        gain  = delta.clip(lower=0).rolling(14).mean()
        loss  = (-delta.clip(upper=0)).rolling(14).mean()
        df['RSI'] = 100 - (100 / (1 + gain / (loss + 1e-9)))

        # ATR (Average True Range)
        hl = df['High'] - df['Low']
        hc = (df['High'] - close.shift(1)).abs()
        lc = (df['Low']  - close.shift(1)).abs()
        df['ATR'] = pd.concat([hl, hc, lc], axis=1).max(axis=1).rolling(14).mean()

        # OBV (On-Balance Volume)
        obv = (np.sign(delta) * df['Volume']).fillna(0).cumsum()
        df['OBV'] = obv

        # Rate of change & momentum
        df['ROC_5']  = close.pct_change(5)
        df['ROC_10'] = close.pct_change(10)
        df['MOM']    = close - close.shift(10)

        # Volatility (20-day annualised)
        df['Vol20'] = close.pct_change().rolling(20).std() * np.sqrt(252)

        # Derived ratios
        df['Price_MA50']  = close / df['MA50']
        df['Price_MA200'] = close / df['MA200']
        df['BB_Width']    = (df['BBU'] - df['BBL']) / df['BBM']
        df['BB_Pos']      = (close - df['BBL']) / (df['BBU'] - df['BBL'] + 1e-9)
        df['Vol_Change']  = df['Volume'].pct_change(5)

        # Target: 5-day forward return
        df['Target'] = close.pct_change(5).shift(-5)

        log.info(f'[{symbol}] Feature engineering complete. Shape: {df.shape}')
        log.info(f'[{symbol}] NaN counts in key cols: {df[FEATURES].isna().sum().to_dict()}')
        return df, live_price, info, None
    except Exception as e:
        log.error(f'[{symbol}] get_data CRASHED: {traceback.format_exc()}')
        return None, None, None, str(e)

# ---------------------------------------------------------------------------
# 2. ML ENSEMBLE  –  RF + GBM + Ridge, scaled, weighted average
# ---------------------------------------------------------------------------
FEATURES = [
    'RSI', 'MACD', 'MACD_Hist', 'ATR', 'ROC_5', 'ROC_10',
    'Vol20', 'Price_MA50', 'Price_MA200', 'BB_Width', 'BB_Pos', 'Vol_Change'
]

def run_ensemble(df, live_price):
    log.info(f'run_ensemble: input shape {df.shape}, live_price={live_price}')
    clean = df.dropna(subset=FEATURES + ['Target'])
    log.info(f'run_ensemble: clean rows after dropna = {len(clean)}')
    if len(clean) < 60:
        return None, None, None, f"Not enough historical data ({len(clean)} clean rows, need 60)."

    X = clean[FEATURES].values
    y = clean['Target'].values

    # Hold out last 5 rows (unfilled target) for prediction
    X_train, y_train = X[:-5], y[:-5]
    X_latest = clean[FEATURES].tail(1).values

    # Time-weighted sample weights (recent data 3× heavier, last 20 days 6×)
    weights = np.linspace(0.5, 3.0, len(y_train))
    weights[-20:] = 6.0

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_latest_s = scaler.transform(X_latest)

    # Three diverse models
    rf  = RandomForestRegressor(n_estimators=200, max_depth=6, min_samples_leaf=5, random_state=42)
    gbm = GradientBoostingRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42)
    ridge = Ridge(alpha=1.0)

    rf.fit(X_train_s, y_train, sample_weight=weights)
    gbm.fit(X_train_s, y_train, sample_weight=weights)
    ridge.fit(X_train_s, y_train, sample_weight=weights)

    # Weighted blend: GBM 40%, RF 35%, Ridge 25%
    p_rf    = rf.predict(X_latest_s)[0]
    p_gbm   = gbm.predict(X_latest_s)[0]
    p_ridge = ridge.predict(X_latest_s)[0]
    prediction = 0.35 * p_rf + 0.40 * p_gbm + 0.25 * p_ridge

    # Confidence from RF tree spread
    tree_preds = np.array([t.predict(X_latest_s)[0] for t in rf.estimators_])
    std_err = float(np.std(tree_preds))

    forecast = live_price * (1 + prediction)
    lower    = live_price * (1 + prediction - std_err)
    upper    = live_price * (1 + prediction + std_err)

    log.info(f'run_ensemble: prediction={prediction:.4f}, forecast={forecast:.2f}, range=[{lower:.2f}, {upper:.2f}]')
    return prediction, forecast, (lower, upper), None

# ---------------------------------------------------------------------------
# 3. CHART  –  dark-themed professional chart
# ---------------------------------------------------------------------------
def make_chart(df, live_price, ticker, prediction, forecast, bounds):
    plot = df.tail(126).copy()

    with plt.style.context('dark_background'):
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(16, 10),
                                              gridspec_kw={'height_ratios': [5, 1.5, 1.5]},
                                              sharex=True)
        fig.patch.set_facecolor('#0d1117')
        for ax in (ax1, ax2, ax3):
            ax.set_facecolor('#0d1117')

        # ---- Price + overlays ----
        ax1.fill_between(plot.index, plot['BBL'], plot['BBU'],
                         color='#1f6feb', alpha=0.08, label='Bollinger Bands')
        ax1.plot(plot.index, plot['Close'],  color='#e6edf3', lw=1.8, label='Price', zorder=5)
        ax1.plot(plot.index, plot['MA50'],   color='#58a6ff', lw=1.5, label='50 SMA')
        ax1.plot(plot.index, plot['MA200'],  color='#f0883e', lw=1.5, ls='--', label='200 SMA')

        # Forecast arrow + confidence band
        f_date = plot.index[-1] + pd.Timedelta(days=7)
        color = '#3fb950' if prediction > 0 else '#f85149'
        lower, upper = bounds

        ax1.fill_between([plot.index[-1], f_date],
                         [live_price, lower], [live_price, upper],
                         color=color, alpha=0.12)
        ax1.annotate('', xy=(f_date, forecast), xytext=(plot.index[-1], live_price),
                     arrowprops=dict(facecolor=color, edgecolor=color, width=2.5, headwidth=12))
        ax1.scatter(f_date, forecast, color=color, s=140, edgecolors='white', zorder=6,
                    label=f'ML Target: ${forecast:.2f}')
        ax1.text(plot.index[-1], live_price, f'  ${live_price:.2f}',
                 color='white', fontweight='bold', fontsize=11, va='center')

        ax1.set_title(f'{ticker}  —  Technical Analysis & ML Forecast',
                      fontsize=16, fontweight='bold', color='white', pad=12)
        ax1.legend(loc='upper left', fontsize=9, framealpha=0.3)
        ax1.grid(axis='y', alpha=0.1, color='#30363d')
        ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${x:,.2f}'))

        # ---- Volume bars ----
        vol = plot['Volume']
        colors_vol = ['#3fb950' if plot['Close'].iloc[i] >= plot['Close'].iloc[max(0, i-1)]
                      else '#f85149' for i in range(len(plot))]
        ax2.bar(plot.index, vol, color=colors_vol, alpha=0.6, width=1.2)
        ax2.set_ylabel('Volume', fontsize=9, color='#8b949e')
        ax2.grid(axis='y', alpha=0.1, color='#30363d')
        ax2.yaxis.set_major_formatter(mticker.FuncFormatter(
            lambda x, _: f'{x/1e6:.0f}M' if x >= 1e6 else f'{x/1e3:.0f}K'))

        # ---- MACD ----
        ax3.plot(plot.index, plot['MACD'],        color='#58a6ff', lw=1.2, label='MACD')
        ax3.plot(plot.index, plot['MACD_Signal'],  color='#f0883e', lw=1.2, label='Signal')
        macd_hist = plot['MACD_Hist']
        ax3.bar(plot.index, macd_hist,
                color=['#3fb950' if v >= 0 else '#f85149' for v in macd_hist],
                alpha=0.5, width=1.2)
        ax3.axhline(0, color='#30363d', lw=0.8)
        ax3.set_ylabel('MACD', fontsize=9, color='#8b949e')
        ax3.legend(loc='upper left', fontsize=8, framealpha=0.3)
        ax3.grid(axis='y', alpha=0.1, color='#30363d')

        ax3.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
        ax3.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
        plt.xticks(rotation=45, fontsize=8, color='#8b949e')

        plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=120, bbox_inches='tight', facecolor='#0d1117')
    buf.seek(0)
    img_b64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return img_b64

# ---------------------------------------------------------------------------
# 4. ROUTES
# ---------------------------------------------------------------------------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    ticker = request.form.get('ticker', '').upper().strip()
    log.info(f'\n{"="*60}\n  /analyze called for: {ticker}\n{"="*60}')
    if not ticker:
        return jsonify({'error': 'Please enter a ticker symbol.'})

    df, live_price, info, err = get_data(ticker)
    if err:
        log.error(f'[{ticker}] get_data returned error: {err}')
        return jsonify({'error': err})

    prediction, forecast, bounds, err = run_ensemble(df, live_price)
    if err:
        log.error(f'[{ticker}] run_ensemble returned error: {err}')
        return jsonify({'error': err})

    log.info(f'[{ticker}] Generating chart...')
    try:
        img = make_chart(df, live_price, ticker, prediction, forecast, bounds)
        log.info(f'[{ticker}] Chart generated, image size: {len(img)} chars')
    except Exception as e:
        log.error(f'[{ticker}] Chart generation FAILED: {traceback.format_exc()}')
        return jsonify({'error': f'Chart generation failed: {e}'})

    # Extra stats for the frontend
    close = df['Close'].dropna()
    high_52w = float(close.tail(252).max())
    low_52w  = float(close.tail(252).min())
    ma50_val = float(df['MA50'].dropna().iloc[-1])
    ma200_val = float(df['MA200'].dropna().iloc[-1]) if df['MA200'].dropna().shape[0] > 0 else None
    rsi_val  = float(df['RSI'].dropna().iloc[-1])
    atr_val  = float(df['ATR'].dropna().iloc[-1])
    vol20    = float(df['Vol20'].dropna().iloc[-1])

    lower, upper = bounds
    name = info.get('shortName', ticker) if info else ticker
    mktcap = info.get('marketCap', None) if info else None

    return jsonify({
        'image': img,
        'ticker': ticker,
        'name': name,
        'current_price': round(live_price, 2),
        'forecast_price': round(forecast, 2),
        'prediction_pct': round(prediction * 100, 2),
        'direction': 'up' if prediction > 0 else 'down',
        'lower_bound': round(lower, 2),
        'upper_bound': round(upper, 2),
        'high_52w': round(high_52w, 2),
        'low_52w': round(low_52w, 2),
        'ma50': round(ma50_val, 2),
        'ma200': round(ma200_val, 2) if ma200_val else None,
        'rsi': round(rsi_val, 1),
        'atr': round(atr_val, 2),
        'volatility': round(vol20 * 100, 1),
        'market_cap': mktcap,
    })

if __name__ == '__main__':
    port = 5000
    print(f'\n  ✦ StockPulse is running!')
    print(f'  ✦ Open in browser: http://localhost:{port}\n')
    app.run(debug=True, port=port)
