# ☁️ Ichimoku + Price-Action Strategy Suite — Live Dashboard

A Streamlit dashboard that screens a live equities universe (NYSE / NASDAQ / TSX)
and backtests **eleven** trading strategies across four timeframes. Price data
comes straight from Yahoo Finance via `yfinance` — no API keys, no accounts.

Each strategy gets **two tabs**: a live **screener** (conditions on the latest
closed bar) and a portfolio **backtest** (equity curve, win rate, profit factor,
drawdown, per-month P&L, downloadable trade log). Sidebar filters — timeframe,
direction, date range, market-cap floor, exchanges, universe size, ADX minimum,
clean-break margin, TK-cross lookback — apply to every tab at once.

---

## The eleven strategies

**Ichimoku-based**

| # | Tab | Long trigger (shorts mirror) | Exit style |
|---|-----|------------------------------|------------|
| 1 | **Chikou v2** | Trend aligned (TK bullish & both rising) + clean Chikou breakout, triggered **at/below** the cloud top, ADX gate | 50% at 1:1, Kijun trail |
| 2 | **TK Cross** | Recent Tenkan/Kijun **gold cross below the kumo** → clean Chikou breakout candle, Tenkan rising, price **> SMA50**, ADX gate | 50% at 1:1, Kijun trail |
| 3 | **Under Kumo** | Gold cross + price **under** the cloud + Chikou breakout + **higher-timeframe** close above its cloud | 50% at 1:1, Kijun trail |
| 4 | **Kumo Break** | Candle **closes across the cloud top**, TK bullish, both lines rising | 10% SL / 30% TP / time stop / flips on a reversal candle |
| 5 | **TK Aligned** | Tenkan **> Kijun** and **both sloping up** (fresh alignment only), ADX gate | 50% at 1:1, Kijun trail |
| 6 | **Kumo Pullback** | 3-phase: **arm** on a cloud-top breakout (Chikou confirm + `close > SMA50`) → **pullback** retest of Tenkan (cloud holds) → **trigger** when close reclaims the pullback high & Tenkan. Fills next bar open. | Kijun trail; hard stop = Kijun/Kumo/pullback-low |

**Price-action (Rayner Teo's 11 price-action techniques — the mechanical, back-testable ones)**

| # | Tab | Long trigger (shorts mirror) | Exit style |
|---|-----|------------------------------|------------|
| 7 | **False Break** | Strong bearish momentum into a prior swing **low** → price pokes below it → a strong bullish candle **reclaims** the level within 3 bars (traps breakout sellers) | 50% at 1:1, Kijun trail; stop 1 ATR beyond the false-break extreme |
| 8 | **Buildup Break** | Long prior **range** (≥60 bars) → tight 10-bar **buildup** at the range high with MA20 catching the buildup lows → **break** of the buildup high | 50% at 1:1, Kijun trail; stop 1 ATR beyond buildup |
| 9 | **Break Structure** | Price at an **area of value** (near SMA50) after lower-highs/lower-lows → a close takes out the last lower-high = first **higher-high** | 50% at 1:1, Kijun trail; stop beyond the structure swing |
| 10 | **Retest** | A resistance level was **broken** up (≤15 bars) → price **pulls back** to that now-support level and prints a bullish **rejection** | 50% at 1:1, Kijun trail; stop below the retest low |
| 11 | **First Pullback** | After a fresh breakout, the **first low-range pullback** forms and MA20 catches the pullback low → break of the pullback high (for when there's no clean retest) | 50% at 1:1, Kijun trail; stop 1 ATR below pullback low |

**Kumo Pullback** and **First Pullback** are stateful across bars, so their
screeners show a **Phase** column: 🟢 *armed* → 🟡 *pullback forming* →
🔫 *trigger (entry)*.

The remaining Rayner Teo ideas — *pre-breakout*, *don't trade far from value*,
*avoid shorting higher-lows into resistance*, *ATR-based stop placement*, and
*volatility contraction precedes expansion* — are **rules and filters**, not
standalone entry signals, so they're folded into the strategies above (e.g. the
1-ATR stops, the SMA50 area-of-value gate, the MA-catches-price pullback filter)
rather than given their own empty tabs.

> **Not financial advice.** This is a research/backtesting tool. Backtests use
> next-bar/level fills and simplified assumptions; live results will differ. As
> Rayner says in the video: *don't take any of this at face value — validate it
> yourself before risking real money.*

---

## Run it on Streamlit Community Cloud (free, ~2 min)

1. **Create a GitHub repo** and push these files (see below).
2. Go to **[share.streamlit.io](https://share.streamlit.io)** → *Create app* →
   *Deploy a public app from GitHub*.
3. Point it at your repo, set **Main file path** to `ichimoku_dashboard.py`,
   and click **Deploy**.
4. First boot installs `requirements.txt` and starts the app. Done.

`runtime.txt` pins Python 3.12 and `.streamlit/config.toml` sets the dark theme —
Streamlit Cloud reads both automatically.

### Pushing to GitHub

```bash
# inside the ichimoku-suite/ folder
git init
git add .
git commit -m "Ichimoku strategy suite"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```

---

## Run it locally

```bash
# Python 3.11–3.13 recommended
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python3 -m streamlit run ichimoku_dashboard.py
```

Then open the URL it prints (usually http://localhost:8501).

> Run it with **`streamlit run`**, not `python ichimoku_dashboard.py` — the app
> is a Streamlit script, not a plain program.

---

## Files

```
ichimoku-suite/
├── ichimoku_dashboard.py     # the whole app (strategies + screeners + backtests + UI)
├── requirements.txt          # pinned dependencies
├── runtime.txt               # pins Python 3.12 on Streamlit Cloud
├── .gitignore
├── README.md
└── .streamlit/
    └── config.toml           # dark theme + server config
```

Everything is in the single `ichimoku_dashboard.py`; the other files are packaging.

---

## Notes & gotchas

- **Yahoo history caps** (enforced by the app per timeframe): 15 min → ~59 days,
  1 Hour → ~729 days, 4 Hour is resampled from 1h, 1 Day → ~10 years. The date
  picker clamps to these automatically.
- **Yahoo throttling.** If no price data loads, wait a minute and hit
  **↻ Force refresh** in the sidebar, or lower **Universe size**. Price data is
  cached for 5 minutes; the universe list for 6 hours.
- **Yahoo screener is optional.** Newer `yfinance` builds expose an equity
  screener; if yours doesn't, the app falls back to a built-in ~180-ticker
  large-cap list automatically. Nothing to configure.
- **Live auto-refresh** (sidebar toggle) needs `streamlit-autorefresh`, which is
  already in `requirements.txt`.
- **Speed.** A smaller universe and a longer timeframe (1 Hour / 1 Day) scan much
  faster than 15 min across 1,000 tickers.
- **`.TO` tickers** are Toronto-listed (TSX) and price in CAD.
