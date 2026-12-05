# Kuber — Real-World Macro Scenario & Market Risk Engine

**Kuber** is an Aladdin-inspired, open-source quantitative scenario stress-testing, historical twin-matching, and market impact engine for **US and Indian equities**.

It combines **28 years of real market data (`1998–present`)**, **live news ingestion**, **local or cloud LLM event-to-factor translation** (LM Studio, Ollama, Gemini, OpenAI, or rule-based), **crisis-regime Monte Carlo risk modeling**, and an **out-of-sample backtester + live prediction verifier**.

---

## Key Capabilities

- **Multi-Market Macro Factor Engine (`kuber/factor_engine.py`, `kuber/data_loader.py`):**
  - **US Mode:** Models sensitivities to `SPY` (Market), `CL=F` (WTI Oil), `^TNX` (10Y Yield), `^VIX` (Volatility), `GC=F` (Gold), `DX-Y.NYB` (USD), and `SMH` (Semis).
  - **India Mode (Auto-Detected):** Automatically switches to `^NSEI` (Nifty 50), `BZ=F` (Brent Crude), `^INDIAVIX`, and `INR=X` (USD/INR) for `.NS`, `.BO`, `^NSEI`, and `^BSESN` queries.
  - **Crisis-Regime & EWMA Volatility:** Up-weights stress days and blends 20-day EWMA residual volatility into 5,000-path correlated Monte Carlo simulations (`90%` range, `95% VaR`, `95% CVaR`).
- **Live News + Local/Cloud LLM Shock Mapper (`kuber/news_llm.py`):**
  - Fetches recent headlines (last 3–7 days) from Google News RSS with automatic Bing News RSS fallback.
  - Translates any natural-language event into calibrated factor shocks and `transient` vs. `structural` persistence using **LM Studio** (e.g., `qwen/qwen3-vl-8b`), **Ollama**, **Gemini (`GOOGLE_API_KEY`)**, **OpenAI (`OPENAI_API_KEY`)**, or a deterministic fallback.
- **Data-Driven Historical Twins (`kuber/scenarios.py`):**
  - Scans 1998–present market history to find the top 5 historical windows whose macro factor moves best match any scenario, blending them (`75%` Factor Model + `25%` Historical Twins).
- **Physical Oil Curve & Fundamentals (`kuber/commodity_curve.py`, `kuber/fundamentals.py`):**
  - Checks front-vs.-deferred crude futures (`Backwardation` vs. `Contango`) during oil shocks.
  - Pulls Forward P/E, Revenue Growth, EPS Surprises, Options ATM IV, Put/Call OI ratio, and 10-day Volume Flow.
- **Query-Aware Briefs & Live Accuracy Tracking (`kuber/presenter.py`, `kuber/tracker.py`, `kuber/backtest.py`):**
  - Adapts output into **Single-Stock Spotlight**, **Crisis & Risk Stress-Test**, or **Market & Sector Outlook**.
  - Auto-logs every forecast and verifies it against actual market closes via `./ask verify`.

---

## Quick Start

### 1. Clone & Install
```bash
git clone https://github.com/Chetan-Kansal/Kuber.git
cd Kuber
python3 -m venv kuber/.venv
kuber/.venv/bin/pip install -r requirements.txt
chmod +x ask
```

### 2. Optional: Connect a Local LLM (LM Studio) or API Key
- **LM Studio (Free, Local):** Load a model (e.g., `qwen/qwen3-vl-8b` or `Qwen2.5-7B-Instruct`) and start the Local Server at `http://127.0.0.1:1234`.
- **Or Cloud API:** `export GOOGLE_API_KEY="..."` or `export OPENAI_API_KEY="..."`.

---

## Usage

```bash
# Interactive mode
./ask

# Stress-test any geopolitical or macro event
./ask "Iran war oil crisis"

# Single-stock spotlight
./ask "Nvidia stock today"

# Indian market (auto-selects Nifty 50, Sensex, and NSE blue chips in ₹)
./ask "indian stock market nifty 50 outlook tomorrow" --horizon 1

# Custom watchlist & full quant tables
./ask "chip competition outlook" --tickers AMD NVDA INTC QQQ --detailed

# Verify past logged predictions against actual market closes
./ask verify

# Run strict out-of-sample historical crisis backtest
./ask backtest
```

---

## Project Structure

```text
├── ask                      # One-line CLI & interactive launcher
├── requirements.txt         # Python dependencies
└── kuber/
    ├── cli.py               # Entry point & orchestration
    ├── data_loader.py       # US & India market data + resilient CSV caching
    ├── factor_engine.py     # Crisis-regime OLS + EWMA Monte Carlo engine
    ├── scenarios.py         # Scenario library & multi-decade historical twin search
    ├── news_llm.py          # Google/Bing News RSS + LM Studio/Ollama/Gemini/OpenAI mapper
    ├── fundamentals.py      # Fundamentals, EPS surprises, options IV & volume flow
    ├── commodity_curve.py   # Oil futures backwardation/contango signal
    ├── multi_agent.py       # Institutional & retail order-flow simulation
    ├── presenter.py         # Query-aware plain-English brief formatter
    ├── tracker.py           # Live prediction logger & ./ask verify scorecard
    ├── backtest.py          # Out-of-sample historical shock backtester
    └── alpha_engine.py      # Cross-sectional alpha & risk-parity sizing
```

---

> **Disclaimer:** Kuber is a quantitative risk-modeling and scenario-analysis tool for research and educational purposes. It is not financial or investment advice.
