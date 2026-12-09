# Kuber — Real-World Macro Scenario & Market Risk Engine

**Kuber** is an Aladdin-inspired, open-source quantitative scenario stress-testing, historical twin-matching, and market impact engine for **US and Indian equities**.

It combines **28 years of real market data (`1998–present`)**, **live news ingestion**, **local or cloud LLM event-to-factor translation** (LM Studio, Ollama, Gemini, OpenAI, or rule-based), **crisis-regime Monte Carlo risk modeling**, and an **out-of-sample backtester + live prediction verifier**.

---

## Architecture and diagrams

Kuber starts with a *what-if* question. For example, a disruption in the Strait of Hormuz can be represented as a rise in oil prices alongside changes in equities, volatility and other factors. Kuber estimates how each asset responds, simulates a range of returns and finds historical windows with similar factor moves.

![Scenario-to-risk architecture showing how a scenario, market data and holdings feed the shock mapper, risk engine and analyst dashboard.](docs/diagrams/architecture.png)

[Component map](docs/diagrams/component-map.svg) · [Engineering view](docs/diagrams/01-system.svg)

<details>
<summary><strong>Follow an analysis request</strong></summary>

The dashboard sends the event, horizon and optional holdings to `POST /api/analyze`. The API maps the event to factor shocks, loads prices and runs the stress test. It returns the results and historical comparisons to the dashboard.

![Request flow between the dashboard, FastAPI controller, scenario mapper, market data adapters and risk engine.](docs/diagrams/analysis-request.png)

[API handler](kuber/api.py) · [API sequence](docs/diagrams/api-sequence.svg) · [Engineering view](docs/diagrams/02-request.svg)

</details>

<details>
<summary><strong>See how the risk engine estimates downside</strong></summary>

Kuber fits each asset’s sensitivity to the market factors using historical returns. The scenario sets the factor shocks. The API runs 5,000 simulations to estimate the range of outcomes. Value at risk gives a loss threshold. Conditional value at risk gives the average loss in the tail beyond that threshold.

![Fitted factor exposures and scenario shocks feed a simulation that produces a portfolio return distribution and tail-loss estimates.](docs/diagrams/risk-engine.png)

[Factor model and simulation](kuber/factor_engine.py) · [Engineering view](docs/diagrams/03-model.svg)

</details>

<details>
<summary><strong>Distinguish the initial impact from subsequent drift</strong></summary>

In the paper’s five-trading-day evaluation, **impact** runs from the close before the event (day −1) to day +4. **Drift** runs from the event-day close (day 0) to day +5. Starting at a different close changes whether the event-day move counts toward the measured return.

![Timeline with separate fit cutoffs and five-trading-day windows for impact and drift around event day zero.](docs/diagrams/impact-drift.png)

[Evaluation timeline in detail](docs/diagrams/04-windows.svg)

</details>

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
