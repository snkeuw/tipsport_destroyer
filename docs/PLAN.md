# Technical Design & Implementation Roadmap: `tennis-fair-pricer`

> **Package:** `tennis_fair_pricer`  
> **Domain:** Probabilistic Fair-Value Pricing Engine for ATP & WTA Tour Best-of-3 (BO3) Match Statistics (**Aces** and **Double Faults**)  
> **Working Style:** 8 small, test-verified phases with an educational checkpoint in Polish after every phase.

---

## 1. Executive Summary & Goals

`tennis-fair-pricer` estimates full discrete probability distributions and coherent fair-value lines/odds for **Aces** and **Double Faults** in upcoming **ATP Tour** and **WTA Tour** Best-of-3 matches where reference market quotes are not yet available.

### Dual Purpose
1. **Practical Reference Tool:** Generate theoretically well-calibrated main half-lines, alternative line ladders, match totals, and handicaps — with fair (no-vig) odds and an optional simulated bookmaker margin (`0–10%`).
2. **Flagship Data / ML / Quant Portfolio Project:** Demonstrate end-to-end engineering rigor — DuckDB + Parquet analytical storage, leak-free temporal feature engineering, stochastic Markov/Monte Carlo tennis simulation, overdispersed count modeling (Beta-Binomial), Proper Scoring Rules backtesting, FastAPI serving, Streamlit/Plotly visualization, Docker, and CI.

### Explicit Scope Exclusions (v1)
- No `+EV` edge finder or Kelly staking module.
- No hardcoded bookmaker scraper in the public repository (external market validation uses the generic `benchmark_compare` CSV interface).
- No qualifiers or Challenger-level matches.

---

## 2. Scope & Data Strategy

- **Competitions:** ATP Tour and WTA Tour main-draw BO3 targets (`best_of == 3`).
- **Time Horizon & Splits:**
  - `2013–2014`: Feature & Elo warmup window (state initialization only).
  - `2015–2024`: Expanding / walk-forward training and validation window.
  - `2025–2026`: **Frozen out-of-sample holdout test set** (never used for hyperparameter tuning).
- **Data Sources (`data/raw/`):**
  - User-supplied local `.csv` files placed in `data/raw/` (e.g., TML-Database format for ATP, Sackmann/archive format for WTA, and optional `tennis-data.co.uk` historical Moneyline odds `PSW`/`PSL`/`AvgW`/`AvgL` for Market-Informed comparisons).
  - In **Phase 2**, we will inspect the user-provided files first, standardize directory placement, map columns into a unified **Silver Parquet** schema, and expose **DuckDB** analytical views. Automated downloaders remain optional/secondary.

---

## 3. System Architecture

```mermaid
flowchart TD
    subgraph DataLayer["1. Data Ingestion & Storage"]
        ATP["Local ATP CSVs (TML Schema, 2013-2026)"]
        WTA["Local WTA CSVs (Sackmann Schema, 2013-2026)"]
        ODDS["Optional Historical ML Odds (tennis-data.co.uk)"]
        RAW["data/raw/ -> Silver Parquet"]
        DDB["DuckDB Analytical Views"]
        ATP --> RAW
        WTA --> RAW
        ODDS --> RAW
        RAW --> DDB
    end

    subgraph FeatureLayer["2. Leak-Free Temporal Feature Engine"]
        ELO["Surface-Specific & Overall Elo"]
        EWMA["Recency-Weighted Serve/Return Rates"]
        EB["Empirical Bayes Shrinkage"]
        CSI["Out-of-Time Court/Tournament Speed Index"]
        DDB --> ELO & EWMA & EB & CSI
    end

    subgraph ModelLayer["3. Structural Probabilistic Engine"]
        RATES["Rate Models (LightGBM / Ridge): p_spw, p_ace, p_df"]
        CAL["Optional ML Odds Calibration (Brent Root-Finding)"]
        SIM["Vectorized BO3 Tennis Simulator (NumPy, 10k Paths)"]
        BB["Beta-Binomial Count Sampling (Overdispersion)"]
        ELO & EWMA & EB & CSI --> RATES
        RATES --> CAL
        CAL --> SIM
        SIM --> BB
    end

    subgraph EvalPricing["4. Evaluation & Pricing"]
        BT["Walk-Forward Backtest (NLL, CRPS, Brier, PIT/ECE)"]
        BASE["Baselines: Historical Poisson + Direct LightGBM"]
        PRICER["Fair-Value Pricer (Player, Total, Hcp + Margin)"]
        BENCH["benchmark_compare (Generic External Lines CSV)"]
        BB --> BT
        BASE --> BT
        BB --> PRICER
        PRICER --> BENCH
    end

    subgraph AppLayer["5. Serving & UI"]
        API["FastAPI REST Service"]
        UI["Streamlit + Plotly Interactive Dashboard"]
        PRICER --> API
        PRICER --> UI
        BT --> UI
    end
```

---

## 4. Mathematical Formulation

### 4.1 Physical Decomposition & Overdispersion (Beta-Binomial)
Rather than predicting raw match totals directly, each player's count $Y_i$ (aces or double faults) is decomposed into per-serve-point intensity $\hat{p}_i$ and match exposure $N_i$ (service points played):

$$Y_i \mid N_i \sim \text{Beta-Binomial}\!\left(N_i,\; \kappa_i \hat{p}_i,\; \kappa_i (1 - \hat{p}_i)\right), \quad i \in \{A, B\}$$

where:
- $\hat{p}_i \in (0, 1)$ is the predicted ace (or double-fault) rate per service point for the specific server, returner, surface, and tournament speed context.
- $\kappa_i > 0$ is the concentration parameter (inverse overdispersion), estimated via Maximum Likelihood Estimation (MLE) on validation pairs $(Y_i, N_i)$ separately per `(tour, stat_type)`. This captures match-to-match variance (weather, daily form, tactical shifts) and prevents underestimating tail probabilities on alternative lines.

### 4.2 Joint Match-Length Simulation $(N_A, N_B)$
- Given predicted serve-point win probabilities $(p_{\text{spw}, A}, p_{\text{spw}, B})$, a vectorized NumPy Monte Carlo simulator runs $M = 10\,000$ independent BO3 matches following exact tennis rules (points with deuce/advantage, 6-game sets with 2-game margin, 7-point tie-breaks at 6–6).
- On every simulated path $m \in \{1, \dots, M\}$, we observe $(N_A^{(m)}, N_B^{(m)})$ and draw $(Y_A^{(m)}, Y_B^{(m)})$.
- Because both players share the same simulated match length (2 quick sets vs 3 tight sets), the induced joint distribution preserves positive correlation and guarantees exact mathematical coherence across:
  - **Player A** ($Y_A$) and **Player B** ($Y_B$),
  - **Match Total** ($S = Y_A + Y_B$),
  - **Handicap / Most** ($D = Y_A - Y_B$).

### 4.3 Optional Moneyline Calibration (`Market-Informed` Mode)
When pre-match Moneyline odds $(o_A, o_B)$ are supplied:
1. Devig the market odds (proportional or power method) to obtain market-implied win probability $p_{\text{mkt}, A}$.
2. Using exact analytical Markov chain formulas for BO3 match win probability $P_{\text{BO3}}(p_{\text{spw}, A}, p_{\text{spw}, B})$ (Barnett & Clarke / O'Malley), solve for the 1D symmetric shift $\delta$ via Brent's root-finding method (`scipy.optimize.brentq`):

$$P_{\text{BO3}}\!\left(p_{\text{spw}, A} + \delta,\; p_{\text{spw}, B} - \delta\right) = p_{\text{mkt}, A}$$

This aligns match win probability and expected match competitiveness with the market while preserving the combined match hold environment.

### 4.4 Fair Pricing, Ladders & Margin Simulation
- **Main Half-Line:** $L^* = k + 0.5$ minimizing $|P(Y > k + 0.5) - 0.5|$.
- **Alternative Line Ladder:** $L^* \pm \{1, 2, 3\}$ half-lines (clamped to valid support).
- **Distribution Summaries:** Mean, median, standard deviation, 80% and 90% quantile intervals, and discrete PMF.
- **Odds & Margin:** Fair no-vig decimal odds are $1 / p$. An optional simulated margin slider ($m \in [0\%, 10\%]$) applies bookmaker overround via proportional or power scaling for visual comparison against market boards.

### 4.5 Evaluation Metrics (Proper Scoring Rules)
Models (`HistoricalPoissonBaseline`, `DirectLightGBMBaseline`, `StructuralPricerModel` Pure-Stats, and `StructuralPricerModel` Market-Informed) are compared out-of-sample using:
- **Discrete Negative Log-Likelihood (NLL)** over full PMFs,
- **Continuous Ranked Probability Score (CRPS)** for discrete counts,
- **Half-Line Binary Log-Loss & Brier Score** evaluated at the model/empirical median half-line,
- **PIT (Probability Integral Transform) histograms & ECE** for calibration diagnostics.

---

## 5. Anti-Leakage & Domain Rules

1. **Strict Chronology:** Sort all matches by `(tourney_date, tourney_id, round_order, match_num)`. Online state updates occur strictly *after* feature extraction for each match (including within the same tournament across rounds).
2. **BO5 vs BO3 Handling:** ATP Grand Slam BO5 matches update player Elo and per-point serve/return rates, but are excluded from BO3 length calibration, BO3 evaluation, and BO3 pricing.
3. **Retirements & Walkovers:** `W/O` matches are dropped entirely. `RET` matches with valid `svpt` contribute to rate estimation (weighted by `svpt`), but are excluded from full-match BO3 evaluation.
4. **Symmetrization:** Training and evaluation tables map `winner`/`loser` into randomized/deterministic `Player A` vs `Player B` slots so feature side carries no target information.

---

## 6. Target Repository Layout

```text
tennis-fair-pricer/
├── AGENTS.md                       # Operational & invariance rules for AI agents
├── pyproject.toml                  # Dependencies, ruff, pytest, CLI entrypoints
├── README.md                       # English portfolio README with benchmark results
├── Dockerfile                      # Container image for API & Streamlit
├── docker-compose.yml              # Local multi-service startup
├── .github/workflows/ci.yml        # Automated ruff + pytest CI
├── configs/
│   └── default.yaml                # Years, decay half-lives, MC paths, split dates
├── docs/
│   └── PLAN.md                     # Technical design & 8-phase progress tracker
├── sql/
│   └── analytics_views.sql         # DuckDB analytical views over Silver Parquet
├── data/                           # Gitignored datasets & model artifacts
│   ├── raw/                        # User-provided raw CSV/XLSX files
│   ├── processed/                  # Cleaned Silver Parquet & feature tables
│   └── artifacts/                  # Trained models, kappa MLE, backtest reports
├── src/
│   └── tennis_fair_pricer/
│       ├── __init__.py
│       ├── config.py               # Pydantic Settings / YAML config loader
│       ├── cli.py                  # Typer CLI (ingest, features, train, backtest, price)
│       ├── data/
│       │   ├── ingest.py           # Local CSV discovery/validation + optional downloaders
│       │   ├── clean.py            # Unified ATP/WTA schema, RET/WO flags, odds matching
│       │   └── store.py            # Parquet I/O + DuckDB connection & query helpers
│       ├── features/
│       │   ├── elo.py              # Overall & surface-specific Elo (online, leak-free)
│       │   ├── rates.py            # Recency-weighted EWMA + Empirical Bayes shrinkage
│       │   ├── court_speed.py      # Out-of-time tournament Ace/Hold Speed Index
│       │   └── pipeline.py         # Chronological feature builder + A/B symmetrization
│       ├── models/
│       │   ├── simulator.py        # Analytic Markov BO3 + Vectorized NumPy MC simulator
│       │   ├── calibration.py      # ML odds devigging, Brent calibration, Beta-Binomial MLE
│       │   ├── rate_models.py      # LightGBM & Ridge rate models (weighted by svpt)
│       │   ├── baselines.py        # Historical Poisson & Direct LightGBM baselines
│       │   └── structural.py       # StructuralPricerModel (Pure-Stats & Market-Informed)
│       ├── evaluation/
│       │   ├── metrics.py          # NLL, CRPS, Half-Line LogLoss/Brier, PIT, ECE
│       │   ├── backtest.py         # Walk-forward (2015-2024) + Holdout (2025-2026)
│       │   └── benchmark.py        # Generic external market lines comparison module
│       ├── pricing/
│       │   ├── odds.py             # Fair odds, devigging, proportional/power margin
│       │   └── pricer.py           # MatchPricingResult (A, B, Total, Handicap ladders)
│       ├── api/
│       │   ├── schemas.py          # Pydantic v2 request/response contracts
│       │   └── app.py              # FastAPI REST endpoints
│       └── ui/
│           └── dashboard.py        # Streamlit + Plotly interactive app
└── tests/
    ├── test_config.py
    ├── test_data_clean.py
    ├── test_anti_leakage.py
    ├── test_simulator.py
    ├── test_pricing.py
    └── test_api.py
```

---

## 7. Phased Implementation Roadmap & Progress Tracker

> **Rule:** Execute **one phase at a time**, verify with tests/checks, deliver a Polish educational checkpoint, update the status below, and wait for user approval before proceeding.

- [x] **Phase 1: Project Foundation & Engineering Environment**
  - **Deliverables:** `pyproject.toml`, `.gitignore`, `configs/default.yaml`, `src/tennis_fair_pricer/__init__.py`, `config.py`, `cli.py`, `tests/test_config.py`, local `.venv` (Python `3.11.9`, editable install).
  - **Verification:** `ruff check .`, `pytest -v`, `tennis-pricer --help`.
  - **Educational Checkpoint:** `src-layout`, `pyproject.toml`, Pydantic-based configuration, and linting/testing workflow.

- [x] **Phase 2: Raw CSV Organization, Cleaning, Silver Parquet + DuckDB & EDA**
  - **Deliverables:** Inspect and organize user-supplied CSVs in `data/raw/`, build `data/ingest.py`, `data/clean.py`, `data/store.py`, `sql/analytics_views.sql`, `tests/test_data_clean.py`.
  - **Verification:** `tennis-pricer ingest`, `pytest tests/test_data_clean.py`, and EDA report (ATP/WTA match counts 2013–2026, `ace`/`df`/`svpt` completeness, surface distributions, optional ML odds match rate).
  - **Educational Checkpoint:** Schema unification, why Parquet + DuckDB over raw CSVs, handling `RET`/`W/O`/BO5, and fuzzy/date-based player name matching.

- [x] **Phase 3: Leak-Free Temporal Feature Engine**
  - **Deliverables:** `features/elo.py`, `features/rates.py` (EWMA + Empirical Bayes shrinkage), `features/court_speed.py`, `features/pipeline.py` (A/B symmetrization), `tests/test_anti_leakage.py`.
  - **Verification:** `pytest tests/test_anti_leakage.py` (strict future-masking invariance: mutating matches $> T$ changes zero bits of features $\le T$) + feature correlation sanity check.
  - **Educational Checkpoint:** Target symmetrization, Empirical Bayes cold-start shrinkage, out-of-time tournament speed index, and formal leakage testing.

- [x] **Phase 4: Vectorized BO3 Simulator, Moneyline Calibration & Beta-Binomial MLE**
  - **Deliverables:** `models/simulator.py` (exact analytical Markov BO3 + vectorized NumPy MC simulator), `models/calibration.py` (Brent calibration + Beta-Binomial $\kappa$ MLE), `tests/test_simulator.py`.
  - **Verification:** `pytest tests/test_simulator.py` (MC convergence to exact Markov probability, symmetry, speed benchmark) + Binomial vs Beta-Binomial tail-fit check.
  - **Educational Checkpoint:** Markov chain math for tennis scoring, NumPy vectorization, overdispersion mechanics, and Moneyline calibration without distorting match pace.

- [x] **Phase 5: Rate Models, Baselines & Walk-Forward Backtest (2015–2026)**
  - **Deliverables:** `models/rate_models.py`, `models/baselines.py` (`HistoricalPoissonBaseline`, `DirectLightGBMBaseline`), `models/structural.py`, `evaluation/metrics.py`, `evaluation/backtest.py`.
  - **Verification:** Walk-forward run (`2015–2024`) + frozen holdout report (`2025–2026`) comparing all 4 models across ATP/WTA, Aces/DF, and surfaces (NLL, CRPS, Half-Line Log-Loss/Brier, PIT/ECE).
  - **Educational Checkpoint:** Interpreting Proper Scoring Rules, reliability/PIT diagnostics, and quantifying the value of structural BO3 modeling vs Market-Informed calibration.

- [x] **Phase 6: Fair-Value Pricing Engine & `benchmark_compare`**
  - **Deliverables:** `pricing/odds.py` (fair odds, proportional/power devigging, 0–10% simulated margin), `pricing/pricer.py` (`MatchPricingResult`), `evaluation/benchmark.py` (generic external lines CSV comparator), `tests/test_pricing.py`.
  - **Verification:** `pytest tests/test_pricing.py` + sample CLI pricing outputs for flagship ATP & WTA matchups + synthetic CSV test for `benchmark_compare`.
  - **Educational Checkpoint:** Devigging mechanics (proportional vs power method), probability axioms across correlated markets, and clean domain objects.

- [x] **Phase 7: FastAPI REST Service & Streamlit/Plotly Interactive Dashboard**
  - **Deliverables:** `api/schemas.py`, `api/app.py`, `ui/dashboard.py`, `tests/test_api.py`.
  - **Verification:** `pytest tests/test_api.py`, local FastAPI (`/docs`) and Streamlit manual verification (match pricing view, PMF plots, margin slider, backtest diagnostics tab).
  - **Educational Checkpoint:** REST API contracts with FastAPI + Pydantic v2 and clean separation between pricing engine and presentation layers.

- [ ] **Phase 8: Containerization, CI & Portfolio Polish**
  - **Deliverables:** `Dockerfile`, `docker-compose.yml`, `.dockerignore`, `.github/workflows/ci.yml`, full English `README.md`.
  - **Verification:** Full `ruff check . && pytest -v`, clean `git status`, recruiter-ready `README.md` review, plus tailored CV bullet points and mock technical interview Q&A.
  - **Educational Checkpoint:** Final portfolio review through a Data/ML/Quant recruiter's lens.
