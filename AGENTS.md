# AGENTS.md — Operational Guide for AI Agents

## 1. Project Overview

**Project Name:** `tennis-fair-pricer` (Python package: `tennis_fair_pricer`)  
**Goal:** Build an end-to-end **Probabilistic Fair-Value Pricing Engine** for **Aces** and **Double Faults** in **ATP Tour & WTA Tour Best-of-3 (BO3)** matches.

From a single coherent joint distribution per match, the engine outputs fair (no-vig) lines, decimal odds, and optional simulated bookmaker margins (`0–10%`) for:
- **Player A** (main half-line + alternative line ladder)
- **Player B** (main half-line + alternative line ladder)
- **Match Total** (`A + B`)
- **Handicap / Most Aces or Double Faults** (`A - B`)

Two operating modes (compared formally in backtesting):
1. **Pure-Stats (Core):** 100% autonomous on historical match statistics (surface-specific Elo and serve/return rates estimate match length).
2. **Market-Informed (Optional):** Accepts pre-match Moneyline odds and calibrates serve-win probabilities in the BO3 simulator to match market-implied win probabilities.

**Scope Boundary:** This is a reference pricing & Data/ML/Quant portfolio project — **NOT** a `+EV`/Kelly betting bot, and **NO** bookmaker-specific scraper is included in the public repository.

---

## 2. Language Policy

- **English ONLY** for all code, identifiers, docstrings, comments, tests, configuration files, UI labels, `README.md`, `AGENTS.md`, and `docs/PLAN.md`.
- **Polish ONLY** for chat communication and educational walkthroughs with the user.

---

## 3. Workflow & Educational Checkpoint Rule (CRITICAL)

- Work strictly in **small phases** aligned with `docs/PLAN.md` (**Phases 1 to 8**) — **one phase at a time**.
- **NEVER** jump ahead to the next phase without explicit user approval.
- At the end of every phase:
  1. Run the phase's verification checks (`ruff check .`, `pytest -v`, CLI/data checks).
  2. Present a clear **Polish educational checkpoint** explaining *what* was built, *why* each mathematical/engineering choice was made, key trade-offs, and interview-ready takeaways.
  3. Append a plain-language Polish entry to `NOTATKI_EDUKACYJNE.txt` (local, gitignored) summarizing what was built, why, and the tools/concepts introduced in that phase.
  4. Update the phase status checkbox in `docs/PLAN.md`.
  5. Stop and wait for the user's review, questions, and confirmation before starting the next phase.

---

## 4. Technical Stack & Environment

- **Runtime & Packaging:** Python `3.11+` (`venv` + `pyproject.toml`, editable install `pip install -e ".[dev]"`).
- **Data & Storage:** `pandas`, `pyarrow` (Silver Parquet), `DuckDB` (analytical SQL views).
- **Modeling & Simulation:** `NumPy`, `SciPy`, `scikit-learn`, `LightGBM`.
- **Serving & UI:** `Typer` (CLI), `FastAPI`, `Pydantic v2`, `Streamlit`, `Plotly`.
- **Quality & Ops:** `pytest`, `ruff`, `Docker`, `docker-compose`, `GitHub Actions`.

---

## 5. Non-Negotiable Domain & Engineering Invariants

1. **Strict Anti-Leakage:**
   - Sort matches strictly by `(tourney_date, tourney_id, round_order, match_num)`.
   - Compute all player rates, Elo ratings, Empirical Bayes shrinkage priors, and Out-of-Time Court/Tournament Speed Indices strictly *before* the target match (including earlier rounds of the same tournament).
   - Guarded by automated future-masking invariance tests in `tests/test_anti_leakage.py`.
2. **Match Filtering Rules:**
   - **Tour-level ATP & WTA only** (exclude qualifiers and Challengers).
   - **BO5 matches** (ATP Grand Slams) **ARE** used to update historical player rates and Elo, but **EXCLUDED** from BO3 match-length modeling, BO3 backtest evaluation, and pricing.
   - **Walkovers (`W/O`)** are excluded completely.
   - **Retirements (`RET`)** with valid `svpt` may contribute to rate estimation (weighted by `svpt`), but are **EXCLUDED** from full-match BO3 evaluation.
3. **Target Symmetrization:**
   - Never train rate or match models on raw `winner`/`loser` column positions; always symmetrize to `Player A` vs `Player B` so side position carries zero target leakage.
4. **Data Provenance & Privacy:**
   - Raw historical `.csv`/`.xlsx` files are supplied locally by the user in `data/raw/` (with automated downloaders as optional/secondary support) and **MUST** remain gitignored.
   - Never hardcode bookmaker scrapers in the public repository; future external line comparisons use the generic `benchmark_compare` CSV interface.

---

## 6. Code Quality & Verification

- Keep modules small, single-purpose, well-typed, and cleanly decoupled (keep core pricing/modeling logic separate from FastAPI and Streamlit).
- Every phase containing code must pass `ruff check .` and `pytest -v` before the educational checkpoint.
- Never claim tests or checks pass unless actually run after the final edit of that phase.

---

## 7. Reference

See [docs/PLAN.md](docs/PLAN.md) for the full system architecture, mathematical formulation, target repository tree, and 8-phase progress tracker.
