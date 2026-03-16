# March Madness 2026 — ML Bracket Predictor

XGBoost model + 20,000 Monte Carlo bracket simulations. Static HTML/JS dashboard.

## Quick Start

```bash
# Install dependencies
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Build (uses existing scraped data + trained model)
python scripts/build.py

# Open UI
open site/index.html
```

## Full Rebuild (re-scrape + retrain)

```bash
python scripts/build.py --full
```

## Upgrade with Kaggle Historical Data (recommended)

The model currently uses seed-only synthetic training data. For a proper ML model trained on 25 years of real tournament results:

1. Download from: https://www.kaggle.com/competitions/march-machine-learning-mania-2025
2. Extract CSVs to `data/kaggle/`
3. Required files: `MTeams.csv`, `MNCAATourneyResults.csv`, `MNCAATourneySeeds.csv`, `MRegularSeasonCompactResults.csv`
4. Run: `python scripts/build.py --full`

With Kaggle data, model accuracy will be ~70-74% (vs 100% on deterministic seed-only data).

## Project Structure

```
scripts/
  scrape_bracket.py      # ESPN API → 64-team bracket
  scrape_stats.py        # sports-reference.com → 2025-26 team stats (365 teams)
  scrape_odds.py         # Public odds → championship implied probabilities
  feature_engineering.py # Merge Kaggle history + current stats → training set
  train_model.py         # XGBoost classifier with 5-fold CV
  predict.py             # Win probabilities for all bracket matchups
  monte_carlo.py         # 20,000 simulations → advancement percentages
  build.py               # Master script → site/bracket_data.json

site/
  index.html             # Static SPA
  main.js                # Rendering engine (no framework)
  styles.css             # Engineering dashboard aesthetic
  bracket_data.json      # Generated output (gitignored)

data/
  kaggle/                # Drop Kaggle CSVs here
  raw/                   # Scraped JSON files
  processed/             # Training set, team features, predictions

models/
  xgb_model.pkl          # Trained classifier (gitignored)
```

## Dashboard Sections

- **Top Contenders** — Model vs market odds cards for top 12 teams
- **2026 Bracket** — All 64 teams by region, color-coded by champion probability
- **Model vs Market** — Sortable table with edge column (Δ model − market)
- **Monte Carlo Results** — Round-by-round advancement bars, switchable by round
- **Upset Watch** — High-seed teams with significant upset probability
- **Team Stats** — Full sortable stats table (PPG, FG%, SOS, adj. efficiency, etc.)
- **Team Modal** — Click any team for full stats + Monte Carlo advancement breakdown
