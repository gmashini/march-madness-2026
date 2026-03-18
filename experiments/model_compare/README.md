# Model Compare

This experiment is separate from the main bracket pipeline. It builds a richer
historical tournament dataset from Kaggle's detailed men's results and compares
multiple models using season-based backtesting.

Why this exists:
- Avoids leakage from random fold splits across mirrored game rows.
- Uses richer features than the main pipeline.
- Produces a repeatable benchmark you can compare to the current model.

## Features

The comparison dataset includes:
- seed and seed difference
- win percentage and average scoring margin
- pace-adjusted offense, defense, and net rating
- shooting efficiency (`efg_pct`, `ft_rate`)
- possession features (`tov_pct`, `orb_pct`, `drb_pct`)
- assist, steal, and block rates
- opponent-adjusted schedule strength proxy
- late-season Massey rating aggregates

Each matchup row stores both team-level values and `team_a - team_b` deltas.

## Models

The benchmark trains:
- `seed_logit`
- `logit_rich`
- `rf_rich`
- `hgb_rich`
- `xgb_rich`

## Run

```bash
python3 experiments/model_compare/compare_models.py
```

Outputs:
- `experiments/model_compare/output/model_comparison.json`
- `experiments/model_compare/output/model_comparison.csv`

To train the best backtested model on all historical seasons and score the 2026 field:

```bash
python3 experiments/model_compare/predict_2026.py
```

Additional outputs:
- `experiments/model_compare/output/best_model.joblib`
- `experiments/model_compare/output/current_team_features.json`
- `experiments/model_compare/output/predictions_2026.json`
