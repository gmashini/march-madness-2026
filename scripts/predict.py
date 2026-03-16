"""
Generate win probabilities for all possible 2026 bracket matchups using blended model.

Final probability formula:
  P(team_a wins) = 0.50 × ML_model_prob
                 + 0.50 × historical_seed_matchup_rate
                 + clip(h2h_adjustment, -0.05, +0.05)
  ...then scaled by round-specific variance (more upsets in early rounds)

Writes: data/processed/predictions.json

HOW THIS FILE FITS IN THE PIPELINE:
  [xgb_model.pkl] + [current_teams.json] + [bracket.json]
      → predict.py
          → predictions.json   (used by build.py)

WHY BLEND MULTIPLE SIGNALS?
  The ML model is good at finding general patterns but may not capture
  everything. Historical seed rates encode 25 years of tournament wisdom.
  Blending prevents over-reliance on any single signal.

  Think of it like asking three experts and averaging their opinions:
    - Expert 1 (ML model): "Based on stats, Duke has a 78% chance"
    - Expert 2 (historian): "A 1-seed beats a 16-seed 99% historically"
    - Expert 3 (scout): "Kansas beat Duke twice this year (+2%)"
  The blended answer is more reliable than any one expert alone.
"""
from __future__ import annotations
import json
import sys
from itertools import combinations   # generates all unique pairs from a list
from pathlib import Path
import joblib
import numpy as np

ROOT = Path(__file__).parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"

# We reuse the blended probability functions from monte_carlo.py
# so prediction and simulation use exactly the same math.
sys.path.insert(0, str(Path(__file__).parent))
from monte_carlo import (
    blended_game_prob,    # combines ML + historical + H2H into one probability
    get_model_prob,       # runs the raw ML model for a team matchup
    load_h2h,             # loads head-to-head adjustment data
    load_seed_rates,      # loads Kaggle-derived seed matchup rates
)

# The six rounds of the NCAA tournament in order
ROUNDS = ["R64", "R32", "S16", "E8", "F4", "NCG"]
# R64=Round of 64 (First Round), R32=Second Round, S16=Sweet 16,
# E8=Elite Eight, F4=Final Four, NCG=National Championship Game


def compute_round_probs(
    teams: dict[str, dict],
    pipeline,
    features: list[str],
    h2h: dict[tuple, float],
    seed_rates: dict[tuple, float],
) -> dict:
    """
    For every possible team pairing across every round, compute the blended win probability.

    With 64 teams, there are 64×63÷2 = 2,016 unique pairs. For each pair we
    compute the probability for all 6 rounds (since the round affects how much
    upset variance we allow).

    Returns a nested dict: {team_name: {round_name: {opponent_name: probability}}}

    Example:
      probs["Duke"]["R64"]["UMBC"] = 0.987   → Duke has 98.7% chance to beat UMBC in R64
      probs["UMBC"]["R64"]["Duke"] = 0.013   → UMBC has 1.3% chance (adds to 100%)
    """
    team_names = list(teams.keys())
    # Initialize the output structure: every team × every round × every opponent
    probs: dict[str, dict[str, dict[str, float]]] = {t: {r: {} for r in ROUNDS} for t in team_names}

    # combinations() generates unique pairs without repetition
    # e.g. combinations(["A","B","C"], 2) → [("A","B"), ("A","C"), ("B","C")]
    for a_name, b_name in combinations(team_names, 2):
        a = teams[a_name]
        b = teams[b_name]

        # Get the raw ML model probability (before blending)
        model_p = get_model_prob(pipeline, features, a, b)

        # Get head-to-head adjustment (0.0 if they've never played)
        h2h_adj = h2h.get((a_name, b_name), 0.0)

        # Compute blended probability for each round
        # (the round matters because early rounds have more upsets)
        for round_name in ROUNDS:
            p = blended_game_prob(
                model_p,
                a.get("seed", 8),
                b.get("seed", 8),
                round_name,
                h2h_adj,
                seed_rates,
            )
            probs[a_name][round_name][b_name] = round(p, 4)
            probs[b_name][round_name][a_name] = round(1 - p, 4)  # complement adds to 1.0

    return probs


def compute_first_round_probs(
    bracket: dict,
    teams: dict,
    pipeline,
    features: list[str],
    h2h: dict[tuple, float],
    seed_rates: dict[tuple, float],
) -> dict:
    """
    Compute R64 (First Round) probabilities for the actual scheduled matchups.

    Unlike compute_round_probs() which covers all 2,016 possible pairings,
    this function specifically computes probabilities for the real games that
    will actually be played in Round 1 (e.g. 1-seed vs 16-seed as determined
    by the Selection Committee).

    Returns: {team_name: {opponent_name: probability}}
    """
    matchup_probs: dict[str, dict[str, float]] = {}

    for region, games in bracket.get("first_round", {}).items():
        for game in games:
            a_name = game["team_a"]    # higher seed (better team)
            b_name = game["team_b"]    # lower seed (underdog)

            # Look up each team's full stats; fall back to just their seed if not found
            a = teams.get(a_name, {"seed": game["seed_a"]})
            b = teams.get(b_name, {"seed": game["seed_b"]})

            model_p = get_model_prob(pipeline, features, a, b)
            h2h_adj = h2h.get((a_name, b_name), 0.0)

            p = blended_game_prob(
                model_p,
                a.get("seed", game["seed_a"]),
                b.get("seed", game["seed_b"]),
                "R64",
                h2h_adj,
                seed_rates,
            )
            # Store probability from both perspectives (they must sum to 1.0)
            matchup_probs.setdefault(a_name, {})[b_name] = round(p, 4)
            matchup_probs.setdefault(b_name, {})[a_name] = round(1 - p, 4)

    return matchup_probs


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # Load the trained model from disk
    model_path = MODELS_DIR / "xgb_model.pkl"
    if not model_path.exists():
        print(f"✗ Model not found: {model_path}")
        print("  Run: python scripts/train_model.py first")
        return

    current_path = PROCESSED_DIR / "current_teams.json"
    if not current_path.exists():
        print(f"✗ Current teams not found: {current_path}")
        print("  Run: python scripts/feature_engineering.py first")
        return

    bracket_path = ROOT / "data" / "raw" / "bracket.json"
    if not bracket_path.exists():
        print(f"✗ Bracket not found: {bracket_path}")
        return

    print("Loading model and team data...")
    saved    = joblib.load(model_path)
    pipeline = saved["pipeline"]   # the trained XGBoost pipeline (scaler + model)
    features = saved["features"]   # the list of feature names (must match training)

    teams   = json.loads(current_path.read_text())
    bracket = json.loads(bracket_path.read_text())

    # Load optional enrichment data
    h2h        = load_h2h(PROCESSED_DIR / "h2h_records.json")
    seed_rates = load_seed_rates(PROCESSED_DIR / "seed_matchup_rates.json")
    print(f"  Teams: {len(teams)}, H2H pairs: {len(h2h)}, Kaggle seed rates: {len(seed_rates)}")

    # Compute probabilities for actual R64 matchups (the real scheduled games)
    print("\nComputing first-round blended matchup probabilities...")
    r64_probs = compute_first_round_probs(bracket, teams, pipeline, features, h2h, seed_rates)

    # Compute probabilities for all 2,016 possible pairings × 6 rounds
    # This is used by the Monte Carlo simulation which can create any matchup
    print("Computing all pairwise blended matchup probabilities...")
    all_probs = compute_round_probs(teams, pipeline, features, h2h, seed_rates)

    output = {
        "r64_matchups":  r64_probs,   # actual first-round matchups
        "all_matchups":  all_probs,   # every possible matchup (for simulation)
        "features_used": features,    # which features the model was trained on
    }

    out_path = PROCESSED_DIR / "predictions.json"
    out_path.write_text(json.dumps(output, indent=2))
    print(f"\n✓ Predictions saved → {out_path}")

    # Print a sample of first-round predictions to verify reasonableness
    sample_teams = list(teams.keys())[:3]
    for t in sample_teams:
        if t in r64_probs:
            opp, p = next(iter(r64_probs[t].items()))
            print(f"  {t} vs {opp}: {p:.1%} blended win probability")


if __name__ == "__main__":
    main()
