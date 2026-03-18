"""
Master build script — assembles all data into dead-reckoning-site/march-madness/bracket_data.json.
Runs predict.py + monte_carlo.py, then merges everything into one output file.

HOW THIS FILE FITS IN THE PIPELINE:
  This is the FINAL STEP. It orchestrates all the other scripts and produces
  the bracket_data.json file that the website reads.

  Full pipeline:
    scrape_bracket.py    → data/raw/bracket.json
    scrape_stats.py      → data/raw/team_stats.json
    scrape_odds.py       → data/raw/odds.json
    feature_engineering.py → data/processed/training_set.csv
                           → data/processed/current_teams.json
    train_model.py       → models/xgb_model.pkl
    predict.py           → data/processed/predictions.json
    monte_carlo.py       → data/processed/monte_carlo_results.json
    build.py             → dead-reckoning-site/march-madness/bracket_data.json  ← THIS FILE

Usage:
  python scripts/build.py          # Use existing scraped data + trained model (fast)
  python scripts/build.py --full   # Rescrape + retrain + rebuild (slow, ~5 minutes)

The --full flag is useful at the start of the tournament or after significant
roster changes. A normal build skips scraping/training if files already exist.
"""
from __future__ import annotations
import json
import random
import subprocess   # run other Python scripts as subprocesses
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT         = Path(__file__).parent.parent
RAW_DIR      = ROOT / "data" / "raw"
PROCESSED_DIR= ROOT / "data" / "processed"
MODELS_DIR   = ROOT / "models"
# Output goes directly to the website directory so it can be served immediately
SITE_DIR     = ROOT / ".." / "dead-reckoning-site" / "march-madness"
COMPARE_OUTPUT_DIR = ROOT / "experiments" / "model_compare" / "output"


def run(script: str, label: str) -> bool:
    """
    Run one of the pipeline scripts as a subprocess.

    We run each script in a fresh Python process (subprocess) rather than
    importing and calling them directly. Benefits:
    - Cleaner isolation: each script's state doesn't interfere with others
    - Better error reporting: we can see the full output of each script
    - Easier debugging: you can run any script standalone and get the same result

    Returns True if the script succeeded (exit code 0), False if it failed.
    """
    print(f"\n{'─'*60}")
    print(f"  Running: {label}")
    print(f"{'─'*60}")
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / script)],
        cwd=ROOT
    )
    if result.returncode != 0:
        print(f"  ✗ {label} failed (exit {result.returncode})")
        return False
    return True


def run_project_script(script_path: Path, label: str) -> bool:
    """Run an arbitrary Python script inside the project tree."""
    print(f"\n{'─'*60}")
    print(f"  Running: {label}")
    print(f"{'─'*60}")
    result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=ROOT
    )
    if result.returncode != 0:
        print(f"  ✗ {label} failed (exit {result.returncode})")
        return False
    return True


def check_prerequisites() -> dict[str, bool]:
    """
    Check which intermediate files already exist from previous runs.

    This lets us skip steps that haven't changed:
    - If bracket.json exists and we're not doing a --full build, skip scraping
    - If xgb_model.pkl exists, skip training
    - etc.

    Returns a dict of {file_name: exists_boolean}
    """
    return {
        "bracket":       (RAW_DIR / "bracket.json").exists(),
        "stats":         (RAW_DIR / "team_stats.json").exists(),
        "odds":          (RAW_DIR / "odds.json").exists(),
        "training_set":  (PROCESSED_DIR / "training_set.csv").exists(),
        "current_teams": (PROCESSED_DIR / "current_teams.json").exists(),
        "model":         (MODELS_DIR / "xgb_model.pkl").exists(),
        "predictions":   (PROCESSED_DIR / "predictions.json").exists(),
        "monte_carlo":   (PROCESSED_DIR / "monte_carlo_results.json").exists(),
        "compare_predictions": (COMPARE_OUTPUT_DIR / "predictions_2026.json").exists(),
    }


# Standard first-round seed pairings (1v16, 8v9, etc.)
SEED_PAIRS_R64 = [(1,16),(8,9),(5,12),(4,13),(6,11),(3,14),(7,10),(2,15)]


def compute_predicted_bracket(bracket: dict, predictions: dict,
                              seed: int = 2026) -> dict:
    """
    Generate one "most likely" bracket by sampling game winners probabilistically.

    This is different from the Monte Carlo simulation:
      - Monte Carlo runs 20,000 brackets and COUNTS outcomes to get probabilities
      - This function runs ONCE to produce a specific predicted bracket for display

    We use a fixed random seed (2026) so the predicted bracket is deterministic
    — it will be the same every time you build. Change the seed to get a different
    "equally valid" predicted bracket.

    The output is used to render the bracket visualization on the website,
    showing one plausible path to the championship.

    Why sample probabilistically instead of always picking the favorite?
    If we always picked the higher seed, we'd never show any upsets, which
    would be unrealistic. By sampling from the probability distribution, we
    occasionally let underdogs win (at the statistically appropriate rate).
    """
    rng = random.Random(seed)    # seeded RNG for reproducibility
    all_matchups = predictions.get("all_matchups", {})
    r64_probs    = predictions.get("r64_matchups", {})
    features_used = predictions.get("features_used", [])
    round_scoped_matchups = bool(all_matchups and isinstance(next(iter(all_matchups.values())), dict) and
                                 next(iter(all_matchups.values())) and
                                 isinstance(next(iter(next(iter(all_matchups.values())).values())), dict))

    def get_prob(t1: str, t2: str, rnd: str) -> float:
        """Look up win probability from predictions. Fall back to 50/50 if not found."""
        if round_scoped_matchups:
            p = all_matchups.get(t1, {}).get(rnd, {}).get(t2)
            if p is not None:
                return p
        else:
            p = all_matchups.get(t1, {}).get(t2)
            if p is not None:
                return p
        p = r64_probs.get(t1, {}).get(t2)
        return p if p is not None else 0.5

    def sim_game(t1: str, s1: int, t2: str, s2: int, rnd: str) -> dict:
        """
        Simulate one game. Returns game result dict including the winner.

        Uses the seeded RNG so results are reproducible.
        """
        p = get_prob(t1, t2, rnd)
        winner, w_seed, win_p = (t1, s1, p) if rng.random() < p else (t2, s2, 1 - p)
        return {
            "t1": t1, "s1": s1,         # team 1 name and seed
            "t2": t2, "s2": s2,         # team 2 name and seed
            "winner": winner,            # who won this game
            "w_seed": w_seed,            # winner's seed
            "prob": round(win_p, 3),     # the winner's actual win probability
        }

    region_data: dict = {}
    f4_teams: dict = {}

    # ── SIMULATE REGIONAL ROUNDS ──────────────────────────────────────────────
    for region, teams_list in bracket.get("regions", {}).items():
        by_seed = {t["seed"]: t["team"] for t in teams_list}
        rounds: dict[str, list] = {}

        # Round of 64 — play all 8 first-round games in this region
        r64_games, winners = [], []
        for s1, s2 in SEED_PAIRS_R64:
            t1, t2 = by_seed.get(s1, "TBD"), by_seed.get(s2, "TBD")
            g = sim_game(t1, s1, t2, s2, "R64")
            r64_games.append(g)
            winners.append((g["winner"], g["w_seed"]))
        rounds["R64"] = r64_games

        # Play Round of 32, Sweet 16, and Elite Eight
        # Each round pairs adjacent winners from the previous round
        for rnd in ["R32", "S16", "E8"]:
            games, next_winners = [], []
            for i in range(0, len(winners), 2):
                t1, s1 = winners[i]
                t2, s2 = winners[i + 1]
                g = sim_game(t1, s1, t2, s2, rnd)
                games.append(g)
                next_winners.append((g["winner"], g["w_seed"]))
            rounds[rnd] = games
            winners = next_winners   # advancing teams go to the next round

        # The last winner standing in each region goes to the Final Four
        region_data[region] = {
            "rounds":  rounds,
            "winner":  winners[0][0],    # regional champion name
            "w_seed":  winners[0][1],    # regional champion seed
        }
        f4_teams[region] = winners[0]

    # ── FINAL FOUR AND CHAMPIONSHIP ───────────────────────────────────────────
    # Standard bracket pairings: East vs South (left side), West vs Midwest (right side)
    east_w,    east_s    = f4_teams.get("East",    ("TBD", 0))
    south_w,   south_s   = f4_teams.get("South",   ("TBD", 0))
    west_w,    west_s    = f4_teams.get("West",    ("TBD", 0))
    midwest_w, midwest_s = f4_teams.get("Midwest", ("TBD", 0))

    # Two semifinal games
    f4_left  = sim_game(east_w,  east_s,    south_w,  south_s,   "F4")
    f4_right = sim_game(west_w,  west_s,    midwest_w, midwest_s, "F4")

    # National Championship Game
    ncg = sim_game(
        f4_left["winner"],  f4_left["w_seed"],
        f4_right["winner"], f4_right["w_seed"],
        "NCG"
    )

    return {
        "regions":  region_data,   # all regional results
        "f4_left":  f4_left,       # East vs South semifinal
        "f4_right": f4_right,      # West vs Midwest semifinal
        "ncg":      ncg,           # National Championship Game
    }


def assemble_bracket_data() -> dict:
    """
    Merge all processed data into the final bracket_data.json for the website.

    This function combines:
      - bracket.json: the tournament structure (teams, seeds, regions)
      - odds.json: market championship probabilities
      - current_teams.json: team stats for all 64 teams
      - monte_carlo_results.json: simulation-derived championship probabilities
      - model_metrics.json: training accuracy and feature importances
      - predictions.json: per-matchup win probabilities

    The output contains everything the website needs to render the dashboard —
    no further processing needed by the frontend.
    """
    print("\nAssembling bracket_data.json...")

    bracket      = json.loads((RAW_DIR / "bracket.json").read_text())
    odds_raw     = json.loads((RAW_DIR / "odds.json").read_text())
    current_teams= json.loads((PROCESSED_DIR / "current_teams.json").read_text())
    mc           = json.loads((PROCESSED_DIR / "monte_carlo_results.json").read_text())

    # These files may not exist if partial builds were run — use empty defaults
    metrics     = json.loads((MODELS_DIR / "model_metrics.json").read_text()) if (MODELS_DIR / "model_metrics.json").exists() else {}
    predictions = json.loads((PROCESSED_DIR / "predictions.json").read_text()) if (PROCESSED_DIR / "predictions.json").exists() else {}
    compare_predictions = json.loads((COMPARE_OUTPUT_DIR / "predictions_2026.json").read_text()) if (COMPARE_OUTPUT_DIR / "predictions_2026.json").exists() else {}

    odds_teams = odds_raw.get("teams", {})
    mc_factors = mc.get("r64_blended_factors", {})

    def get_odds_prob(team_name: str) -> float | None:
        """
        Find a team's market championship probability from the odds data.
        Tries exact match first, then fuzzy match for name mismatches.
        """
        if team_name in odds_teams:
            return odds_teams[team_name]["no_vig_prob"]
        import difflib
        matches = difflib.get_close_matches(team_name, list(odds_teams.keys()), n=1, cutoff=0.6)
        if matches:
            return odds_teams[matches[0]]["no_vig_prob"]
        return None   # team not found in odds data

    # ── BUILD PER-TEAM DATA ───────────────────────────────────────────────────
    # For each team, create a comprehensive dict that the website can display:
    # stats, Monte Carlo results, market odds, and the "model edge" comparison.
    teams_out: dict[str, dict] = {}
    for team_name, team_info in current_teams.items():
        mc_results  = mc["results"].get(team_name, {})
        model_champ = mc_results.get("Champion", 0.0)    # model's championship probability
        odds_champ  = get_odds_prob(team_name)            # market's championship probability

        # Model Edge: how much does our model DIFFER from the market?
        # Positive = model thinks this team is MORE likely to win than the market
        # Negative = model is more pessimistic than the market
        model_edge = round(model_champ - odds_champ, 4) if odds_champ is not None else None

        teams_out[team_name] = {
            "seed":   team_info.get("seed",   0),
            "region": team_info.get("region", ""),
            # All season stats for display in team detail panels
            "stats": {
                "wins":     team_info.get("wins",     0),
                "losses":   team_info.get("losses",   0),
                "win_pct":  team_info.get("win_pct",  0.0),
                "ppg":      team_info.get("ppg",      0.0),   # points per game
                "opp_ppg":  team_info.get("opp_ppg",  0.0),   # opponent PPG (defense metric)
                "fg_pct":   team_info.get("fg_pct",   0.0),   # field goal percentage
                "fg3_pct":  team_info.get("fg3_pct",  0.0),   # 3-point percentage
                "ft_pct":   team_info.get("ft_pct",   0.0),   # free throw percentage
                "trb":      team_info.get("trb",      0.0),   # total rebounds per game
                "ast":      team_info.get("ast",      0.0),   # assists per game
                "tov":      team_info.get("tov",      0.0),   # turnovers per game
                "adj_off":  team_info.get("adj_off",  0.0),   # adjusted offensive efficiency
                "adj_def":  team_info.get("adj_def",  0.0),   # adjusted defensive efficiency
                "net_rank": team_info.get("net_rank", 0),     # NCAA NET ranking
                "sos_rank": team_info.get("sos_rank", 0),     # strength of schedule rank
            },
            # Monte Carlo advancement probabilities by round (from 20,000 simulations)
            "monte_carlo": mc_results,
            # Championship probability comparison
            "model_champion_prob": round(model_champ, 4),
            "odds_champion_prob":  round(odds_champ, 4) if odds_champ is not None else None,
            "model_edge":          model_edge,
            # First-round factor breakdown (model vs historical vs H2H)
            "r64_factors": mc_factors.get(team_name),
        }

    # Sort teams so the website can display them ranked by championship probability
    teams_out = dict(sorted(
        teams_out.items(),
        key=lambda x: x[1]["model_champion_prob"],
        reverse=True   # highest probability first
    ))

    # Assemble the complete output structure
    return {
        "year":    bracket.get("year", 2026),
        "updated": datetime.now(timezone.utc).isoformat(),   # ISO timestamp for cache invalidation
        # Model metadata (for the "How It Works" educational section on the website)
        "model_info": {
            "accuracy":          metrics.get("accuracy", 0.0),
            "log_loss":          metrics.get("log_loss", 0.0),
            "training_samples":  metrics.get("training_samples", 0),
            "features":          metrics.get("features", []),
            "feature_importances": metrics.get("feature_importances", {}),
        },
        # Tournament structure
        "regions":     bracket.get("regions", {}),       # 64 teams organized by region
        "first_round": bracket.get("first_round", {}),   # 32 scheduled first-round games
        # Per-team data (stats, probabilities, odds comparison)
        "teams": teams_out,
        # Monte Carlo summary
        "monte_carlo": {
            "runs":          mc.get("runs", 20000),
            "top_champions": mc.get("top_champions", []),   # top 10 teams by championship prob
            "upset_alerts":  mc.get("upset_alerts", []),    # likely first-round upsets
        },
        # Model-specific outputs for the bracket comparison UI
        "models": {
            "claude": {
                "label": "Claude",
                "description": "Built using Claude Code with the original XGBoost, seed-history, and head-to-head blend.",
                "metrics": {
                    "accuracy": metrics.get("accuracy", 0.0),
                    "log_loss": metrics.get("log_loss", 0.0),
                    "training_samples": metrics.get("training_samples", 0),
                },
                "predicted_bracket": compute_predicted_bracket(bracket, predictions),
            },
            "chat_gpt": {
                "label": "ChatGPT",
                "description": "Built using Codex with a richer feature set from detailed box scores and rating signals.",
                "name": compare_predictions.get("model_name", "rf_rich"),
                "backtest_summary": compare_predictions.get("backtest_summary", []),
                "top_features": compare_predictions.get("top_features", []),
                "predicted_bracket": compute_predicted_bracket(bracket, compare_predictions, seed=2027) if compare_predictions else None,
            },
        },
    }


def main() -> None:
    full = "--full" in sys.argv   # True if user passed --full flag
    t0   = time.time()

    SITE_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  MARCH MADNESS 2026 — BUILD")
    print("=" * 60)

    prereqs = check_prerequisites()

    # ── RUN PIPELINE STEPS (only if needed or --full) ─────────────────────────
    # Each step is skipped if its output file already exists (unless --full).
    # This makes incremental rebuilds fast — only re-run what's changed.

    if full or not prereqs["bracket"]:
        if not run("scrape_bracket.py", "Scrape bracket"):
            return

    if full or not prereqs["stats"]:
        if not run("scrape_stats.py", "Scrape team stats"):
            return

    if full or not prereqs["odds"]:
        if not run("scrape_odds.py", "Scrape odds"):
            return

    if full or not prereqs["training_set"] or not prereqs["current_teams"]:
        if not run("feature_engineering.py", "Feature engineering"):
            return

    if full or not prereqs["model"]:
        if not run("train_model.py", "Train model"):
            return

    # Always re-run predict + Monte Carlo when building (they're fast and use fresh data)
    if not run("predict.py", "Generate predictions"):
        return
    if not run("monte_carlo.py", "Monte Carlo simulation"):
        return
    if full or not prereqs["compare_predictions"]:
        if not run_project_script(ROOT / "experiments" / "model_compare" / "predict_2026.py",
                                  "Generate comparison-model predictions"):
            return

    # ── ASSEMBLE FINAL OUTPUT ─────────────────────────────────────────────────
    data = assemble_bracket_data()
    out_path = SITE_DIR / "bracket_data.json"
    out_path.write_text(json.dumps(data, indent=2))

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"  ✓ BUILD COMPLETE in {elapsed:.1f}s")
    print(f"  Output: {out_path}")
    print(f"  Teams: {len(data['teams'])}")
    print(f"  Monte Carlo runs: {data['monte_carlo']['runs']:,}")
    print(f"  Model accuracy: {data['model_info']['accuracy']:.1%}")

    top3 = data["monte_carlo"]["top_champions"][:3]
    if top3:
        print(f"\n  Top 3 championship favorites:")
        for t in top3:
            pct = data["teams"].get(t, {}).get("model_champion_prob", 0)
            print(f"    {t}: {pct:.1%}")

    print(f"\n  Open: open ../dead-reckoning-site/march-madness/index.html")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
