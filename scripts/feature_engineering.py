"""
Build ML training dataset by merging:
  - Kaggle historical NCAA tournament game results (2000-2025)
  - Current season (2025-26) team stats
Writes: data/processed/training_set.csv
        data/processed/current_teams.json

HOW THIS FILE FITS IN THE PIPELINE:
  [Kaggle CSVs] + [team_stats.json] + [bracket.json]
      → feature_engineering.py
          → training_set.csv   (used by train_model.py)
          → current_teams.json (used by predict.py and monte_carlo.py)

WHAT IS "FEATURE ENGINEERING"?
  Raw data (game scores, team names, seeds) can't be fed directly into a
  machine learning model. We need to transform it into a structured table
  where each row is one game and each column is a meaningful number.
  That transformation process is called feature engineering.

  For example: "Duke beat Kansas, 78-65" isn't directly useful.
  But: seed_diff=-3, win_pct_diff=0.12, ppg_diff=8.2 ... IS useful.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
KAGGLE_DIR = ROOT / "data" / "kaggle"      # historical tournament data from Kaggle
PROCESSED_DIR = ROOT / "data" / "processed"
STATS_FILE = ROOT / "data" / "raw" / "team_stats.json"    # current season stats (from scrape_stats.py)
BRACKET_FILE = ROOT / "data" / "raw" / "bracket.json"     # 2026 bracket (from scrape_bracket.py)

# The four CSV files we need from Kaggle's "March Machine Learning Mania" dataset.
# Each year Kaggle hosts a competition to predict the tournament — they provide
# 25+ years of historical game data for free.
KAGGLE_FILES = {
    "teams":    "MTeams.csv",                       # team ID → team name mapping
    "results":  "MNCAATourneyResults.csv",           # every tournament game result
    "seeds":    "MNCAATourneySeeds.csv",             # every team's seed each year
    "regular":  "MRegularSeasonCompactResults.csv",  # every regular season game result
}

# Kaggle sometimes changes filenames between competition years.
# We try several variants so the code works regardless of which year's dataset is used.
KAGGLE_ALTERNATIVES = {
    "teams":    ["MTeams.csv", "Teams.csv"],
    "results":  ["MNCAATourneyResults.csv", "NCAATourneyResults.csv", "MNCAATourneyCompactResults.csv"],
    "seeds":    ["MNCAATourneySeeds.csv", "NCAATourneySeeds.csv"],
    "regular":  ["MRegularSeasonCompactResults.csv", "RegularSeasonCompactResults.csv"],
}

# Fallback seed win rates used when Kaggle data isn't available.
# These represent the historical probability that the lower-numbered (better) seed wins.
# For example: a #1 seed beats a #16 seed 99.4% of the time historically.
# Source: 25 years of tournament results.
SEED_BONUS = {
    (1, 16): 0.994, (2, 15): 0.940, (3, 14): 0.850, (4, 13): 0.790,
    (5, 12): 0.647, (6, 11): 0.630, (7, 10): 0.601, (8,  9): 0.510,
}


def find_kaggle_file(key: str) -> Path | None:
    """Search for a Kaggle CSV by trying all known filename variants."""
    for fname in KAGGLE_ALTERNATIVES.get(key, [KAGGLE_FILES[key]]):
        p = KAGGLE_DIR / fname
        if p.exists():
            return p
    return None


def load_kaggle_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame] | None:
    """Load all required Kaggle CSVs. Returns None if any are missing."""
    frames = {}
    for key in ["teams", "results", "seeds", "regular"]:
        p = find_kaggle_file(key)
        if p is None:
            print(f"  Missing Kaggle file: {KAGGLE_FILES[key]} — not found in {KAGGLE_DIR}")
            return None
        frames[key] = pd.read_csv(p)
        print(f"  Loaded {p.name}: {len(frames[key])} rows")
    return frames["teams"], frames["results"], frames["seeds"], frames["regular"]


def compute_season_stats(regular: pd.DataFrame, season: int) -> pd.DataFrame:
    """
    Compute per-team statistics from regular season game results for a given year.

    Takes raw game-by-game results (who won, final scores) and aggregates them
    into team-level stats: wins, losses, points per game, etc.

    This gives us the team's "resume" heading into the tournament.
    """
    df = regular[regular["Season"] == season].copy()
    if df.empty:
        return pd.DataFrame()

    # The Kaggle data stores games from the winner's perspective and the loser's perspective
    # separately. We aggregate each side and then combine them.

    # --- Count wins and points scored/allowed from the winner's side ---
    wins = df.groupby("WTeamID").agg(
        wins=("WTeamID", "count"),          # number of games won
        pts_for_w=("WScore", "sum"),        # total points scored in wins
        pts_against_w=("LScore", "sum"),    # total points allowed in wins
    ).reset_index().rename(columns={"WTeamID": "TeamID"})

    # --- Count losses and points from the loser's side ---
    losses = df.groupby("LTeamID").agg(
        losses=("LTeamID", "count"),
        pts_for_l=("LScore", "sum"),        # total points scored in losses
        pts_against_l=("WScore", "sum"),    # total points allowed in losses
    ).reset_index().rename(columns={"LTeamID": "TeamID"})

    # Merge wins and losses side by side. outer join = keep teams with only wins or only losses.
    stats = pd.merge(wins, losses, on="TeamID", how="outer").fillna(0)
    stats["wins"] = stats["wins"].astype(int)
    stats["losses"] = stats["losses"].astype(int)
    stats["games"] = stats["wins"] + stats["losses"]

    # Win percentage: wins / total games
    stats["win_pct"] = stats["wins"] / stats["games"].clip(lower=1)  # clip(lower=1) avoids divide-by-zero

    # Points per game: add up points from both wins and losses, divide by games played
    stats["ppg"]     = (stats["pts_for_w"]     + stats["pts_for_l"])     / stats["games"].clip(lower=1)
    stats["opp_ppg"] = (stats["pts_against_w"] + stats["pts_against_l"]) / stats["games"].clip(lower=1)

    # Average margin of victory: positive = you win by more than you lose by
    stats["point_diff"] = stats["ppg"] - stats["opp_ppg"]
    stats["Season"] = season

    return stats[["TeamID", "Season", "wins", "losses", "games", "win_pct", "ppg", "opp_ppg", "point_diff"]]


def parse_seed(seed_str: str) -> int:
    """
    Convert Kaggle's seed string to a plain integer.

    Kaggle seeds look like 'W01', 'E16a', 'Z11b' — region letter + seed number.
    We only care about the number (the team's ranking within their region).

    Examples: 'W01' → 1,  'E16a' → 16,  'Z11b' → 11
    """
    m = __import__("re").search(r"\d+", str(seed_str))
    return int(m.group()) if m else 16  # default to 16 if we can't parse


def build_training_set(
    teams: pd.DataFrame,
    results: pd.DataFrame,
    seeds: pd.DataFrame,
    regular: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build a game-level feature matrix from historical tournament data.

    This is the core function. It looks at every tournament game from 2000-2025
    and builds two training rows per game:
      Row 1: Team A = winner, Team B = loser → label = 1 (Team A wins)
      Row 2: Team A = loser,  Team B = winner → label = 0 (Team A loses)

    WHY TWO ROWS PER GAME?
    The model needs to see games from BOTH perspectives, otherwise it would
    learn that "Team A" always wins (just because winners are always listed first
    in the data). By adding the flipped version, we ensure the model learns
    *what makes a team win*, not *which column they're in*.

    The label column (1 or 0) is what the model is trying to predict.
    """

    # ── NORMALIZE COLUMN NAMES ───────────────────────────────────────────────
    # Kaggle changes column names between competition years. We normalize them
    # so the rest of the code works regardless of which year's data is loaded.
    col_map = {}
    for col in results.columns:
        lc = col.lower()
        if "season" in lc: col_map[col] = "Season"
        elif "wteam" in lc and "id" in lc: col_map[col] = "WTeamID"   # winner's team ID
        elif "lteam" in lc and "id" in lc: col_map[col] = "LTeamID"   # loser's team ID
        elif "wscore" in lc or "wpt" in lc: col_map[col] = "WScore"   # winner's final score
        elif "lscore" in lc or "lpt" in lc: col_map[col] = "LScore"   # loser's final score
    results = results.rename(columns=col_map)

    for col in seeds.columns:
        lc = col.lower()
        if "season" in lc: col_map[col] = "Season"
        elif "team" in lc and "id" in lc: col_map[col] = "TeamID"
        elif "seed" in lc: col_map[col] = "Seed"
    seeds = seeds.rename(columns=col_map)

    for col in regular.columns:
        lc = col.lower()
        if "season" in lc: col_map[col] = "Season"
        elif "wteam" in lc and "id" in lc: col_map[col] = "WTeamID"
        elif "lteam" in lc and "id" in lc: col_map[col] = "LTeamID"
        elif "wscore" in lc or "wpt" in lc: col_map[col] = "WScore"
        elif "lscore" in lc or "lpt" in lc: col_map[col] = "LScore"
    regular = regular.rename(columns=col_map)

    # Sanity check: ensure required columns exist after normalization
    for df_name, df, required in [
        ("results", results, ["Season", "WTeamID", "LTeamID"]),
        ("seeds", seeds, ["Season", "TeamID", "Seed"]),
    ]:
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Kaggle {df_name} missing columns: {missing}. Got: {list(df.columns)}")

    seasons = sorted(results["Season"].unique())
    print(f"  Seasons: {seasons[0]}–{seasons[-1]}, games: {len(results)}")

    # ── COMPUTE SEASON STATS FOR ALL YEARS ───────────────────────────────────
    # For each season, compute each team's regular season stats.
    # These become the features for the tournament prediction.
    all_stats = []
    for season in seasons:
        s = compute_season_stats(regular, season)
        if not s.empty:
            all_stats.append(s)
    season_stats = pd.concat(all_stats, ignore_index=True) if all_stats else pd.DataFrame()

    # Build a fast lookup: (season, team_id) → seed number
    seeds["seed_num"] = seeds["Seed"].apply(parse_seed)
    seed_lookup = seeds.set_index(["Season", "TeamID"])["seed_num"].to_dict()

    # ── BUILD ONE TRAINING ROW PER GAME (× 2 for symmetry) ───────────────────
    rows = []
    for _, game in results.iterrows():
        season = int(game["Season"])
        w_id = int(game["WTeamID"])   # winner's numeric team ID
        l_id = int(game["LTeamID"])   # loser's numeric team ID

        # Look up seeds. Default to 8 if not found (middle seed).
        w_seed = seed_lookup.get((season, w_id), 8)
        l_seed = seed_lookup.get((season, l_id), 8)

        # Helper to retrieve pre-computed regular season stats for a team.
        # Falls back to neutral defaults if a team's stats aren't available.
        def get_stats(team_id: int) -> dict:
            if not season_stats.empty:
                row = season_stats[(season_stats["Season"] == season) &
                                   (season_stats["TeamID"] == team_id)]
                if len(row) > 0:
                    r = row.iloc[0]
                    return {
                        "win_pct":    r["win_pct"],
                        "ppg":        r["ppg"],
                        "opp_ppg":    r["opp_ppg"],
                        "point_diff": r["point_diff"],
                    }
            # Neutral defaults if stats are missing (shouldn't happen often)
            return {"win_pct": 0.5, "ppg": 70.0, "opp_ppg": 70.0, "point_diff": 0.0}

        ws = get_stats(w_id)   # winner's regular season stats
        ls = get_stats(l_id)   # loser's regular season stats

        # ── ROW 1: Winner is team_a (label=1 means "team_a won") ─────────────
        row_a = {
            "season":         season,
            "team_a_id":      w_id,
            "team_b_id":      l_id,
            # Seed: lower number = better team (1=best, 16=worst)
            "seed_a":         w_seed,
            "seed_b":         l_seed,
            "seed_diff":      w_seed - l_seed,         # negative = team_a has better seed
            # Win percentage from regular season
            "win_pct_a":      ws["win_pct"],
            "win_pct_b":      ls["win_pct"],
            "win_pct_diff":   ws["win_pct"] - ls["win_pct"],
            # Offensive strength: points per game
            "ppg_a":          ws["ppg"],
            "ppg_b":          ls["ppg"],
            "ppg_diff":       ws["ppg"] - ls["ppg"],
            # Defensive strength: opponent points allowed per game (lower = better defense)
            "opp_ppg_a":      ws["opp_ppg"],
            "opp_ppg_b":      ls["opp_ppg"],
            "opp_ppg_diff":   ws["opp_ppg"] - ls["opp_ppg"],
            # Overall dominance: how much a team wins by on average
            "point_diff_a":   ws["point_diff"],
            "point_diff_b":   ls["point_diff"],
            "point_diff_diff":ws["point_diff"] - ls["point_diff"],
            "label":          1,  # team_a (the winner) won → target = 1
        }
        rows.append(row_a)

        # ── ROW 2: Loser becomes team_a (label=0 means "team_a lost") ────────
        # We create a mirrored version of the same game but swap team_a and team_b.
        # This teaches the model that the relationship is symmetric —
        # if Duke beating Kansas is a "1", then Kansas "losing to Duke" is a "0".
        row_b = row_a.copy()
        row_b.update({
            "team_a_id":      l_id,
            "team_b_id":      w_id,
            "seed_a":         l_seed,
            "seed_b":         w_seed,
            "seed_diff":      l_seed - w_seed,
            "win_pct_a":      ls["win_pct"],
            "win_pct_b":      ws["win_pct"],
            "win_pct_diff":   ls["win_pct"] - ws["win_pct"],
            "ppg_a":          ls["ppg"],
            "ppg_b":          ws["ppg"],
            "ppg_diff":       ls["ppg"] - ws["ppg"],
            "opp_ppg_a":      ls["opp_ppg"],
            "opp_ppg_b":      ws["opp_ppg"],
            "opp_ppg_diff":   ls["opp_ppg"] - ws["opp_ppg"],
            "point_diff_a":   ls["point_diff"],
            "point_diff_b":   ws["point_diff"],
            "point_diff_diff":ls["point_diff"] - ws["point_diff"],
            "label":          0,  # team_a (the loser) lost → target = 0
        })
        rows.append(row_b)

    df = pd.DataFrame(rows)
    print(f"  Training samples: {len(df)} ({len(df)//2} games × 2)")
    return df


def build_current_teams(bracket: dict, stats: dict[str, dict]) -> dict[str, dict]:
    """
    Build the per-team feature dictionary for the 2026 tournament teams.

    We have two data sources that need to be combined:
      - bracket.json: the list of 64 teams with their seeds and regions
      - team_stats.json: this season's performance stats for hundreds of teams

    The challenge: team names don't always match exactly between sources.
    "Saint Mary's College" in the stats file might be "Saint Mary's" in the bracket.
    We use FUZZY MATCHING to handle these mismatches.

    Fuzzy matching: instead of requiring exact text equality, we find the
    closest match based on string similarity. Think of it like autocorrect.
    """
    import difflib  # Python's built-in string similarity library

    stat_names = list(stats.keys())
    result = {}

    for region, teams in bracket.get("regions", {}).items():
        for team_info in teams:
            name = team_info["team"]
            seed = team_info["seed"]

            # Step 1: Try exact name match
            if name in stats:
                team_stats = stats[name].copy()

            else:
                # Step 2: Try fuzzy match (finds names that are "close enough")
                # cutoff=0.6 means we require at least 60% similarity
                matches = difflib.get_close_matches(name, stat_names, n=1, cutoff=0.6)
                if matches:
                    team_stats = stats[matches[0]].copy()
                    team_stats["_matched_from"] = matches[0]  # flag for debugging

                else:
                    # Step 3: Fall back to seed-based statistical estimates.
                    # If we can't find the team's real stats, we estimate what a
                    # typical team with that seed number looks like historically.
                    # Higher seeds (lower numbers) get better estimated stats.
                    win_pct = max(0.85 - (seed - 1) * 0.03, 0.45)
                    team_stats = {
                        "wins":     0,
                        "losses":   0,
                        "win_pct":  round(win_pct, 3),
                        "ppg":      78.0 - seed * 0.8,       # seed 1 ≈ 77.2 PPG, seed 16 ≈ 65.2 PPG
                        "opp_ppg":  65.0 + seed * 0.6,       # seed 1 ≈ 65.6 allowed, seed 16 ≈ 74.6
                        "fg_pct":   0.475 - seed * 0.002,
                        "fg3_pct":  0.355,
                        "ft_pct":   0.720,
                        "trb":      36.0,
                        "ast":      14.5,
                        "tov":      12.5,
                        "adj_off":  110.0 - seed * 1.5,      # adjusted offensive efficiency
                        "adj_def":  95.0 + seed * 1.0,       # adjusted defensive efficiency
                        "sos":      0.0,
                        "sos_rank": seed * 20,               # strength of schedule rank
                        "net_rank": seed * 4,                # NET ranking (NCAA's official metric)
                        "_estimated": True,                  # flag: these are estimates, not real stats
                    }

            result[name] = {
                "seed":   seed,
                "region": region,
                **team_stats,   # unpack all the stats into the dict
            }

    return result


def compute_h2h_records(teams_df: pd.DataFrame, regular_df: pd.DataFrame) -> dict[tuple, float]:
    """
    Compute head-to-head (H2H) adjustment factors from regular season history.

    If Team A and Team B have played each other in the regular season, that
    history tells us something extra beyond just their aggregate stats.
    For example, if Kansas beat Duke twice this year, that's a meaningful signal.

    Returns a dict mapping (team_a_name, team_b_name) to an adjustment value.
    The adjustment is small (at most ±5%) so it doesn't override the main model —
    it's just a small nudge when we have direct head-to-head evidence.

    We only include pairs with ≥ 2 games to filter out noise from single matchups.
    (One game could be an anomaly; two+ games are a pattern.)
    """
    # Build a lookup from team numeric ID to team name
    name_col = next((c for c in teams_df.columns if "name" in c.lower()), teams_df.columns[-1])
    id_col   = next((c for c in teams_df.columns if "id"   in c.lower()), teams_df.columns[0])
    id_to_name: dict[int, str] = {int(row[id_col]): str(row[name_col]) for _, row in teams_df.iterrows()}

    # Normalize column names
    col_map = {}
    for col in regular_df.columns:
        lc = col.lower()
        if "wteam" in lc and "id" in lc: col_map[col] = "WTeamID"
        elif "lteam" in lc and "id" in lc: col_map[col] = "LTeamID"
    df = regular_df.rename(columns=col_map)

    # Count wins/total for every ordered team pair (A vs B is separate from B vs A)
    records: dict[tuple, dict] = {}
    for _, game in df.iterrows():
        w = id_to_name.get(int(game.get("WTeamID", 0)), "")
        l = id_to_name.get(int(game.get("LTeamID", 0)), "")
        if not w or not l:
            continue
        # Record the result from both perspectives simultaneously
        for a, b, won in [(w, l, True), (l, w, False)]:
            key = (a, b)
            if key not in records:
                records[key] = {"wins": 0, "total": 0}
            records[key]["total"] += 1
            if won:
                records[key]["wins"] += 1

    # Convert win rates to small adjustment values.
    # Formula: (win_rate - 0.5) × 0.10
    #   → if a team wins 70% of H2H games: (0.70 - 0.5) × 0.10 = +0.02 (a 2% boost)
    #   → if a team wins 30% of H2H games: (0.30 - 0.5) × 0.10 = -0.02 (a 2% penalty)
    #   → capped at ±5% so this never overrides the main model signal
    result: dict[tuple, float] = {}
    for (a, b), rec in records.items():
        if rec["total"] >= 2:  # require at least 2 games for a reliable signal
            win_rate = rec["wins"] / rec["total"]
            adj = (win_rate - 0.5) * 0.10   # scale to keep it small (max ±5%)
            result[(a, b)] = round(adj, 4)

    return result


def compute_historical_seed_rates(seeds_df: pd.DataFrame, results_df: pd.DataFrame) -> dict[tuple, float]:
    """
    Compute historical win rates for every seed pairing from 25 years of tournament data.

    Returns a dict mapping (seed_a, seed_b) → P(seed_a beats seed_b).

    This is more granular than just using a single seed win-rate table —
    we compute the actual empirical rate from all observed matchups.

    Example: (5, 12) → 0.647 means a #5 seed beats a #12 seed 64.7% of the time.
    This is the famous "5-12 upset" stat: 12-seeds win about 35% of the time!

    We require at least 3 observed games per seed pair to filter out flukes.
    """
    # Normalize column names for seeds and results dataframes
    seed_col_map = {}
    for col in seeds_df.columns:
        lc = col.lower()
        if "season" in lc: seed_col_map[col] = "Season"
        elif "team" in lc and "id" in lc: seed_col_map[col] = "TeamID"
        elif "seed" in lc: seed_col_map[col] = "Seed"
    seeds = seeds_df.rename(columns=seed_col_map)

    res_col_map = {}
    for col in results_df.columns:
        lc = col.lower()
        if "season" in lc: res_col_map[col] = "Season"
        elif "wteam" in lc and "id" in lc: res_col_map[col] = "WTeamID"
        elif "lteam" in lc and "id" in lc: res_col_map[col] = "LTeamID"
    results = results_df.rename(columns=res_col_map)

    seeds["seed_num"] = seeds["Seed"].apply(parse_seed)
    # Fast lookup: (season, team_id) → seed number
    seed_lookup = seeds.set_index(["Season", "TeamID"])["seed_num"].to_dict()

    # Accumulate wins and total games per ordered seed pair
    records: dict[tuple, dict] = {}
    for _, game in results.iterrows():
        season = int(game.get("Season", 0))
        w_id   = int(game.get("WTeamID", 0))
        l_id   = int(game.get("LTeamID", 0))
        w_seed = seed_lookup.get((season, w_id), 0)
        l_seed = seed_lookup.get((season, l_id), 0)
        if w_seed == 0 or l_seed == 0:
            continue  # skip if we can't look up the seed
        # Record from both perspectives (winner-seed vs loser-seed, and vice versa)
        for s_a, s_b, won in [(w_seed, l_seed, True), (l_seed, w_seed, False)]:
            key = (s_a, s_b)
            if key not in records:
                records[key] = {"wins": 0, "total": 0}
            records[key]["total"] += 1
            if won:
                records[key]["wins"] += 1

    # Only return seed pairs with at least 3 observed games (enough for a meaningful rate)
    return {
        (s_a, s_b): round(rec["wins"] / rec["total"], 4)
        for (s_a, s_b), rec in records.items()
        if rec["total"] >= 3
    }


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # ── STEP 1: Build historical training set ────────────────────────────────
    print("Loading Kaggle historical data...")
    kaggle = load_kaggle_data()

    if kaggle is None:
        # Kaggle data not downloaded — fall back to a minimal seed-only training set.
        # This synthetic dataset only encodes seed-matchup patterns, so model accuracy
        # will be lower (no team-level performance features).
        print("\n  ⚠ Kaggle data not found. Model will use seed-only features.")
        print(f"  Download from: https://www.kaggle.com/competitions/march-machine-learning-mania-2025")
        print(f"  Extract CSVs to: {KAGGLE_DIR}/")
        rows = []
        for (s1, s2), wr in SEED_BONUS.items():
            # Generate 50 synthetic samples per seed matchup to give the model
            # a rough training signal even without real game data.
            for _ in range(50):
                rows.append({"seed_a": s1, "seed_b": s2, "seed_diff": s1 - s2,
                              "win_pct_a": 0.5, "win_pct_b": 0.5,
                              "win_pct_diff": 0.0, "ppg_a": 70.0, "ppg_b": 70.0,
                              "ppg_diff": 0.0, "opp_ppg_a": 70.0, "opp_ppg_b": 70.0,
                              "opp_ppg_diff": 0.0, "point_diff_a": 0.0, "point_diff_b": 0.0,
                              "point_diff_diff": 0.0, "label": 1})
                rows.append({"seed_a": s2, "seed_b": s1, "seed_diff": s2 - s1,
                              "win_pct_a": 0.5, "win_pct_b": 0.5,
                              "win_pct_diff": 0.0, "ppg_a": 70.0, "ppg_b": 70.0,
                              "ppg_diff": 0.0, "opp_ppg_a": 70.0, "opp_ppg_b": 70.0,
                              "opp_ppg_diff": 0.0, "point_diff_a": 0.0, "point_diff_b": 0.0,
                              "point_diff_diff": 0.0, "label": 0})
        training = pd.DataFrame(rows)
    else:
        teams_df, results_df, seeds_df, regular_df = kaggle
        print("\nBuilding training feature matrix...")
        training = build_training_set(teams_df, results_df, seeds_df, regular_df)

    training_path = PROCESSED_DIR / "training_set.csv"
    training.to_csv(training_path, index=False)
    print(f"\n✓ Training set saved → {training_path} ({len(training)} rows)")

    # ── STEP 2: Build current season team features ────────────────────────────
    # Match 2026 tournament teams to their scraped season stats.
    print("\nBuilding current team features...")
    if not STATS_FILE.exists():
        print(f"  ⚠ Stats file not found: {STATS_FILE}")
        print("  Run: python scripts/scrape_stats.py first")
        stats = {}
    else:
        stats = json.loads(STATS_FILE.read_text())

    if not BRACKET_FILE.exists():
        print(f"  ⚠ Bracket file not found: {BRACKET_FILE}")
        print("  Run: python scripts/scrape_bracket.py first")
        return

    bracket = json.loads(BRACKET_FILE.read_text())
    current = build_current_teams(bracket, stats)

    current_path = PROCESSED_DIR / "current_teams.json"
    current_path.write_text(json.dumps(current, indent=2))
    print(f"✓ Current teams saved → {current_path} ({len(current)} teams)")

    # Show how many teams had exact matches, fuzzy matches, or estimated stats
    estimated = sum(1 for t in current.values() if t.get("_estimated"))
    matched   = sum(1 for t in current.values() if t.get("_matched_from"))
    exact     = len(current) - estimated - matched
    print(f"  Exact matches: {exact}, Fuzzy matches: {matched}, Estimated: {estimated}")

    # ── STEP 3: Compute enrichment data (requires Kaggle) ────────────────────
    if kaggle is not None:
        teams_df, results_df, seeds_df, regular_df = kaggle

        # Head-to-head records from regular season (small probability adjustment)
        print("\nComputing head-to-head records from regular season...")
        h2h = compute_h2h_records(teams_df, regular_df)
        h2h_path = PROCESSED_DIR / "h2h_records.json"
        # JSON only supports string keys, so we serialize tuples as "TeamA|||TeamB"
        h2h_path.write_text(json.dumps({f"{a}|||{b}": v for (a, b), v in h2h.items()}, indent=2))
        print(f"✓ H2H records saved → {h2h_path} ({len(h2h)} pairs)")

        # Historical seed matchup rates from 25 years of tournament data
        print("\nComputing historical seed matchup rates from tournament data...")
        seed_rates = compute_historical_seed_rates(seeds_df, results_df)
        sr_path = PROCESSED_DIR / "seed_matchup_rates.json"
        sr_path.write_text(json.dumps({f"{a},{b}": v for (a, b), v in seed_rates.items()}, indent=2))
        print(f"✓ Seed matchup rates saved → {sr_path} ({len(seed_rates)} pairs)")
    else:
        print("\n  ℹ Skipping H2H + seed rate computation (no Kaggle data)")
        print("    Using hardcoded historical seed rates in monte_carlo.py")


if __name__ == "__main__":
    main()
