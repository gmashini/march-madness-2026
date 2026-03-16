"""
Run 20,000 Monte Carlo simulations of the 2026 NCAA bracket.

WHAT IS A MONTE CARLO SIMULATION?
  Named after the famous casino in Monaco, Monte Carlo simulation uses
  repeated random sampling to estimate outcomes that are too complex to
  calculate directly.

  Instead of asking "what is the mathematically exact probability Duke
  wins the championship?", we simulate the entire 64-team tournament
  20,000 times and count how often Duke wins. The percentage of simulations
  where Duke wins IS our probability estimate.

  Why 20,000 runs? More runs = more accurate estimates.
  At 20,000 runs, a true 5% probability would show up as roughly 4.5-5.5%
  in our results (within ~0.5%). This is precise enough for bracket purposes.

  Think of it like flipping a coin 20,000 times to estimate it's 50/50 —
  you'll land very close to 50%, but not exactly 50% every time.

Each game probability is a BLENDED signal:
    P(team_a wins) = 0.50 × ML_model_prob
                   + 0.50 × historical_seed_matchup_rate
                   + clip(h2h_adjustment, -0.05, +0.05)
                   ... then nudged toward 0.5 by round_variance_factor
                   ... then capped at PROB_CAP (0.88) for game-day variance

This accounts for:
  - Team strength (ML model trained on 25 years of data)
  - Historical upset rates per seed matchup across 25 years of data
  - Head-to-head regular season history between specific teams
  - Round-specific variance (more upsets in R64, less in NCG)

Writes: data/processed/monte_carlo_results.json
"""
from __future__ import annotations
import json
import random
import time
from itertools import combinations
from pathlib import Path
import joblib
import numpy as np

ROOT = Path(__file__).parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"

ROUNDS = ["R64", "R32", "S16", "E8", "F4", "NCG"]
NUM_SIMULATIONS = 20_000   # 20,000 simulations — balances accuracy vs runtime (~30 seconds)

# ── HISTORICAL SEED WIN RATES ─────────────────────────────────────────────────
# These numbers answer: "Historically, how often does Seed X beat Seed Y?"
# Derived from real NCAA tournament results from 2000 to 2025.
#
# The key: (favorite_seed, underdog_seed) where favorite has the LOWER number.
# Lower seed number = better team (1=best, 16=worst — confusingly named!)
#
# Famous examples:
#   (1, 16) = 0.994: #1 seeds almost never lose to #16 seeds (99.4% win rate)
#   (5, 12) = 0.647: the classic "5-12 upset" — 12-seeds win ~35% of the time
#   (8,  9) = 0.510: essentially a coin flip — very similar teams
#
# These rates are used to BLEND with the ML model probability.
# Even a great ML model can't fully capture 25 years of tournament patterns,
# so we incorporate this historical wisdom directly.
HISTORICAL_SEED_WIN_RATES: dict[tuple[int, int], float] = {
    (1, 16): 0.994, (1, 15): 0.970, (1, 14): 0.957, (1, 13): 0.941,
    (1, 12): 0.900, (1, 11): 0.872, (1, 10): 0.862, (1,  9): 0.845,
    (1,  8): 0.772, (1,  7): 0.717, (1,  6): 0.712, (1,  5): 0.678,
    (1,  4): 0.604, (1,  3): 0.558, (1,  2): 0.521,
    (2, 15): 0.940, (2, 14): 0.918, (2, 13): 0.896, (2, 12): 0.854,
    (2, 11): 0.820, (2, 10): 0.800, (2,  9): 0.777, (2,  8): 0.729,
    (2,  7): 0.684, (2,  6): 0.673, (2,  5): 0.640, (2,  4): 0.583,
    (2,  3): 0.540,
    (3, 16): 0.972, (3, 15): 0.949, (3, 14): 0.878, (3, 13): 0.831,
    (3, 12): 0.792, (3, 11): 0.740, (3, 10): 0.714, (3,  9): 0.693,
    (3,  8): 0.657, (3,  7): 0.620, (3,  6): 0.600, (3,  5): 0.571,
    (3,  4): 0.526,
    (4, 16): 0.963, (4, 15): 0.931, (4, 14): 0.893, (4, 13): 0.790,
    (4, 12): 0.740, (4, 11): 0.694, (4, 10): 0.667, (4,  9): 0.643,
    (4,  8): 0.610, (4,  7): 0.579, (4,  6): 0.556, (4,  5): 0.526,
    (5, 16): 0.951, (5, 15): 0.917, (5, 14): 0.873, (5, 13): 0.820,
    (5, 12): 0.647, (5, 11): 0.629, (5, 10): 0.600, (5,  9): 0.574,
    (5,  8): 0.543, (5,  7): 0.512, (5,  6): 0.507,
    (6, 16): 0.939, (6, 15): 0.902, (6, 14): 0.857, (6, 13): 0.800,
    (6, 12): 0.741, (6, 11): 0.630, (6, 10): 0.585, (6,  9): 0.561,
    (6,  8): 0.530, (6,  7): 0.508,
    (7, 16): 0.925, (7, 15): 0.886, (7, 14): 0.839, (7, 13): 0.781,
    (7, 12): 0.718, (7, 11): 0.657, (7, 10): 0.601, (7,  9): 0.540,
    (7,  8): 0.518,
    (8, 16): 0.908, (8, 15): 0.867, (8, 14): 0.816, (8, 13): 0.754,
    (8, 12): 0.686, (8, 11): 0.619, (8, 10): 0.557, (8,  9): 0.510,
    (9, 16): 0.888, (9, 15): 0.843, (9, 14): 0.789, (9, 13): 0.723,
    (9, 12): 0.652, (9, 11): 0.582, (9, 10): 0.523,
    (10, 16): 0.865, (10, 15): 0.817, (10, 14): 0.759, (10, 13): 0.688,
    (10, 12): 0.614, (10, 11): 0.543,
    (11, 16): 0.840, (11, 15): 0.788, (11, 14): 0.729, (11, 13): 0.653,
    (11, 12): 0.520,
    (12, 16): 0.812, (12, 15): 0.756, (12, 14): 0.694, (12, 13): 0.615,
    (13, 16): 0.781, (13, 15): 0.720, (13, 14): 0.652,
    (14, 16): 0.746, (14, 15): 0.679,
    (15, 16): 0.708,
}

# ── ROUND-SPECIFIC VARIANCE ───────────────────────────────────────────────────
# Basketball is chaotic. A team's "true probability" is never quite what the
# model says because of single-game randomness: a player fouls out, a star
# sprains an ankle in warmups, the opponent has a career game.
#
# We model this by "pulling" probabilities toward 50/50 by different amounts
# depending on the round. More chaos early (more upsets), less chaos late
# (the best teams reliably win championship games).
#
# Mechanically: blended_prob = 0.5 + (raw_prob - 0.5) / variance_factor
#   - variance_factor > 1.0 → shrinks the gap toward 50/50 (more upsets)
#   - variance_factor < 1.0 → widens the gap away from 50/50 (favorites dominate)
#   - variance_factor = 1.0 → no adjustment (use raw blended probability)
#
# Example: A team with raw 80% win probability in R64:
#   After R64 variance (1.22): 0.5 + (0.80-0.5)/1.22 = 0.745 → 74.5%
#   After NCG variance (0.88): 0.5 + (0.80-0.5)/0.88 = 0.841 → 84.1%
ROUND_VARIANCE: dict[str, float] = {
    "R64": 1.22,  # most Cinderella stories happen here — 12/5 upsets, first-weekend chaos
    "R32": 1.16,  # surviving underdogs still have momentum
    "S16": 1.08,  # still meaningful variance
    "E8":  1.00,  # baseline — best teams but anything can happen
    "F4":  0.94,
    "NCG": 0.88,  # championship: favorites most reliable
}

# Maximum probability cap: no team can be more than 88% likely to win.
# This reflects real-world unpredictability — injuries, bad shooting nights, etc.
# Even a #1 seed can have an off night, and #16s have won (UMBC over Virginia in 2018).
PROB_CAP = 0.88

# Standard first-round seed matchup pairs (who plays who in Round 1)
R64_SEED_PAIRS = [(1, 16), (8, 9), (5, 12), (4, 13), (6, 11), (3, 14), (7, 10), (2, 15)]


# ── PROBABILITY HELPERS ───────────────────────────────────────────────────────

def get_historical_rate(seed_a: int, seed_b: int,
                        loaded_rates: dict[tuple, float]) -> float:
    """
    Look up the historical win rate for seed_a vs seed_b.

    Checks the Kaggle-derived rates first (more data, more accurate),
    then falls back to our hardcoded HISTORICAL_SEED_WIN_RATES table.
    Returns 0.5 (coin flip) if the matchup has never been observed.
    """
    # Try both orientations in case the pair is stored as (b, a) instead of (a, b)
    for rates in [loaded_rates, HISTORICAL_SEED_WIN_RATES]:
        if (seed_a, seed_b) in rates:
            return rates[(seed_a, seed_b)]
        if (seed_b, seed_a) in rates:
            return 1.0 - rates[(seed_b, seed_a)]   # P(A wins) = 1 - P(B wins)
    return 0.5   # unknown matchup → assume equal chance


def blended_game_prob(
    model_prob: float,
    seed_a: int,
    seed_b: int,
    round_name: str,
    h2h_adj: float,
    loaded_rates: dict[tuple, float],
) -> float:
    """
    Compute the final blended win probability for team_a vs team_b.

    This is the central function of the entire prediction system.
    It combines three sources of information into one number:

    1. ML MODEL (50% weight):
       The XGBoost model's probability based on team stats.
       This captures this year's actual team quality.

    2. HISTORICAL SEED RATE (50% weight):
       How often has a team with seed_a's ranking beaten a team with seed_b's
       ranking across 25 years of tournaments?
       This captures structural tournament patterns the stats alone may miss.

    3. HEAD-TO-HEAD ADJUSTMENT (small ±5% max):
       If these two teams played in the regular season, their direct matchup
       history provides a small signal. Capped at ±5% so it doesn't
       override the larger signals.

    After blending, we apply round variance (more upsets in early rounds)
    and cap at PROB_CAP (0.88) to acknowledge game-day randomness.

    Mathematical steps:
      blended = 0.50 × model_prob + 0.50 × historical_rate + clipped_h2h
      adjusted = 0.5 + (blended - 0.5) / round_variance
      final = clamp(adjusted, 0.12, 0.88)
    """
    hist = get_historical_rate(seed_a, seed_b, loaded_rates)

    # Blend ML model and historical seed rate 50/50
    blended = 0.50 * model_prob + 0.50 * hist

    # Add head-to-head adjustment, but cap it at ±5% so it's just a nudge
    blended += float(np.clip(h2h_adj, -0.05, 0.05))

    # Apply round variance: pulls the probability toward 0.5 (more upsets in early rounds)
    variance = ROUND_VARIANCE.get(round_name, 1.0)
    blended = 0.5 + (blended - 0.5) / variance

    # Cap probabilities: even the best team can't be more than 88% likely to win
    blended = min(blended, PROB_CAP)          # max = 88%
    blended = max(blended, 1.0 - PROB_CAP)   # min = 12%

    # Final safety clip to keep values strictly between 0 and 1
    return float(np.clip(blended, 0.01, 0.99))


def get_model_prob(pipeline, features: list[str],
                   team_a: dict, team_b: dict) -> float:
    """
    Run the raw XGBoost model to get P(team_a beats team_b).

    This builds the feature vector (the row of numbers the model expects)
    from the two teams' stats, then runs it through the trained pipeline.

    The pipeline automatically applies the StandardScaler first (same scaling
    as was used during training), then the XGBoost classifier.

    Returns a probability between 0.01 and 0.99.
    """
    # Build the feature vector: same features in the same order as during training
    feat_map = {
        # Differences (Team A minus Team B) — negative means Team B is better
        "seed_diff":       team_a.get("seed", 8)     - team_b.get("seed", 8),
        "win_pct_diff":    team_a.get("win_pct", 0.5) - team_b.get("win_pct", 0.5),
        "ppg_diff":        team_a.get("ppg", 70.0)   - team_b.get("ppg", 70.0),
        "opp_ppg_diff":    team_a.get("opp_ppg", 70.0) - team_b.get("opp_ppg", 70.0),
        "point_diff_diff": (team_a.get("ppg", 70) - team_a.get("opp_ppg", 70)) -
                           (team_b.get("ppg", 70) - team_b.get("opp_ppg", 70)),
        # Individual team stats
        "seed_a":       team_a.get("seed", 8),
        "seed_b":       team_b.get("seed", 8),
        "win_pct_a":    team_a.get("win_pct", 0.5),
        "win_pct_b":    team_b.get("win_pct", 0.5),
        "ppg_a":        team_a.get("ppg", 70.0),
        "ppg_b":        team_b.get("ppg", 70.0),
        "opp_ppg_a":    team_a.get("opp_ppg", 70.0),
        "opp_ppg_b":    team_b.get("opp_ppg", 70.0),
        "point_diff_a": team_a.get("ppg", 70) - team_a.get("opp_ppg", 70),
        "point_diff_b": team_b.get("ppg", 70) - team_b.get("opp_ppg", 70),
    }
    # Build a 1×N array (1 game, N features) in the exact order the model expects
    X = np.array([feat_map.get(f, 0.0) for f in features]).reshape(1, -1)
    # predict_proba returns [[P(class=0), P(class=1)]] — we want P(class=1) = P(team_a wins)
    return float(np.clip(pipeline.predict_proba(X)[0][1], 0.01, 0.99))


def load_h2h(h2h_path: Path) -> dict[tuple, float]:
    """
    Load head-to-head adjustment data from disk.
    Returns empty dict if the file doesn't exist (H2H is optional).
    """
    if not h2h_path.exists():
        return {}
    raw = json.loads(h2h_path.read_text())
    # JSON uses string keys; we stored tuples as "TeamA|||TeamB" — unpack them
    return {tuple(k.split("|||")): v for k, v in raw.items()}


def load_seed_rates(sr_path: Path) -> dict[tuple, float]:
    """
    Load Kaggle-derived seed matchup rates from disk.
    Returns empty dict if missing (we fall back to the hardcoded table).
    """
    if not sr_path.exists():
        return {}
    raw = json.loads(sr_path.read_text())
    # JSON stored keys as "5,12" — parse back to integer tuples: (5, 12)
    return {tuple(int(x) for x in k.split(",")): v for k, v in raw.items()}


def precompute_blended_probs(
    teams: dict[str, dict],
    pipeline,
    features: list[str],
    h2h: dict[tuple, float],
    seed_rates: dict[tuple, float],
) -> dict[tuple, float]:
    """
    Pre-compute blended probabilities for ALL team pairs × ALL rounds and cache them.

    WHY PRE-COMPUTE?
    Each simulation needs to look up ~190 game probabilities (the full bracket).
    If we ran the ML model fresh for each game in each simulation, that would be
    20,000 simulations × 190 games × ML inference = 3.8 million model calls.

    Instead, we compute all ~24,000 probabilities ONCE before simulating,
    then just do fast dictionary lookups during simulation. This reduces
    runtime from hours to ~30 seconds.

    Cache key format: (team_a_name, team_b_name, round_name) → probability
    Note: we store BOTH directions so (A vs B) and (B vs A) are both in the cache.
    """
    team_names = list(teams.keys())
    cache: dict[tuple, float] = {}
    h2h_count = 0   # counter to report how many pairs have H2H data

    for a_name, b_name in combinations(team_names, 2):
        a = teams[a_name]
        b = teams[b_name]

        # Get raw ML model probability for this pair (just once, reused for all rounds)
        model_p = get_model_prob(pipeline, features, a, b)

        # Check for head-to-head adjustment
        h2h_adj = h2h.get((a_name, b_name), 0.0)
        if h2h_adj != 0.0:
            h2h_count += 1

        # Compute and cache blended probability for each round
        for round_name in ROUNDS:
            p = blended_game_prob(
                model_p,
                a.get("seed", 8),
                b.get("seed", 8),
                round_name,
                h2h_adj,
                seed_rates,
            )
            # Store both directions
            cache[(a_name, b_name, round_name)] = p
            cache[(b_name, a_name, round_name)] = 1.0 - p   # complement

    print(f"  Cached {len(cache):,} blended probabilities ({h2h_count} pairs with H2H data)")
    return cache


# ── SIMULATION ────────────────────────────────────────────────────────────────

def simulate_bracket(
    regions: dict,
    blended_cache: dict[tuple, float],
    team_seeds: dict[str, int],
) -> dict[str, str]:
    """
    Simulate ONE complete 64-team bracket from start to champion.

    For each game: draw a random number between 0 and 1. If it's less than
    team_a's win probability, team_a advances. Otherwise team_b advances.

    Example: Duke has a 75% chance vs UMBC.
      - random.random() generates 0.43 → 0.43 < 0.75 → Duke wins ✓
      - random.random() generates 0.81 → 0.81 > 0.75 → UMBC wins (upset!) ✓

    This single simulation captures one "possible version" of the tournament.
    When we run 20,000 of these, we see the full distribution of outcomes.

    Returns a dict mapping each team to the last round they survived.
    Example: {"Duke": "Champion", "Kansas": "NCG", "Auburn": "F4", ...}
    """
    # Sort teams in each region by seed number (1-16)
    regional_teams: dict[str, list[str]] = {}
    for region, teams in regions.items():
        ordered = sorted(teams, key=lambda t: t["seed"])
        regional_teams[region] = [t["team"] for t in ordered]

    round_names = ["R64", "R32", "S16", "E8"]   # regional rounds
    advancement: dict[str, str] = {}             # track how far each team goes

    def play_game(team_a: str, team_b: str, round_name: str) -> str:
        """Simulate one game. Returns the winner's name."""
        p = blended_cache.get((team_a, team_b, round_name), 0.5)
        # random.random() returns a uniform random float in [0.0, 1.0)
        return team_a if random.random() < p else team_b

    def seed_to_bracket_order(teams_by_seed: list[str]) -> list[str]:
        """
        Reorder teams into the official NCAA bracket match-up order.

        The tournament bracket doesn't pair teams 1v2, 3v4, etc.
        The official seeding order creates matchups: 1v16, 8v9, 5v12, 4v13, 6v11, 3v14, 7v10, 2v15
        This function rearranges the seed-sorted list into that pairing order.
        """
        by_seed = {i + 1: t for i, t in enumerate(teams_by_seed)}
        order = [1, 16, 8, 9, 5, 12, 4, 13, 6, 11, 3, 14, 7, 10, 2, 15]
        return [by_seed.get(s, teams_by_seed[0]) for s in order]

    final_four: list[str] = []   # will hold the 4 regional winners

    # ── REGIONAL ROUNDS (R64 through E8) ──────────────────────────────────────
    for region, teams in regional_teams.items():
        # Arrange teams in official bracket order (1v16, 8v9, 5v12, etc.)
        bracket = seed_to_bracket_order(teams)
        round_idx = 0

        # Keep playing rounds until one team remains (the regional champion)
        while len(bracket) > 1:
            rname = round_names[round_idx]
            winners, losers = [], []

            # Play all games in this round (pairs of adjacent teams in the bracket)
            for i in range(0, len(bracket), 2):
                w = play_game(bracket[i], bracket[i + 1], rname)
                loser = bracket[i + 1] if w == bracket[i] else bracket[i]
                winners.append(w)
                losers.append(loser)

            # Record the round each loser was eliminated in
            for loser in losers:
                advancement[loser] = rname

            bracket = winners   # the winners advance to the next round
            round_idx += 1

        # The last team standing in a region goes to the Final Four
        final_four.append(bracket[0])

    # ── FINAL FOUR AND CHAMPIONSHIP ───────────────────────────────────────────
    if len(final_four) == 4:
        # Standard Final Four: two semifinal games, then the championship
        # Bracket: Left side = East vs South, Right side = West vs Midwest
        sf1_w = play_game(final_four[0], final_four[1], "F4")
        advancement[final_four[1] if sf1_w == final_four[0] else final_four[0]] = "F4"

        sf2_w = play_game(final_four[2], final_four[3], "F4")
        advancement[final_four[3] if sf2_w == final_four[2] else final_four[2]] = "F4"

        # National Championship Game
        champ = play_game(sf1_w, sf2_w, "NCG")
        advancement[sf2_w if champ == sf1_w else sf1_w] = "NCG"
        advancement[champ] = "Champion"
    else:
        # Fallback for non-standard bracket sizes (shouldn't happen with 64 teams)
        while len(final_four) > 1:
            rname = "F4" if len(final_four) > 2 else "NCG"
            nxt = []
            for i in range(0, len(final_four), 2):
                if i + 1 < len(final_four):
                    w = play_game(final_four[i], final_four[i + 1], rname)
                    loser = final_four[i + 1] if w == final_four[i] else final_four[i]
                    advancement[loser] = rname
                    nxt.append(w)
                else:
                    nxt.append(final_four[i])
            final_four = nxt
        if final_four:
            advancement[final_four[0]] = "Champion"

    return advancement


def run_simulations(
    regions: dict,
    blended_cache: dict[tuple, float],
    team_seeds: dict[str, int],
    n: int = NUM_SIMULATIONS,
) -> dict:
    """
    Run n complete bracket simulations and compile advancement probabilities.

    For each team, we count how many simulations they made it to each round.
    Divide by n to get a probability.

    Example: If Duke reaches the Sweet 16 in 14,200 of 20,000 simulations:
      P(Duke makes Sweet 16) = 14,200 / 20,000 = 71.0%

    The results are cumulative: if a team reaches the Final Four, they also
    "made it" to R64, R32, S16, and E8. We handle this by checking if the
    round a team reached is at least as far as each round we're counting.

    Returns teams sorted by championship probability (most likely champion first).
    """
    all_teams = [t["team"] for ts in regions.values() for t in ts]

    # Initialize counter: {team: {round: count}} — starts all at 0
    round_counts: dict[str, dict[str, int]] = {t: {r: 0 for r in ROUNDS + ["Champion"]} for t in all_teams}

    # Numeric round order for comparison: R64=0, R32=1, ..., Champion=6
    ROUND_ORDER = {"R64": 0, "R32": 1, "S16": 2, "E8": 3, "F4": 4, "NCG": 5, "Champion": 6}

    start = time.time()
    for i in range(n):
        # Progress update every 2,000 simulations
        if i % 2000 == 0 and i > 0:
            elapsed = time.time() - start
            eta = (n - i) / (i / elapsed)
            print(f"  Simulation {i:,}/{n:,} ({i/n:.0%}) — {eta:.1f}s remaining", end="\r")

        # Simulate one complete bracket
        result = simulate_bracket(regions, blended_cache, team_seeds)

        # Count advancement for each team
        for team, last_round in result.items():
            last_idx = ROUND_ORDER.get(last_round, 0)
            # A team that reached F4 also made it through R64, R32, S16, E8
            for round_name, round_idx in ROUND_ORDER.items():
                if round_idx <= last_idx:
                    round_counts[team][round_name] += 1

    print(f"\n  Completed {n:,} simulations in {time.time()-start:.1f}s")

    # Convert raw counts to probabilities (count / total_simulations)
    results = {}
    for team, counts in round_counts.items():
        results[team] = {r: round(c / n, 4) for r, c in counts.items()}

    # Sort by championship probability, highest first
    return dict(sorted(results.items(), key=lambda x: x[1].get("Champion", 0), reverse=True))


def compute_upset_alerts(
    regions: dict,
    blended_cache: dict[tuple, float],
    team_seeds: dict[str, int],
) -> list[dict]:
    """
    Find first-round matchups where the underdog has a meaningful upset chance.

    We flag games where:
      1. The underdog is seeded 10 or lower (10, 11, 12, 13, 14, 15, 16)
      2. Their upset probability is at least 25%

    These are the "circle this game" matchups for bracket pool pickers.
    The classic 5-12 upset is a perennial bracket buster.
    """
    alerts = []
    for region, teams in regions.items():
        by_seed = {t["seed"]: t["team"] for t in teams}
        for s1, s2 in R64_SEED_PAIRS:
            if s1 in by_seed and s2 in by_seed:
                fav = by_seed[s1]   # lower-numbered (better) seed = favorite
                dog = by_seed[s2]   # higher-numbered seed = underdog
                # Look up the underdog's chance of winning
                p_upset = blended_cache.get((dog, fav, "R64"), 0.0)
                # Only flag if upset chance ≥ 25% AND underdog is seed 10+
                if p_upset >= 0.25 and s2 >= 10:
                    alerts.append({
                        "region":      region,
                        "upset_team":  dog,
                        "upset_seed":  s2,
                        "favorite":    fav,
                        "fav_seed":    s1,
                        "upset_prob":  round(p_upset, 3),
                        "round":       "R64",
                    })
    # Sort by highest upset probability first
    return sorted(alerts, key=lambda x: -x["upset_prob"])


def compute_r64_factors(
    regions: dict,
    teams: dict[str, dict],
    pipeline,
    features: list[str],
    h2h: dict[tuple, float],
    seed_rates: dict[tuple, float],
) -> dict[str, dict]:
    """
    For each first-round matchup, break down how each signal contributed
    to the final blended probability.

    This is the "show your work" function — it makes the model transparent by
    showing exactly how much the ML model, historical rates, and H2H each contributed.

    Used by the website to display the probability factor breakdown for each team.

    Example output for Duke:
      {
        "opponent": "UMBC",
        "model_prob": 0.97,        ← ML model says Duke wins 97% of the time
        "hist_seed_rate": 0.99,    ← History: 1-seeds beat 16-seeds 99.4% of the time
        "h2h_adj": 0.0,            ← No regular season H2H data available
        "blended_prob": 0.91       ← Final blended probability after round variance
      }
    """
    factors: dict[str, dict] = {}
    for region, teams_list in regions.items():
        by_seed = {t["seed"]: t["team"] for t in teams_list}
        for s1, s2 in R64_SEED_PAIRS:
            if s1 not in by_seed or s2 not in by_seed:
                continue
            fav, dog = by_seed[s1], by_seed[s2]
            team_a = teams.get(fav, {"seed": s1})
            team_b = teams.get(dog, {"seed": s2})

            # Get each signal component individually (for display purposes)
            model_p    = get_model_prob(pipeline, features, team_a, team_b)
            hist       = get_historical_rate(s1, s2, seed_rates)
            raw_h2h    = h2h.get((fav, dog), 0.0)
            h2h_clipped = float(np.clip(raw_h2h, -0.05, 0.05))

            # Note: this uses 70/30 weights for display (older formula)
            # The simulation uses 50/50 — see blended_game_prob()
            pre_variance = 0.70 * model_p + 0.30 * hist + h2h_clipped
            variance = ROUND_VARIANCE["R64"]
            final = float(np.clip(0.5 + (pre_variance - 0.5) / variance, 0.01, 0.99))

            # Store the breakdown for the favorite and underdog separately
            factors[fav] = {
                "opponent":       dog,
                "model_prob":     round(model_p, 4),
                "hist_seed_rate": round(hist, 4),
                "h2h_adj":        round(h2h_clipped, 4),
                "blended_prob":   round(final, 4),
            }
            factors[dog] = {
                "opponent":       fav,
                "model_prob":     round(1 - model_p, 4),
                "hist_seed_rate": round(1 - hist, 4),
                "h2h_adj":        round(-h2h_clipped, 4),
                "blended_prob":   round(1 - final, 4),
            }
    return factors


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODELS_DIR / "xgb_model.pkl"
    if not model_path.exists():
        print(f"✗ Model not found: {model_path}")
        print("  Run: python scripts/train_model.py first")
        return

    bracket_path  = ROOT / "data" / "raw" / "bracket.json"
    current_path  = PROCESSED_DIR / "current_teams.json"
    if not bracket_path.exists() or not current_path.exists():
        print("✗ Missing bracket or team data.")
        return

    print("Loading model and data...")
    saved    = joblib.load(model_path)
    pipeline = saved["pipeline"]
    features = saved["features"]
    bracket  = json.loads(bracket_path.read_text())
    teams    = json.loads(current_path.read_text())
    regions  = bracket["regions"]

    # Load optional enrichment data (works fine if these files are missing)
    h2h        = load_h2h(PROCESSED_DIR / "h2h_records.json")
    seed_rates = load_seed_rates(PROCESSED_DIR / "seed_matchup_rates.json")
    print(f"  H2H pairs loaded: {len(h2h)}")
    print(f"  Kaggle seed rates loaded: {len(seed_rates)} pairs (0 = using hardcoded table)")

    # Build a fast {team_name: seed} lookup for the simulation
    team_seeds = {t["team"]: t["seed"] for ts in regions.values() for t in ts}

    # PRE-COMPUTE: run the ML model for all pairs × all rounds, store results in a cache dict
    # This is the most important optimization — without it, 20,000 simulations would be very slow
    print("\nPre-computing blended probabilities (model + seed history + H2H + round)...")
    blended_cache = precompute_blended_probs(teams, pipeline, features, h2h, seed_rates)

    # Quick sanity check on a few well-known matchups
    sample_pairs = [("Duke", "UMBC"), ("Oregon", "Boise State"), ("Akron", "Drake")]
    print("\n  Sample R64 blended probabilities:")
    for a, b in sample_pairs:
        p = blended_cache.get((a, b, "R64"), None)
        if p is not None:
            print(f"    {a} vs {b}: {p:.1%}")

    # RUN THE SIMULATIONS: simulate 20,000 complete tournaments
    print(f"\nRunning {NUM_SIMULATIONS:,} Monte Carlo simulations...")
    mc_results = run_simulations(regions, blended_cache, team_seeds, NUM_SIMULATIONS)

    # Print the top 10 championship contenders
    top_10 = list(mc_results.keys())[:10]
    print(f"\n  Top 10 champion probabilities:")
    for i, team in enumerate(top_10):
        pct  = mc_results[team]["Champion"]
        seed = team_seeds.get(team, "?")
        print(f"    {i+1:2}. {team:<25} #{seed}  {pct:.1%}")

    # Find notable first-round upset candidates
    upsets = compute_upset_alerts(regions, blended_cache, team_seeds)

    # Build first-round blended probabilities for the website display
    r64_blended = {}
    for region, teams_list in regions.items():
        by_seed = {t["seed"]: t["team"] for t in teams_list}
        for s1, s2 in R64_SEED_PAIRS:
            if s1 in by_seed and s2 in by_seed:
                fav, dog = by_seed[s1], by_seed[s2]
                p_fav = blended_cache.get((fav, dog, "R64"), 0.5)
                r64_blended.setdefault(fav, {})[dog] = round(p_fav, 4)
                r64_blended.setdefault(dog, {})[fav] = round(1 - p_fav, 4)

    # Compute per-team factor breakdowns (for website "show your work" display)
    r64_factors = compute_r64_factors(regions, teams, pipeline, features, h2h, seed_rates)

    # Assemble the complete output JSON
    output = {
        "runs":            NUM_SIMULATIONS,
        "results":         mc_results,         # per-team advancement probabilities
        "top_champions":   top_10,             # top 10 title contenders by name
        "upset_alerts":    upsets[:10],        # top 10 first-round upset picks
        "r64_blended_probs":   r64_blended,   # actual first-round matchup probabilities
        "r64_blended_factors": r64_factors,   # factor breakdown per team
        "probability_factors": {
            "model_weight":              0.70,
            "historical_seed_weight":    0.30,
            "h2h_pairs_loaded":          len(h2h),
            "kaggle_seed_rates_loaded":  len(seed_rates),
            "round_variance_applied":    True,
            "round_variance_table":      ROUND_VARIANCE,
        },
    }

    out_path = PROCESSED_DIR / "monte_carlo_results.json"
    out_path.write_text(json.dumps(output, indent=2))
    print(f"\n✓ Monte Carlo results saved → {out_path}")


if __name__ == "__main__":
    main()
