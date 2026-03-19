#!/usr/bin/env python3
"""
build_results.py — Compare ML predictions vs actual tournament results.

USAGE:
  python scripts/build_results.py

  Reads:  data/actual_results.json          (you fill this in as games are played)
          ../dead-reckoning-site/march-madness/bracket_data.json  (ML predictions)

  Writes: ../dead-reckoning-site/march-madness/results_data.json  (powers the site)

HOW TO USE:
  1. As each game is played, open data/actual_results.json
  2. Set "winner" to the winning team name for each completed game
  3. Update "last_updated" to today's date
  4. Add the round name to "rounds_complete" once a full round is done
     e.g. "rounds_complete": ["R64", "R32"]
  5. Run: python scripts/build_results.py
  6. Copy dead-reckoning-site/march-madness/ to your web host (or git push)
"""

import json
import sys
from datetime import datetime
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR   = Path(__file__).parent
REPO_ROOT    = SCRIPT_DIR.parent
SITE_DIR     = REPO_ROOT.parent / "dead-reckoning-site" / "march-madness"
ACTUALS_FILE = REPO_ROOT / "data" / "actual_results.json"
BRACKET_FILE = SITE_DIR / "bracket_data.json"
OUTPUT_FILE  = SITE_DIR / "results_data.json"

# ── ESPN-style bracket scoring ─────────────────────────────────────────────────
ROUND_POINTS = {
    "R64": 10,
    "R32": 20,
    "S16": 40,
    "E8":  80,
    "F4":  160,
    "NCG": 320,
}
ROUND_LABELS = {
    "R64": "Round of 64",
    "R32": "Round of 32",
    "S16": "Sweet 16",
    "E8":  "Elite 8",
    "F4":  "Final Four",
    "NCG": "Championship",
}


def load_json(path: Path) -> dict:
    if not path.exists():
        print(f"ERROR: File not found: {path}", file=sys.stderr)
        sys.exit(1)
    with open(path) as f:
        return json.load(f)


def compare_game(pred_winner: str, actual_winner) -> dict:
    """Return comparison dict for one game."""
    if actual_winner is None:
        return {"played": False, "correct": None, "points": 0}
    correct = pred_winner == actual_winner
    return {"played": True, "correct": correct, "points": 0}  # points set by caller


def is_upset(s_winner: int, s_loser: int) -> bool:
    """Higher seed number (weaker team) beating lower seed number = upset."""
    return s_winner > s_loser


def build_results():
    print("Loading predictions …")
    bracket  = load_json(BRACKET_FILE)
    actuals  = load_json(ACTUALS_FILE)

    # Use the claude model predictions (primary model)
    pb = bracket["models"]["claude"]["predicted_bracket"]

    games      = []   # flat list of all game comparisons
    by_round   = {}   # round → {correct, total, points, max_points}
    upsets     = []   # predicted/actual upsets

    # ── Regional rounds (R64, R32, S16, E8) ─────────────────────────────────
    for region in ["East", "West", "Midwest", "South"]:
        pred_region   = pb["regions"][region]["rounds"]
        actual_region = actuals["regions"][region]["rounds"]

        for rnd in ["R64", "R32", "S16", "E8"]:
            pred_games   = pred_region.get(rnd, [])
            actual_games = actual_region.get(rnd, [])
            pts = ROUND_POINTS[rnd]

            for i, pg in enumerate(pred_games):
                ag = actual_games[i] if i < len(actual_games) else {}
                actual_winner = ag.get("winner")
                cmp = compare_game(pg["winner"], actual_winner)
                points_earned = pts if cmp["correct"] else 0

                # Upset detection
                if actual_winner:
                    # figure out which seed won
                    w_seed = pg["s1"] if actual_winner == pg["t1"] else pg["s2"]
                    l_seed = pg["s2"] if actual_winner == pg["t1"] else pg["s1"]
                    upset_happened = is_upset(w_seed, l_seed)
                    # Did we predict this correctly?
                    pred_w_seed = pg["w_seed"] if "w_seed" in pg else (pg["s1"] if pg["winner"] == pg["t1"] else pg["s2"])
                    upset_predicted = is_upset(pred_w_seed, (pg["s2"] if pg["winner"] == pg["t1"] else pg["s1"]))
                    if upset_happened or upset_predicted:
                        upsets.append({
                            "round": rnd,
                            "round_label": ROUND_LABELS[rnd],
                            "region": region,
                            "t1": pg["t1"], "s1": pg["s1"],
                            "t2": pg["t2"], "s2": pg["s2"],
                            "predicted_winner": pg["winner"],
                            "actual_winner": actual_winner,
                            "upset_happened": upset_happened,
                            "upset_predicted": upset_predicted,
                            "correct": cmp["correct"],
                        })
                else:
                    upset_happened = None
                    upset_predicted = None

                game_entry = {
                    "round": rnd,
                    "round_label": ROUND_LABELS[rnd],
                    "region": region,
                    "t1": pg["t1"], "s1": pg["s1"],
                    "t2": pg["t2"], "s2": pg["s2"],
                    "predicted_winner": pg["winner"],
                    "pred_prob": pg.get("prob"),
                    "actual_winner": actual_winner,
                    "played": cmp["played"],
                    "correct": cmp["correct"],
                    "points_earned": points_earned,
                    "points_possible": pts,
                    "upset_happened": upset_happened,
                }
                games.append(game_entry)

                # Accumulate by_round
                if rnd not in by_round:
                    by_round[rnd] = {"correct": 0, "incorrect": 0, "pending": 0,
                                     "total": 0, "points": 0, "max_points": 0,
                                     "label": ROUND_LABELS[rnd]}
                by_round[rnd]["total"]      += 1
                by_round[rnd]["max_points"] += pts
                if cmp["played"]:
                    by_round[rnd]["points"] += points_earned
                    if cmp["correct"]:
                        by_round[rnd]["correct"] += 1
                    else:
                        by_round[rnd]["incorrect"] += 1
                else:
                    by_round[rnd]["pending"] += 1

    # ── Final Four ────────────────────────────────────────────────────────────
    for key, label_key in [("f4_left", "F4"), ("f4_right", "F4")]:
        pg = pb[key]
        ag = actuals.get(key, {})
        actual_winner = ag.get("winner")
        cmp = compare_game(pg["winner"], actual_winner)
        pts = ROUND_POINTS["F4"]
        points_earned = pts if cmp["correct"] else 0

        game_entry = {
            "round": "F4",
            "round_label": ROUND_LABELS["F4"],
            "region": "Final Four",
            "t1": pg["t1"], "s1": pg["s1"],
            "t2": pg["t2"], "s2": pg["s2"],
            "predicted_winner": pg["winner"],
            "pred_prob": pg.get("prob"),
            "actual_winner": actual_winner,
            "played": cmp["played"],
            "correct": cmp["correct"],
            "points_earned": points_earned,
            "points_possible": pts,
            "upset_happened": None,
        }
        games.append(game_entry)

        if "F4" not in by_round:
            by_round["F4"] = {"correct": 0, "incorrect": 0, "pending": 0,
                               "total": 0, "points": 0, "max_points": 0,
                               "label": ROUND_LABELS["F4"]}
        by_round["F4"]["total"]      += 1
        by_round["F4"]["max_points"] += pts
        if cmp["played"]:
            by_round["F4"]["points"] += points_earned
            if cmp["correct"]: by_round["F4"]["correct"] += 1
            else:               by_round["F4"]["incorrect"] += 1
        else:
            by_round["F4"]["pending"] += 1

    # ── Championship ──────────────────────────────────────────────────────────
    pg = pb["ncg"]
    ag = actuals.get("ncg", {})
    actual_winner = ag.get("winner")
    cmp = compare_game(pg["winner"], actual_winner)
    pts = ROUND_POINTS["NCG"]
    points_earned = pts if cmp["correct"] else 0

    games.append({
        "round": "NCG",
        "round_label": ROUND_LABELS["NCG"],
        "region": "Championship",
        "t1": pg["t1"], "s1": pg["s1"],
        "t2": pg["t2"], "s2": pg["s2"],
        "predicted_winner": pg["winner"],
        "pred_prob": pg.get("prob"),
        "actual_winner": actual_winner,
        "played": cmp["played"],
        "correct": cmp["correct"],
        "points_earned": points_earned,
        "points_possible": pts,
        "upset_happened": None,
    })
    by_round["NCG"] = {
        "correct": 1 if cmp["correct"] else 0,
        "incorrect": 1 if (cmp["played"] and not cmp["correct"]) else 0,
        "pending": 0 if cmp["played"] else 1,
        "total": 1,
        "points": points_earned,
        "max_points": pts,
        "label": ROUND_LABELS["NCG"],
    }

    # ── Overall scoring ───────────────────────────────────────────────────────
    played_games  = [g for g in games if g["played"]]
    correct_games = [g for g in games if g["correct"]]

    total_possible   = sum(v["max_points"] for v in by_round.values())
    total_earned     = sum(v["points"]     for v in by_round.values())
    total_played     = sum(v["correct"] + v["incorrect"] for v in by_round.values())
    total_correct    = sum(v["correct"] for v in by_round.values())
    total_pending    = sum(v["pending"] for v in by_round.values())
    pct_correct      = round(total_correct / total_played, 4) if total_played else None
    pct_points       = round(total_earned  / total_possible, 4) if total_possible else None

    # Add pct to each round
    for rnd, rv in by_round.items():
        played_in_round = rv["correct"] + rv["incorrect"]
        rv["pct_correct"] = round(rv["correct"] / played_in_round, 4) if played_in_round else None

    # ── Build output ──────────────────────────────────────────────────────────
    output = {
        "year": 2026,
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "last_updated": actuals.get("last_updated"),
        "rounds_complete": actuals.get("rounds_complete", []),
        "model_predicted_champion": pb["ncg"]["winner"],
        "actual_champion": actuals["ncg"].get("winner"),
        "scoring": {
            "total_possible":  total_possible,
            "total_earned":    total_earned,
            "total_played":    total_played,
            "total_correct":   total_correct,
            "total_pending":   total_pending,
            "total_games":     len(games),
            "pct_correct":     pct_correct,
            "pct_points":      pct_points,
        },
        "by_round": by_round,
        "upsets": upsets,
        "games": games,
    }

    # ── Write output ──────────────────────────────────────────────────────────
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, "w") as f:
        json.dump(output, f, indent=2)

    # ── Print summary ─────────────────────────────────────────────────────────
    print(f"\n{'='*55}")
    print(f"  DEAD RECKONING — Predictions vs Reality  ({2026})")
    print(f"{'='*55}")
    print(f"  Games played:   {total_played} / {len(games)}")
    print(f"  Correct picks:  {total_correct} / {total_played or '—'}"
          + (f"  ({pct_correct*100:.1f}%)" if pct_correct else ""))
    print(f"  Bracket points: {total_earned} / {total_possible}"
          + (f"  ({pct_points*100:.1f}%)" if pct_points else ""))
    print(f"\n  By round:")
    for rnd in ["R64","R32","S16","E8","F4","NCG"]:
        if rnd in by_round:
            rv = by_round[rnd]
            played_r = rv["correct"] + rv["incorrect"]
            pct_s = f"{rv['pct_correct']*100:.0f}%" if rv["pct_correct"] is not None else "—"
            print(f"    {ROUND_LABELS[rnd]:<16}  {rv['correct']:>2}/{played_r:<2}  {pct_s}  "
                  f"({rv['points']}/{rv['max_points']} pts)")
    print(f"\n  Predicted champion: {output['model_predicted_champion']}")
    print(f"  Actual champion:    {output['actual_champion'] or '(TBD)'}")
    print(f"\n  Output written to:")
    print(f"  {OUTPUT_FILE}")
    print(f"{'='*55}\n")

    if total_played == 0:
        print("  ℹ️  No results entered yet. Fill in data/actual_results.json")
        print("     and re-run this script after each round.\n")


if __name__ == "__main__":
    build_results()
