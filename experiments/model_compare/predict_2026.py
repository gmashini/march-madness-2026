from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from compare_models import (
    BASE_METRICS,
    OUTPUT_DIR,
    build_matchup_dataset,
    build_team_season_features,
    fit_best_model,
    load_inputs,
    make_model_specs,
    backtest_models,
)


ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

CURRENT_STATS_PATH = RAW_DIR / "team_stats.json"
BRACKET_PATH = RAW_DIR / "bracket.json"
MODEL_PATH = OUTPUT_DIR / "best_model.joblib"
PREDICTIONS_PATH = OUTPUT_DIR / "predictions_2026.json"
CURRENT_TEAMS_PATH = OUTPUT_DIR / "current_team_features.json"


def build_current_teams(bracket: dict, stats: dict[str, dict]) -> dict[str, dict]:
    import difflib

    stat_names = list(stats.keys())
    result: dict[str, dict] = {}

    for region, teams in bracket.get("regions", {}).items():
        for team_info in teams:
            name = team_info["team"]
            seed = int(team_info["seed"])

            matched_name = name
            if name in stats:
                team_stats = stats[name].copy()
            else:
                matches = difflib.get_close_matches(name, stat_names, n=1, cutoff=0.6)
                if matches:
                    matched_name = matches[0]
                    team_stats = stats[matched_name].copy()
                    team_stats["_matched_from"] = matched_name
                else:
                    team_stats = {}
                    team_stats["_estimated"] = True

            result[name] = {
                "seed": seed,
                "region": region,
                "source_name": matched_name,
                **team_stats,
            }

    return result


def current_team_to_model_features(team: dict) -> dict[str, float]:
    ppg = float(team.get("ppg", np.nan))
    opp_ppg = float(team.get("opp_ppg", np.nan))
    pace = float(team.get("pace", np.nan))
    adj_off = float(team.get("adj_off", np.nan))
    adj_def = float(team.get("adj_def", np.nan))
    if not np.isfinite(adj_def) or adj_def <= 0:
        if np.isfinite(opp_ppg) and np.isfinite(pace) and pace > 0:
            adj_def = 100.0 * opp_ppg / pace
        else:
            adj_def = np.nan

    net_rank = float(team.get("net_rank", np.nan))
    sos_rank = float(team.get("sos_rank", np.nan))
    if not np.isfinite(net_rank) or net_rank <= 0:
        net_rank = sos_rank if np.isfinite(sos_rank) and sos_rank > 0 else np.nan

    orb = float(team.get("orb", np.nan))
    trb = float(team.get("trb", np.nan))
    drb = float(team.get("drb", np.nan))
    if (not np.isfinite(drb) or drb <= 0) and np.isfinite(trb) and np.isfinite(orb):
        drb = max(trb - orb, 0.0)

    tov = float(team.get("tov", np.nan))
    ast = float(team.get("ast", np.nan))
    stl = float(team.get("stl", np.nan))
    blk = float(team.get("blk", np.nan))
    sos = float(team.get("sos", np.nan))
    fg_pct = float(team.get("fg_pct", np.nan))
    ft_pct = float(team.get("ft_pct", np.nan))

    features = {
        "seed": float(team.get("seed", np.nan)),
        "win_pct": float(team.get("win_pct", np.nan)),
        "avg_margin": ppg - opp_ppg if np.isfinite(ppg) and np.isfinite(opp_ppg) else np.nan,
        "avg_pts": ppg,
        "avg_pts_allowed": opp_ppg,
        "possessions": pace,
        "off_rating": adj_off,
        "def_rating": adj_def,
        "net_rating": adj_off - adj_def if np.isfinite(adj_off) and np.isfinite(adj_def) else np.nan,
        "efg_pct": fg_pct,
        "opp_efg_pct": np.nan,
        "ft_rate": ft_pct,
        "opp_ft_rate": np.nan,
        "tov_pct": tov / pace if np.isfinite(tov) and np.isfinite(pace) and pace > 0 else np.nan,
        "opp_tov_pct": np.nan,
        "orb_pct": orb / trb if np.isfinite(orb) and np.isfinite(trb) and trb > 0 else np.nan,
        "drb_pct": drb / trb if np.isfinite(drb) and np.isfinite(trb) and trb > 0 else np.nan,
        "ast_rate": ast / ppg if np.isfinite(ast) and np.isfinite(ppg) and ppg > 0 else np.nan,
        "stl_rate": stl / pace if np.isfinite(stl) and np.isfinite(pace) and pace > 0 else np.nan,
        "blk_rate": blk / pace if np.isfinite(blk) and np.isfinite(pace) and pace > 0 else np.nan,
        "sos_win_pct": np.nan,
        "sos_net_rating": sos,
        "massey_median": net_rank,
        "massey_mean": net_rank,
        "massey_best": net_rank,
    }
    return features


def build_feature_vector(team_a: dict[str, float], team_b: dict[str, float], feature_names: list[str]) -> dict[str, float]:
    row: dict[str, float] = {}
    for metric in BASE_METRICS:
        a_val = team_a.get(metric, np.nan)
        b_val = team_b.get(metric, np.nan)
        row[f"{metric}_a"] = a_val
        row[f"{metric}_b"] = b_val
        row[f"{metric}_diff"] = a_val - b_val if np.isfinite(a_val) and np.isfinite(b_val) else np.nan
    return {name: row.get(name, np.nan) for name in feature_names}


def compute_all_matchups(model, feature_names: list[str], teams: dict[str, dict]) -> dict[str, dict[str, float]]:
    all_matchups: dict[str, dict[str, float]] = {name: {} for name in teams}
    converted = {name: current_team_to_model_features(team) for name, team in teams.items()}

    for team_a, team_b in combinations(teams.keys(), 2):
        vector_ab = build_feature_vector(converted[team_a], converted[team_b], feature_names)
        prob_a = float(model.predict_proba(pd.DataFrame([vector_ab], columns=feature_names))[0][1])
        prob_a = float(np.clip(prob_a, 0.01, 0.99))
        all_matchups[team_a][team_b] = round(prob_a, 4)
        all_matchups[team_b][team_a] = round(1.0 - prob_a, 4)

    return all_matchups


def compute_first_round(bracket: dict, all_matchups: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    first_round: dict[str, dict[str, float]] = {}
    for games in bracket.get("first_round", {}).values():
        for game in games:
            team_a = game["team_a"]
            team_b = game["team_b"]
            prob_a = all_matchups[team_a][team_b]
            first_round.setdefault(team_a, {})[team_b] = prob_a
            first_round.setdefault(team_b, {})[team_a] = round(1.0 - prob_a, 4)
    return first_round


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not CURRENT_STATS_PATH.exists() or not BRACKET_PATH.exists():
        raise FileNotFoundError("Missing current season inputs in data/raw/")

    regular, tourney, seeds, massey = load_inputs()
    team_features = build_team_season_features(regular, seeds, massey)
    matchup_df = build_matchup_dataset(tourney, team_features)
    specs = make_model_specs()
    summary, season_details = backtest_models(matchup_df, specs)
    best_model_name = str(summary.iloc[0]["model"])
    best_spec = next(spec for spec in specs if spec.name == best_model_name)
    model, top_features = fit_best_model(matchup_df, best_spec)

    stats = json.loads(CURRENT_STATS_PATH.read_text())
    bracket = json.loads(BRACKET_PATH.read_text())
    current_teams = build_current_teams(bracket, stats)
    current_team_features = {
        name: {
            **team,
            "model_features": current_team_to_model_features(team),
        }
        for name, team in current_teams.items()
    }

    all_matchups = compute_all_matchups(model, best_spec.features, current_teams)
    first_round = compute_first_round(bracket, all_matchups)

    joblib.dump(
        {
            "model_name": best_model_name,
            "features": best_spec.features,
            "pipeline": model,
            "backtest_summary": summary.to_dict(orient="records"),
        },
        MODEL_PATH,
    )

    CURRENT_TEAMS_PATH.write_text(json.dumps(current_team_features, indent=2))
    output = {
        "model_name": best_model_name,
        "features_used": best_spec.features,
        "backtest_summary": summary.round(4).to_dict(orient="records"),
        "top_features": top_features,
        "season_backtest": season_details,
        "r64_matchups": first_round,
        "all_matchups": all_matchups,
    }
    PREDICTIONS_PATH.write_text(json.dumps(output, indent=2))

    print(f"Best model: {best_model_name}")
    print(f"Saved model → {MODEL_PATH}")
    print(f"Saved team features → {CURRENT_TEAMS_PATH}")
    print(f"Saved predictions → {PREDICTIONS_PATH}")


if __name__ == "__main__":
    main()
