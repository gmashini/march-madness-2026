from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
except ModuleNotFoundError:
    XGBClassifier = None


ROOT = Path(__file__).resolve().parents[2]
KAGGLE_DIR = ROOT / "data" / "kaggle"
OUTPUT_DIR = ROOT / "experiments" / "model_compare" / "output"

REGULAR_PATH = KAGGLE_DIR / "MRegularSeasonDetailedResults.csv"
TOURNEY_PATH = KAGGLE_DIR / "MNCAATourneyDetailedResults.csv"
SEEDS_PATH = KAGGLE_DIR / "MNCAATourneySeeds.csv"
MASSEY_PATH = KAGGLE_DIR / "MMasseyOrdinals.csv"


BASE_METRICS = [
    "seed",
    "win_pct",
    "avg_margin",
    "avg_pts",
    "avg_pts_allowed",
    "possessions",
    "off_rating",
    "def_rating",
    "net_rating",
    "efg_pct",
    "opp_efg_pct",
    "ft_rate",
    "opp_ft_rate",
    "tov_pct",
    "opp_tov_pct",
    "orb_pct",
    "drb_pct",
    "ast_rate",
    "stl_rate",
    "blk_rate",
    "sos_win_pct",
    "sos_net_rating",
    "massey_median",
    "massey_mean",
    "massey_best",
]

DELTA_FEATURES = [f"{metric}_diff" for metric in BASE_METRICS]
TEAM_FEATURES = [f"{metric}_{side}" for metric in BASE_METRICS for side in ("a", "b")]
RICH_FEATURES = DELTA_FEATURES + TEAM_FEATURES
SEED_FEATURES = ["seed_diff", "seed_a", "seed_b"]


@dataclass(frozen=True)
class ModelSpec:
    name: str
    features: list[str]
    pipeline: Pipeline


def parse_seed(seed_str: str) -> int:
    digits = "".join(ch for ch in str(seed_str) if ch.isdigit())
    return int(digits) if digits else 16


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    required = [REGULAR_PATH, TOURNEY_PATH, SEEDS_PATH, MASSEY_PATH]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing Kaggle files: {missing}")

    regular = pd.read_csv(REGULAR_PATH)
    tourney = pd.read_csv(TOURNEY_PATH)
    seeds = pd.read_csv(SEEDS_PATH)
    massey = pd.read_csv(MASSEY_PATH)
    return regular, tourney, seeds, massey


def compute_possessions(fga: pd.Series, fta: pd.Series, orb: pd.Series, tov: pd.Series) -> pd.Series:
    return fga - orb + tov + 0.475 * fta


def build_team_season_features(
    regular: pd.DataFrame,
    seeds: pd.DataFrame,
    massey: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict] = []

    for _, game in regular.iterrows():
        season = int(game["Season"])

        w_poss = max(float(game["WFGA"] - game["WOR"] + game["WTO"] + 0.475 * game["WFTA"]), 1.0)
        l_poss = max(float(game["LFGA"] - game["LOR"] + game["LTO"] + 0.475 * game["LFTA"]), 1.0)
        pace = (w_poss + l_poss) / 2.0

        rows.append(
            {
                "Season": season,
                "TeamID": int(game["WTeamID"]),
                "OppTeamID": int(game["LTeamID"]),
                "win": 1,
                "pts": float(game["WScore"]),
                "pts_allowed": float(game["LScore"]),
                "margin": float(game["WScore"] - game["LScore"]),
                "possessions": pace,
                "efg_num": float(game["WFGM"] + 0.5 * game["WFGM3"]),
                "fga": float(game["WFGA"]),
                "opp_efg_num": float(game["LFGM"] + 0.5 * game["LFGM3"]),
                "opp_fga": float(game["LFGA"]),
                "ftm": float(game["WFTM"]),
                "fta": float(game["WFTA"]),
                "opp_ftm": float(game["LFTM"]),
                "opp_fta": float(game["LFTA"]),
                "tov": float(game["WTO"]),
                "opp_tov": float(game["LTO"]),
                "orb": float(game["WOR"]),
                "opp_orb": float(game["LOR"]),
                "drb": float(game["WDR"]),
                "opp_drb": float(game["LDR"]),
                "ast": float(game["WAst"]),
                "stl": float(game["WStl"]),
                "blk": float(game["WBlk"]),
                "fgm": float(game["WFGM"]),
                "opp_fgm": float(game["LFGM"]),
            }
        )
        rows.append(
            {
                "Season": season,
                "TeamID": int(game["LTeamID"]),
                "OppTeamID": int(game["WTeamID"]),
                "win": 0,
                "pts": float(game["LScore"]),
                "pts_allowed": float(game["WScore"]),
                "margin": float(game["LScore"] - game["WScore"]),
                "possessions": pace,
                "efg_num": float(game["LFGM"] + 0.5 * game["LFGM3"]),
                "fga": float(game["LFGA"]),
                "opp_efg_num": float(game["WFGM"] + 0.5 * game["WFGM3"]),
                "opp_fga": float(game["WFGA"]),
                "ftm": float(game["LFTM"]),
                "fta": float(game["LFTA"]),
                "opp_ftm": float(game["WFTM"]),
                "opp_fta": float(game["WFTA"]),
                "tov": float(game["LTO"]),
                "opp_tov": float(game["WTO"]),
                "orb": float(game["LOR"]),
                "opp_orb": float(game["WOR"]),
                "drb": float(game["LDR"]),
                "opp_drb": float(game["WDR"]),
                "ast": float(game["LAst"]),
                "stl": float(game["LStl"]),
                "blk": float(game["LBlk"]),
                "fgm": float(game["LFGM"]),
                "opp_fgm": float(game["WFGM"]),
            }
        )

    game_rows = pd.DataFrame(rows)
    grouped = (
        game_rows.groupby(["Season", "TeamID"])
        .agg(
            games=("win", "count"),
            wins=("win", "sum"),
            avg_pts=("pts", "mean"),
            avg_pts_allowed=("pts_allowed", "mean"),
            avg_margin=("margin", "mean"),
            possessions=("possessions", "mean"),
            pts_sum=("pts", "sum"),
            pts_allowed_sum=("pts_allowed", "sum"),
            poss_sum=("possessions", "sum"),
            efg_num=("efg_num", "sum"),
            fga=("fga", "sum"),
            opp_efg_num=("opp_efg_num", "sum"),
            opp_fga=("opp_fga", "sum"),
            ftm=("ftm", "sum"),
            fta=("fta", "sum"),
            opp_ftm=("opp_ftm", "sum"),
            opp_fta=("opp_fta", "sum"),
            tov=("tov", "sum"),
            opp_tov=("opp_tov", "sum"),
            orb=("orb", "sum"),
            opp_orb=("opp_orb", "sum"),
            drb=("drb", "sum"),
            opp_drb=("opp_drb", "sum"),
            ast=("ast", "sum"),
            stl=("stl", "sum"),
            blk=("blk", "sum"),
            fgm=("fgm", "sum"),
            opp_fgm=("opp_fgm", "sum"),
        )
        .reset_index()
    )

    grouped["win_pct"] = grouped["wins"] / grouped["games"].clip(lower=1)
    grouped["off_rating"] = 100.0 * grouped["pts_sum"] / grouped["poss_sum"].clip(lower=1)
    grouped["def_rating"] = 100.0 * grouped["pts_allowed_sum"] / grouped["poss_sum"].clip(lower=1)
    grouped["net_rating"] = grouped["off_rating"] - grouped["def_rating"]
    grouped["efg_pct"] = grouped["efg_num"] / grouped["fga"].clip(lower=1)
    grouped["opp_efg_pct"] = grouped["opp_efg_num"] / grouped["opp_fga"].clip(lower=1)
    grouped["ft_rate"] = grouped["ftm"] / grouped["fga"].clip(lower=1)
    grouped["opp_ft_rate"] = grouped["opp_ftm"] / grouped["opp_fga"].clip(lower=1)
    grouped["tov_pct"] = grouped["tov"] / grouped["poss_sum"].clip(lower=1)
    grouped["opp_tov_pct"] = grouped["opp_tov"] / grouped["poss_sum"].clip(lower=1)
    grouped["orb_pct"] = grouped["orb"] / (grouped["orb"] + grouped["opp_drb"]).clip(lower=1)
    grouped["drb_pct"] = grouped["drb"] / (grouped["drb"] + grouped["opp_orb"]).clip(lower=1)
    grouped["ast_rate"] = grouped["ast"] / grouped["fgm"].clip(lower=1)
    grouped["stl_rate"] = grouped["stl"] / grouped["poss_sum"].clip(lower=1)
    grouped["blk_rate"] = grouped["blk"] / grouped["opp_fgm"].clip(lower=1)

    strength = grouped[["Season", "TeamID", "win_pct", "net_rating"]].rename(
        columns={"TeamID": "OppTeamID", "win_pct": "opp_win_pct", "net_rating": "opp_net_rating"}
    )
    schedule = game_rows[["Season", "TeamID", "OppTeamID"]].merge(
        strength, on=["Season", "OppTeamID"], how="left"
    )
    sos = (
        schedule.groupby(["Season", "TeamID"])
        .agg(
            sos_win_pct=("opp_win_pct", "mean"),
            sos_net_rating=("opp_net_rating", "mean"),
        )
        .reset_index()
    )
    grouped = grouped.merge(sos, on=["Season", "TeamID"], how="left")

    seeds = seeds.copy()
    seeds["seed"] = seeds["Seed"].apply(parse_seed)
    grouped = grouped.merge(seeds[["Season", "TeamID", "seed"]], on=["Season", "TeamID"], how="left")

    massey = massey.copy()
    max_day = massey.groupby("Season")["RankingDayNum"].transform("max")
    massey = massey[massey["RankingDayNum"] == max_day]
    massey_summary = (
        massey.groupby(["Season", "TeamID"])
        .agg(
            massey_median=("OrdinalRank", "median"),
            massey_mean=("OrdinalRank", "mean"),
            massey_best=("OrdinalRank", "min"),
        )
        .reset_index()
    )
    grouped = grouped.merge(massey_summary, on=["Season", "TeamID"], how="left")

    return grouped[
        ["Season", "TeamID"] + BASE_METRICS
    ].sort_values(["Season", "TeamID"]).reset_index(drop=True)


def build_matchup_dataset(tourney: pd.DataFrame, team_features: pd.DataFrame) -> pd.DataFrame:
    feature_lookup = team_features.set_index(["Season", "TeamID"])
    rows: list[dict] = []

    for _, game in tourney.iterrows():
        season = int(game["Season"])
        winner = int(game["WTeamID"])
        loser = int(game["LTeamID"])

        if (season, winner) not in feature_lookup.index or (season, loser) not in feature_lookup.index:
            continue

        win_features = feature_lookup.loc[(season, winner)]
        lose_features = feature_lookup.loc[(season, loser)]

        rows.append(make_row(season, winner, loser, win_features, lose_features, 1))
        rows.append(make_row(season, loser, winner, lose_features, win_features, 0))

    return pd.DataFrame(rows)


def make_row(
    season: int,
    team_a: int,
    team_b: int,
    a_stats: pd.Series,
    b_stats: pd.Series,
    label: int,
) -> dict:
    row = {
        "season": season,
        "team_a_id": team_a,
        "team_b_id": team_b,
        "label": label,
        "seed_diff": float(a_stats["seed"] - b_stats["seed"]),
    }
    for metric in BASE_METRICS:
        a_val = float(a_stats[metric]) if pd.notna(a_stats[metric]) else np.nan
        b_val = float(b_stats[metric]) if pd.notna(b_stats[metric]) else np.nan
        row[f"{metric}_a"] = a_val
        row[f"{metric}_b"] = b_val
        row[f"{metric}_diff"] = a_val - b_val if pd.notna(a_val) and pd.notna(b_val) else np.nan
    return row


def make_model_specs() -> list[ModelSpec]:
    def rich_preprocessor(feature_names: list[str]) -> ColumnTransformer:
        return ColumnTransformer(
            transformers=[
                (
                    "num",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    feature_names,
                )
            ],
            remainder="drop",
        )

    specs = [
        ModelSpec(
            name="seed_logit",
            features=SEED_FEATURES,
            pipeline=Pipeline(
                [
                    ("prep", rich_preprocessor(SEED_FEATURES)),
                    ("model", LogisticRegression(max_iter=2000, C=1.0)),
                ]
            ),
        ),
        ModelSpec(
            name="logit_rich",
            features=RICH_FEATURES,
            pipeline=Pipeline(
                [
                    ("prep", rich_preprocessor(RICH_FEATURES)),
                    ("model", LogisticRegression(max_iter=4000, C=0.5)),
                ]
            ),
        ),
        ModelSpec(
            name="rf_rich",
            features=RICH_FEATURES,
            pipeline=Pipeline(
                [
                    ("prep", ColumnTransformer(
                        transformers=[
                            ("num", SimpleImputer(strategy="median"), RICH_FEATURES)
                        ],
                        remainder="drop",
                    )),
                    (
                        "model",
                        RandomForestClassifier(
                            n_estimators=500,
                            max_depth=8,
                            min_samples_leaf=5,
                            random_state=42,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
        ),
        ModelSpec(
            name="hgb_rich",
            features=RICH_FEATURES,
            pipeline=Pipeline(
                [
                    ("prep", ColumnTransformer(
                        transformers=[
                            ("num", SimpleImputer(strategy="median"), RICH_FEATURES)
                        ],
                        remainder="drop",
                    )),
                    (
                        "model",
                        HistGradientBoostingClassifier(
                            learning_rate=0.05,
                            max_depth=5,
                            max_iter=250,
                            min_samples_leaf=10,
                            random_state=42,
                        ),
                    ),
                ]
            ),
        ),
    ]
    if XGBClassifier is not None:
        specs.append(
            ModelSpec(
                name="xgb_rich",
                features=RICH_FEATURES,
                pipeline=Pipeline(
                    [
                        ("prep", ColumnTransformer(
                            transformers=[
                                ("num", SimpleImputer(strategy="median"), RICH_FEATURES)
                            ],
                            remainder="drop",
                        )),
                        (
                            "model",
                            XGBClassifier(
                                n_estimators=500,
                                max_depth=4,
                                learning_rate=0.03,
                                subsample=0.8,
                                colsample_bytree=0.8,
                                min_child_weight=5,
                                reg_lambda=2.0,
                                eval_metric="logloss",
                                random_state=42,
                                n_jobs=4,
                            ),
                        ),
                    ]
                ),
            )
        )
    return specs


def backtest_models(df: pd.DataFrame, specs: list[ModelSpec]) -> tuple[pd.DataFrame, list[dict]]:
    seasons = sorted(s for s in df["season"].unique() if s >= 2003)
    results: list[dict] = []
    season_details: list[dict] = []

    for spec in specs:
        for test_season in seasons:
            train_mask = df["season"] < test_season
            test_mask = df["season"] == test_season
            train_df = df.loc[train_mask]
            test_df = df.loc[test_mask]
            if train_df.empty or test_df.empty:
                continue

            model = clone(spec.pipeline)
            model.fit(train_df[spec.features], train_df["label"])
            probs = model.predict_proba(test_df[spec.features])[:, 1]
            preds = (probs >= 0.5).astype(int)

            acc = accuracy_score(test_df["label"], preds)
            ll = log_loss(test_df["label"], probs, labels=[0, 1])

            results.append(
                {
                    "model": spec.name,
                    "test_season": int(test_season),
                    "accuracy": float(acc),
                    "log_loss": float(ll),
                    "samples": int(len(test_df)),
                }
            )
            season_details.append(
                {
                    "model": spec.name,
                    "season": int(test_season),
                    "accuracy": round(float(acc), 4),
                    "log_loss": round(float(ll), 4),
                    "samples": int(len(test_df)),
                }
            )

    result_df = pd.DataFrame(results)
    summary = (
        result_df.groupby("model")
        .agg(
            mean_accuracy=("accuracy", "mean"),
            std_accuracy=("accuracy", "std"),
            mean_log_loss=("log_loss", "mean"),
            std_log_loss=("log_loss", "std"),
            seasons=("test_season", "count"),
        )
        .reset_index()
        .sort_values(["mean_log_loss", "mean_accuracy"], ascending=[True, False])
    )
    return summary, season_details


def fit_best_model(df: pd.DataFrame, spec: ModelSpec) -> tuple[Pipeline, list[dict]]:
    model = clone(spec.pipeline)
    model.fit(df[spec.features], df["label"])

    feature_rows: list[dict] = []
    estimator = model.named_steps["model"]
    if hasattr(estimator, "feature_importances_"):
        importances = estimator.feature_importances_
        names = spec.features
        feature_rows = [
            {"feature": name, "importance": round(float(importance), 6)}
            for name, importance in sorted(zip(names, importances), key=lambda item: -item[1])[:20]
        ]
    elif hasattr(estimator, "coef_"):
        coef = estimator.coef_[0]
        names = spec.features
        feature_rows = [
            {"feature": name, "coefficient_abs": round(float(abs(weight)), 6), "coefficient": round(float(weight), 6)}
            for name, weight in sorted(zip(names, coef), key=lambda item: -abs(item[1]))[:20]
        ]
    return model, feature_rows


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    regular, tourney, seeds, massey = load_inputs()
    team_features = build_team_season_features(regular, seeds, massey)
    matchup_df = build_matchup_dataset(tourney, team_features)
    specs = make_model_specs()

    summary, season_details = backtest_models(matchup_df, specs)
    best_model_name = summary.iloc[0]["model"]
    best_spec = next(spec for spec in specs if spec.name == best_model_name)
    _, top_features = fit_best_model(matchup_df, best_spec)

    summary_json = {
        "training_rows": int(len(matchup_df)),
        "seasons": sorted(int(s) for s in matchup_df["season"].unique()),
        "models": summary.round(4).to_dict(orient="records"),
        "season_backtest": season_details,
        "best_model": str(best_model_name),
        "best_model_top_features": top_features,
    }

    json_path = OUTPUT_DIR / "model_comparison.json"
    csv_path = OUTPUT_DIR / "model_comparison.csv"
    json_path.write_text(json.dumps(summary_json, indent=2))
    summary.round(6).to_csv(csv_path, index=False)

    print(f"Built matchup dataset with {len(matchup_df):,} rows")
    print(summary.to_string(index=False))
    print(f"\nBest model: {best_model_name}")
    print(f"Saved JSON → {json_path}")
    print(f"Saved CSV  → {csv_path}")


if __name__ == "__main__":
    main()
