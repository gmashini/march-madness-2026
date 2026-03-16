"""
Train XGBoost classifier on historical NCAA tournament data.
Writes: models/xgb_model.pkl
        models/model_metrics.json

HOW THIS FILE FITS IN THE PIPELINE:
  feature_engineering.py → [training_set.csv] → train_model.py → [xgb_model.pkl]

The goal is simple: look at thousands of past NCAA tournament games and teach
a computer to recognize patterns that separate winners from losers.
"""
from __future__ import annotations
import json
from pathlib import Path
import joblib          # saves/loads Python objects to disk (like a pickle file)
import numpy as np
import pandas as pd
# sklearn = "scikit-learn", the most popular Python ML library
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import log_loss, accuracy_score
from sklearn.preprocessing import StandardScaler  # scales numbers to a common range
from sklearn.pipeline import Pipeline             # chains preprocessing + model into one object
from xgboost import XGBClassifier                 # the gradient boosting model we're using

ROOT = Path(__file__).parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"

# ── FEATURES ─────────────────────────────────────────────────────────────────
# These are the "clues" we give the model to make its prediction.
# Each feature is a number describing one team relative to the other.
#
# "diff" features = Team A's value minus Team B's value.
#   e.g. seed_diff = seed_A - seed_B
#   A negative seed_diff means Team A has the better (lower) seed.
#
# We include both individual stats AND the differences because:
#   - The difference captures relative strength ("Team A scores 10 more PPG")
#   - The individual values capture absolute quality ("Team A scores 90 PPG vs 80 PPG")

FEATURE_COLS = [
    # Relative advantage features (Team A minus Team B)
    "seed_diff",          # seed difference — seeds are the committee's ranking (1=best, 16=worst)
    "win_pct_diff",       # regular season win% difference
    "ppg_diff",           # points per game difference
    "opp_ppg_diff",       # opponent points per game difference (lower = better defense)
    "point_diff_diff",    # average margin of victory difference

    # Individual team stats (not just differences)
    "seed_a",             # Team A's seed number
    "seed_b",             # Team B's seed number
    "win_pct_a",          # Team A's regular season win percentage (e.g. 0.85 = 85% wins)
    "win_pct_b",
    "ppg_a",              # Team A's average points scored per game
    "ppg_b",
    "opp_ppg_a",          # Team A's average points allowed per game (defensive measure)
    "opp_ppg_b",
    "point_diff_a",       # Team A's average margin of victory (ppg - opp_ppg)
    "point_diff_b",
]


def train(training_csv: Path) -> tuple[Pipeline, dict]:
    """
    Train the XGBoost classifier and evaluate it with cross-validation.

    Returns:
        pipeline: the trained model (can be used to predict new games)
        metrics:  accuracy, log-loss, and feature importance scores
    """
    df = pd.read_csv(training_csv)
    print(f"  Training samples: {len(df)}")

    # Only use features that actually exist in the CSV
    # (some may be missing if Kaggle data wasn't available)
    available = [c for c in FEATURE_COLS if c in df.columns]
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        print(f"  Missing features (will skip): {missing}")

    # X = the input features (a 2D matrix, one row per game)
    # y = the labels (1 = Team A won, 0 = Team A lost)
    X = df[available].fillna(0).values  # fillna(0) replaces any blanks with 0
    y = df["label"].values

    print(f"  Features: {available}")
    # The class balance should be close to 0.5 because for every real game
    # we add BOTH orientations (team_a wins AND team_b wins) to the training set.
    # This prevents the model from learning a bias toward team_a.
    print(f"  Class balance: {y.mean():.3f} (should be ~0.5)")

    # ── BUILD THE MODEL ───────────────────────────────────────────────────────
    # XGBoost (eXtreme Gradient Boosting) works by building many small decision
    # trees, each one learning from the mistakes of the previous tree.
    # Think of it as 300 experts, each specializing in correcting the errors
    # the others made.
    #
    # Key hyperparameters explained for non-ML readers:
    #   n_estimators=300    → build 300 trees in total
    #   max_depth=4         → each tree can ask at most 4 yes/no questions
    #                         (shallow trees = less overfitting)
    #   learning_rate=0.05  → each new tree only partially "fixes" the error
    #                         (small steps = more stable, less likely to overfit)
    #   subsample=0.8       → each tree only sees 80% of the training data
    #                         (randomness helps prevent overfitting)
    #   colsample_bytree=0.8 → each tree only sees 80% of the features
    #   min_child_weight=5  → a tree branch needs at least 5 samples to split
    #                         (prevents learning noise from tiny sample groups)
    #   reg_lambda=1.0      → L2 regularization — penalizes large coefficients
    #                         (another overfitting guard)
    #
    # OVERFITTING = when a model memorizes the training data instead of learning
    # generalizable patterns. Like a student who memorizes exam answers but
    # can't solve new problems.
    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        reg_lambda=1.0,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42,    # fixed seed = reproducible results every run
        n_jobs=-1,          # use all CPU cores for speed
    )

    # A Pipeline chains multiple steps together so they behave as one object.
    # Step 1: StandardScaler — rescales all features to have mean=0, std=1.
    #   Why? XGBoost doesn't strictly need scaling, but it helps convergence
    #   when features are on very different scales (seed: 1-16 vs ppg: 60-90).
    # Step 2: XGBClassifier — the actual model.
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("xgb", xgb),
    ])

    # ── CROSS-VALIDATION ──────────────────────────────────────────────────────
    # Cross-validation answers: "How well does this model generalize to NEW data?"
    #
    # The problem with just training and testing on the same data: the model
    # has already "seen" the answers, so it looks artificially good.
    #
    # 5-Fold Cross-Validation works like this:
    #   1. Split the data into 5 equal groups (folds)
    #   2. Train on folds 1-4, test on fold 5 → record accuracy
    #   3. Train on folds 1-3 + 5, test on fold 4 → record accuracy
    #   4. Repeat until every fold has been the test set once
    #   5. Average the 5 accuracy scores → this is our honest estimate
    #
    # "Stratified" means each fold has roughly the same win% ratio (50/50),
    # so no fold is accidentally all-wins or all-losses.
    print("\n  Running 5-fold cross-validation...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_results = cross_validate(
        pipeline, X, y, cv=cv,
        scoring=["accuracy", "neg_log_loss"],
        return_train_score=False,  # only score on the held-out test folds
    )

    acc = cv_results["test_accuracy"].mean()
    acc_std = cv_results["test_accuracy"].std()
    ll = -cv_results["test_neg_log_loss"].mean()   # sklearn returns negative log-loss, so negate it
    ll_std = cv_results["test_neg_log_loss"].std()

    print(f"\n  CV Accuracy:  {acc:.4f} ± {acc_std:.4f}")
    print(f"  CV Log-Loss:  {ll:.4f} ± {ll_std:.4f}")

    # ── METRICS EXPLAINED ─────────────────────────────────────────────────────
    # Accuracy: percentage of games predicted correctly (winner/loser).
    #   ~0.72-0.75 is typical for college basketball prediction models.
    #   Random guessing = 0.50. Seed-only baseline ≈ 0.68.
    #
    # Log-Loss (logarithmic loss): measures how CONFIDENT and CORRECT the
    #   probability estimates are. Lower is better.
    #   - A confident correct prediction (e.g., 90% → wins) → low log-loss
    #   - A confident wrong prediction (e.g., 90% → loses) → high log-loss
    #   - Uncertain predictions (e.g., 51% → wins) → moderate log-loss
    #   This is the better metric for bracket prediction because we care about
    #   the quality of probabilities, not just who wins/loses.

    if acc < 0.55:
        print("  ⚠ Accuracy below 0.55 — model may need more data (add Kaggle CSVs)")

    # ── FINAL MODEL FIT ───────────────────────────────────────────────────────
    # Now that we've validated the model, re-train it on ALL available data.
    # Cross-validation only told us how good the model IS — it didn't
    # actually give us the final trained model ready for predictions.
    # Training on 100% of the data gives us the strongest possible model.
    print("\n  Fitting final model on full dataset...")
    pipeline.fit(X, y)

    metrics = {
        "accuracy": round(float(acc), 4),
        "accuracy_std": round(float(acc_std), 4),
        "log_loss": round(float(ll), 4),
        "log_loss_std": round(float(ll_std), 4),
        "training_samples": len(df),
        "features": available,
        "feature_importances": {},
    }

    # ── FEATURE IMPORTANCES ───────────────────────────────────────────────────
    # After training, XGBoost tells us which features it used most heavily.
    # A higher importance score means the model relied on that feature more
    # when splitting data at decision tree nodes.
    #
    # Example interpretation: if "seed_diff" has importance 0.35 and
    # "ppg_diff" has importance 0.20, seeding is ~75% more influential
    # than scoring for the model's decisions.
    #
    # This is useful for understanding what actually matters in NCAA basketball.
    importances = pipeline.named_steps["xgb"].feature_importances_
    for feat, imp in sorted(zip(available, importances), key=lambda x: -x[1]):
        metrics["feature_importances"][feat] = round(float(imp), 4)
        print(f"    {feat:<30} {imp:.4f}")

    return pipeline, metrics


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    training_csv = PROCESSED_DIR / "training_set.csv"
    if not training_csv.exists():
        print(f"✗ Training set not found: {training_csv}")
        print("  Run: python scripts/feature_engineering.py first")
        return

    print("Training XGBoost model...")
    pipeline, metrics = train(training_csv)

    # Save the trained model to disk using joblib (Python's object serializer).
    # We save both the pipeline and the feature list so that prediction time
    # we use exactly the same features in the same order.
    model_path = MODELS_DIR / "xgb_model.pkl"
    joblib.dump({"pipeline": pipeline, "features": metrics["features"]}, model_path)

    # Save metrics separately as human-readable JSON for inspection/debugging
    metrics_path = MODELS_DIR / "model_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))

    print(f"\n✓ Model saved → {model_path}")
    print(f"✓ Metrics saved → {metrics_path}")
    print(f"\n  Final accuracy: {metrics['accuracy']:.1%}")
    print(f"  Final log-loss: {metrics['log_loss']:.4f}")


if __name__ == "__main__":
    main()
