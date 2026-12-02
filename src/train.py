"""Training, cross-validation, model selection, and artifact generation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    build_preprocessor,
    normalize_bridge_dataframe,
)


def get_candidate_models(random_state: int = 42) -> dict[str, Any]:
    """Return candidate binary classification estimators for comparison."""
    return {
        "Logistic Regression (Balanced)": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=random_state
        ),
        "Decision Tree (Balanced)": DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=5, class_weight="balanced", random_state=random_state
        ),
        "Random Forest (Balanced)": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            random_state=random_state,
        ),
        "Extra Trees (Balanced)": ExtraTreesClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=random_state,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=3, random_state=random_state
        ),
        "HistGradientBoosting (Balanced)": HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_depth=5,
            class_weight="balanced",
            random_state=random_state,
        ),
    }


def find_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    """Find probability threshold maximizing macro F1 score on out-of-fold predictions."""
    best_thresh = 0.5
    best_f1 = -1.0
    for thresh in np.linspace(0.20, 0.80, 61):
        preds = (y_prob >= thresh).astype(int)
        score = float(f1_score(y_true, preds, average='macro', zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_thresh = float(round(thresh, 2))
    return best_thresh, best_f1


def compute_eda_summary(raw_df: pd.DataFrame, clean_df: pd.DataFrame) -> dict[str, Any]:
    """Compute dataset statistics and segment condition rates for reporting."""
    dedup_df = clean_df.drop_duplicates()

    def _segment_rate(frame: pd.DataFrame, col: str) -> list[dict[str, Any]]:
        grouped = (
            frame.groupby(col)[TARGET_COLUMN]
            .agg(total="count", good_count="sum", good_rate="mean")
            .reset_index()
        )
        grouped["poor_count"] = grouped["total"] - grouped["good_count"]
        grouped["good_rate"] = grouped["good_rate"].round(4)
        return grouped.to_dict(orient="records")

    age_bins = pd.cut(
        clean_df["Age_of_Bridge"],
        bins=[0, 25, 50, 75, 100],
        labels=["0-25 yrs", "26-50 yrs", "51-75 yrs", "76-100 yrs"],
        include_lowest=True,
    )
    traffic_bins = pd.cut(
        clean_df["Traffic_Volume"],
        bins=[0, 1500, 3000, 5000],
        labels=["Low (<=1500)", "Medium (1501-3000)", "High (>3000)"],
        include_lowest=True,
    )

    temp = clean_df.copy()
    temp["Age_Band"] = age_bins.astype(str)
    temp["Traffic_Band"] = traffic_bins.astype(str)

    return {
        "row_count": int(len(clean_df)),
        "duplicate_rows": int(raw_df.duplicated().sum()),
        "deduplicated_rows": int(len(dedup_df)),
        "missing_values": {col: int(clean_df[col].isna().sum()) for col in clean_df.columns},
        "target_distribution": {
            "poor_0": int((clean_df[TARGET_COLUMN] == 0).sum()),
            "good_1": int((clean_df[TARGET_COLUMN] == 1).sum()),
            "good_rate": round(float(clean_df[TARGET_COLUMN].mean()), 4),
        },
        "dedup_target_distribution": {
            "poor_0": int((dedup_df[TARGET_COLUMN] == 0).sum()),
            "good_1": int((dedup_df[TARGET_COLUMN] == 1).sum()),
            "good_rate": round(float(dedup_df[TARGET_COLUMN].mean()), 4),
        },
        "numeric_summary": {
            col: {
                "min": float(clean_df[col].min()),
                "mean": round(float(clean_df[col].mean()), 2),
                "median": float(clean_df[col].median()),
                "max": float(clean_df[col].max()),
                "std": round(float(clean_df[col].std()), 2),
            }
            for col in ("Age_of_Bridge", "Traffic_Volume")
        },
        "by_material": _segment_rate(clean_df, "Material_Type"),
        "by_maintenance": _segment_rate(clean_df, "Maintenance_Level"),
        "by_age_band": _segment_rate(temp, "Age_Band"),
        "by_traffic_band": _segment_rate(temp, "Traffic_Band"),
    }


def train_and_evaluate(
    data_path: str | Path,
    artifacts_dir: str | Path,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train all candidate models, evaluate with CV & holdout, and save artifacts."""
    data_file = Path(data_path)
    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(data_file)
    clean_df = normalize_bridge_dataframe(raw_df, require_target=True)

    eda_summary = compute_eda_summary(raw_df, clean_df)
    (out_dir / "eda_summary.json").write_text(
        json.dumps(eda_summary, indent=2), encoding="utf-8"
    )

    model_df = clean_df.drop_duplicates().reset_index(drop=True)
    X = model_df[FEATURE_COLUMNS]
    y = model_df[TARGET_COLUMN].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=random_state
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    scoring = {
        "accuracy": "accuracy",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
    }

    candidates = get_candidate_models(random_state=random_state)
    comparison_rows: list[dict[str, Any]] = []
    trained_pipelines: dict[str, Pipeline] = {}

    for name, estimator in candidates.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )
        cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
        oof_probs = cross_val_predict(
            pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1
        )[:, 1]
        opt_thresh, opt_cv_f1 = find_optimal_threshold(y_train, oof_probs)

        pipe.fit(X_train, y_train)
        test_probs = pipe.predict_proba(X_test)[:, 1]
        test_preds_default = (test_probs >= 0.5).astype(int)
        test_preds_opt = (test_probs >= opt_thresh).astype(int)

        comparison_rows.append(
            {
                "model": name,
                "cv_roc_auc": round(float(np.mean(cv_res["test_roc_auc"])), 4),
                "cv_pr_auc": round(float(np.mean(cv_res["test_pr_auc"])), 4),
                "cv_f1": round(float(np.mean(cv_res["test_f1"])), 4),
                "cv_accuracy": round(float(np.mean(cv_res["test_accuracy"])), 4),
                "optimal_threshold": opt_thresh,
                "cv_opt_f1": round(opt_cv_f1, 4),
                "test_accuracy": round(float(accuracy_score(y_test, test_preds_opt)), 4),
                "test_precision": round(
                    float(precision_score(y_test, test_preds_opt, zero_division=0)), 4
                ),
                "test_recall": round(
                    float(recall_score(y_test, test_preds_opt, zero_division=0)), 4
                ),
                "test_f1": round(float(f1_score(y_test, test_preds_opt, zero_division=0)), 4),
                "test_f1_default_05": round(
                    float(f1_score(y_test, test_preds_default, zero_division=0)), 4
                ),
                "test_roc_auc": round(float(roc_auc_score(y_test, test_probs)), 4),
                "test_pr_auc": round(float(average_precision_score(y_test, test_probs)), 4),
                "confusion_matrix": confusion_matrix(y_test, test_preds_opt).tolist(),
            }
        )
        trained_pipelines[name] = pipe

    comparison_rows.sort(
        key=lambda row: (row["cv_opt_f1"], row["cv_roc_auc"], row["cv_pr_auc"]),
        reverse=True,
    )
    best_summary = comparison_rows[0]
    best_model_name = best_summary["model"]
    best_holdout_pipe = trained_pipelines[best_model_name]

    # Permutation feature importance on raw input columns using the holdout test set
    perm = permutation_importance(
        best_holdout_pipe,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=20,
        random_state=random_state,
    )
    feature_importance = sorted(
        [
            {
                "feature": col,
                "importance_mean": round(float(mean), 4),
                "importance_std": round(float(std), 4),
            }
            for col, mean, std in zip(
                FEATURE_COLUMNS, perm.importances_mean, perm.importances_std
            )
        ],
        key=lambda item: item["importance_mean"],
        reverse=True,
    )

    # Evaluate winning architecture on deduplicated dataset via 5-fold Stratified CV
    dedup_df = clean_df.drop_duplicates().reset_index(drop=True)
    dedup_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", get_candidate_models(random_state=random_state)[best_model_name]),
        ]
    )
    dedup_cv = cross_validate(
        dedup_pipe,
        dedup_df[FEATURE_COLUMNS],
        dedup_df[TARGET_COLUMN].to_numpy(),
        cv=cv,
        scoring=scoring,
        n_jobs=1,
    )

    # Refit winning pipeline on full dataset for deployment
    final_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", get_candidate_models(random_state=random_state)[best_model_name]),
        ]
    )
    final_pipe.fit(X, y)
    joblib.dump(final_pipe, out_dir / "best_model.joblib")

    metadata = {
        "best_model_name": best_model_name,
        "recommended_threshold": best_summary["optimal_threshold"],
        "selection_metric": "5-Fold Stratified CV Optimal Macro F1 (with CV ROC-AUC tie-breaker)",
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "full_dataset_size": int(len(X)),
        "best_model_metrics": best_summary,
        "deduplicated_cv_metrics": {
            "rows": int(len(dedup_df)),
            "cv_roc_auc": round(float(np.mean(dedup_cv["test_roc_auc"])), 4),
            "cv_pr_auc": round(float(np.mean(dedup_cv["test_pr_auc"])), 4),
            "cv_f1": round(float(np.mean(dedup_cv["test_f1"])), 4),
            "cv_accuracy": round(float(np.mean(dedup_cv["test_accuracy"])), 4),
        },
        "feature_importance": feature_importance,
        "model_comparison": comparison_rows,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Bridge Condition Prediction models.")
    parser.add_argument(
        "--data",
        default="data/bridge_data.csv",
        help="Path to the bridge dataset CSV file.",
    )
    parser.add_argument(
        "--artifacts",
        default="artifacts",
        help="Directory to write trained model and metadata artifacts.",
    )
    args = parser.parse_args()

    metadata = train_and_evaluate(args.data, args.artifacts)
    print(f"Best model: {metadata['best_model_name']}")
    print(f"Recommended threshold: {metadata['recommended_threshold']}")
    print("Model comparison:")
    for row in metadata["model_comparison"]:
        print(
            f"  - {row['model']}: CV ROC-AUC={row['cv_roc_auc']}, "
            f"CV PR-AUC={row['cv_pr_auc']}, Test F1={row['test_f1']}, "
            f"Test Acc={row['test_accuracy']}"
        )


if __name__ == "__main__":
    main()
