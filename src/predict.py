"""Inference and maintenance-priority helper functions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
from typing import Any

import joblib
import pandas as pd

from src.preprocessing import FEATURE_COLUMNS, normalize_bridge_dataframe


@dataclass(frozen=True)
class PredictionResult:
    """Structured prediction output for a single bridge."""

    condition_label: int
    condition_text: str
    good_probability: float
    poor_probability: float
    priority_tier: str
    recommendation: str


def load_artifacts(artifacts_dir: str | Path) -> tuple[Any, dict[str, Any]]:
    """Load the saved sklearn Pipeline and training metadata."""
    base = Path(artifacts_dir)
    model_path = base / "best_model.joblib"
    metadata_path = base / "metadata.json"
    if not model_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            f"Model artifacts not found in {base}. Run `python -m src.train` first."
        )
    model = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return model, metadata


def classify_priority(poor_probability: float, maintenance_level: str) -> tuple[str, str]:
    """Translate poor-condition probability and maintenance history into action priority."""
    if poor_probability >= 0.75:
        tier = "Critical Priority"
        if maintenance_level == "No-Maintenance":
            advice = (
                "Schedule immediate structural inspection and initiate an Annual maintenance "
                "program to mitigate deterioration risk."
            )
        else:
            advice = (
                "Schedule urgent load/structural assessment and allocate capital repair budget "
                "prior to the next inspection cycle."
            )
    elif poor_probability >= 0.45:
        tier = "Elevated Watch"
        advice = (
            "Queue detailed field inspection within the next quarter and verify preventive "
            "maintenance compliance."
        )
    else:
        tier = "Routine Monitoring"
        advice = (
            "Maintain standard inspection cadence and continue scheduled preventive upkeep."
        )
    return tier, advice


def predict_single(
    model: Any,
    age_of_bridge: float,
    traffic_volume: float,
    material_type: str,
    maintenance_level: str,
    threshold: float = 0.5,
) -> PredictionResult:
    """Run prediction for one bridge and return condition + maintenance advisory."""
    input_df = pd.DataFrame(
        [
            {
                "Age_of_Bridge": age_of_bridge,
                "Traffic_Volume": traffic_volume,
                "Material_Type": material_type,
                "Maintenance_Level": maintenance_level,
            }
        ]
    )
    normalized = normalize_bridge_dataframe(input_df, require_target=False)
    good_prob = float(model.predict_proba(normalized[FEATURE_COLUMNS])[0, 1])
    poor_prob = 1.0 - good_prob
    label = int(good_prob >= threshold)
    condition_text = "Good Condition" if label == 1 else "Poor Condition"
    tier, advice = classify_priority(
        poor_probability=poor_prob,
        maintenance_level=str(normalized["Maintenance_Level"].iloc[0]),
    )
    return PredictionResult(
        condition_label=label,
        condition_text=condition_text,
        good_probability=good_prob,
        poor_probability=poor_prob,
        priority_tier=tier,
        recommendation=advice,
    )


def predict_batch(model: Any, df: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    """Run batch predictions and rank bridges by poor-condition risk."""
    normalized = normalize_bridge_dataframe(df, require_target=False)
    good_probs = model.predict_proba(normalized[FEATURE_COLUMNS])[:, 1]
    poor_probs = 1.0 - good_probs
    labels = (good_probs >= threshold).astype(int)

    tiers_and_advice = [
        classify_priority(float(p), str(m))
        for p, m in zip(poor_probs, normalized["Maintenance_Level"])
    ]

    result = normalized.copy()
    result["Predicted_Condition"] = labels
    result["Condition_Label"] = result["Predicted_Condition"].map(
        {1: "Good Condition", 0: "Poor Condition"}
    )
    result["Good_Probability"] = good_probs.round(4)
    result["Poor_Risk_Score"] = poor_probs.round(4)
    result["Maintenance_Priority"] = [item[0] for item in tiers_and_advice]
    result["Recommended_Action"] = [item[1] for item in tiers_and_advice]
    return result.sort_values("Poor_Risk_Score", ascending=False).reset_index(drop=True)
