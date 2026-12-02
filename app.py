"""Streamlit Web Application for the Bridge Condition Prediction System."""

from __future__ import annotations

from pathlib import Path
import sys

import altair as alt
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from src.predict import load_artifacts, predict_batch, predict_single
from src.preprocessing import (
    FEATURE_COLUMNS,
    VALID_MAINTENANCE_LEVELS,
    VALID_MATERIALS,
    normalize_bridge_dataframe,
)
from src.train import train_and_evaluate

DATA_PATH = APP_DIR / "data" / "bridge_data.csv"
ARTIFACTS_DIR = APP_DIR / "artifacts"

st.set_page_config(
    page_title="Bridge Condition Prediction System",
    page_icon="🌉",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading trained bridge condition model...")
def get_model_and_metadata():
    model_file = ARTIFACTS_DIR / "best_model.joblib"
    meta_file = ARTIFACTS_DIR / "metadata.json"
    if not model_file.exists() or not meta_file.exists():
        train_and_evaluate(DATA_PATH, ARTIFACTS_DIR)
    return load_artifacts(ARTIFACTS_DIR)


@st.cache_data
def load_dataset() -> pd.DataFrame:
    raw = pd.read_csv(DATA_PATH)
    return normalize_bridge_dataframe(raw, require_target=True)


def render_sidebar(metadata: dict) -> float:
    st.sidebar.title("🌉 BridgeGuard ML")
    st.sidebar.caption("Infrastructure Condition & Maintenance Prioritization")
    st.sidebar.divider()

    st.sidebar.markdown("**Selected ML Model**")
    st.sidebar.info(
        f"**{metadata['best_model_name']}**\n\n"
        f"• CV ROC-AUC: `{metadata['best_model_metrics']['cv_roc_auc']:.4f}`\n"
        f"• Test ROC-AUC: `{metadata['best_model_metrics']['test_roc_auc']:.4f}`\n"
        f"• Test F1: `{metadata['best_model_metrics']['test_f1']:.4f}`"
    )

    default_thresh = float(metadata.get("recommended_threshold", 0.5))
    threshold = st.sidebar.slider(
        "Good-Condition Decision Threshold",
        min_value=0.10,
        max_value=0.90,
        value=default_thresh,
        step=0.01,
        help=(
            "Probability cutoff above which a bridge is classified as Good Condition (1). "
            "Lower values predict Good more aggressively; higher values are more conservative "
            "and flag more bridges for inspection."
        ),
    )
    st.sidebar.caption(f"CV-optimized default threshold: `{default_thresh:.2f}`")
    st.sidebar.divider()
    st.sidebar.markdown(
        "**Target Legend**\n"
        "- `1` → **Good Condition**\n"
        "- `0` → **Poor Condition**"
    )
    return threshold


def render_single_prediction_tab(model, threshold: float) -> None:
    st.subheader("Single Bridge Condition Prediction")
    st.write(
        "Enter structural and usage parameters to predict bridge condition, estimate model scores, "
        "and provide a demonstration recommendation. Academic prototype only: model scores are not actual failure probabilities."
    )

    col_form, col_result = st.columns([1.05, 1.25], gap="large")

    with col_form:
        with st.form("single_bridge_form"):
            age = st.slider("Age of Bridge (years)", min_value=1, max_value=120, value=60)
            traffic = st.number_input(
                "Traffic Volume (vehicles)",
                min_value=0,
                max_value=20000,
                value=3200,
                step=50,
            )
            material = st.selectbox("Material Type", options=list(VALID_MATERIALS), index=0)
            maintenance = st.selectbox(
                "Maintenance Level", options=list(VALID_MAINTENANCE_LEVELS), index=1
            )
            submitted = st.form_submit_button(
                "Predict Bridge Condition", type="primary", width="stretch"
            )

    result = predict_single(
        model=model,
        age_of_bridge=age,
        traffic_volume=traffic,
        material_type=material,
        maintenance_level=maintenance,
        threshold=threshold,
    )

    with col_result:
        if result.condition_label == 1:
            st.success(f"### Prediction: {result.condition_text} (1)")
        else:
            st.error(f"### Prediction: {result.condition_text} (0)")

        m1, m2, m3 = st.columns(3)
        m1.metric("Good-Condition Score", f"{result.good_probability * 100:.1f}%")
        m2.metric("Poor-Condition Score", f"{result.poor_probability * 100:.1f}%")
        m3.metric("Priority Tier", result.priority_tier)

        st.progress(
            min(max(result.good_probability, 0.0), 1.0),
            text=f"Model Confidence Score: {result.good_probability * 100:.1f}% Good",
        )
        st.info(f"**Recommended Action:** {result.recommendation}")

        if submitted:
            st.toast(f"Assessment complete: {result.condition_text}", icon="✅")

    st.divider()
    st.markdown("#### What-If Maintenance & Material Sensitivity")
    st.caption(
        "Compares how predicted condition probabilities shift for this exact age and traffic "
        "profile across all material and maintenance combinations."
    )
    scenario_rows = []
    for mat in VALID_MATERIALS:
        for maint in VALID_MAINTENANCE_LEVELS:
            res = predict_single(
                model=model,
                age_of_bridge=age,
                traffic_volume=traffic,
                material_type=mat,
                maintenance_level=maint,
                threshold=threshold,
            )
            scenario_rows.append(
                {
                    "Material_Type": mat,
                    "Maintenance_Level": maint,
                    "Predicted_Condition": res.condition_text,
                    "Good_Probability (%)": round(res.good_probability * 100, 1),
                    "Poor_Risk (%)": round(res.poor_probability * 100, 1),
                    "Priority_Tier": res.priority_tier,
                }
            )
    st.dataframe(pd.DataFrame(scenario_rows), width="stretch", hide_index=True)


def render_batch_tab(model, df_reference: pd.DataFrame, threshold: float) -> None:
    st.subheader("Batch Bridge Portfolio Scoring & Repair Prioritization")
    st.write(
        "Upload a bridge inventory CSV (`Age_of_Bridge`, `Traffic_Volume`, `Material_Type`, "
        "`Maintenance_Level`) to rank bridges by risk and export a repair-priority schedule."
    )

    sample_csv = df_reference[FEATURE_COLUMNS].head(25).to_csv(index=False).encode("utf-8")
    dl_col, up_col = st.columns([1, 2])
    with dl_col:
        st.download_button(
            "Download Sample Input CSV",
            data=sample_csv,
            file_name="sample_bridges_input.csv",
            mime="text/csv",
            width="stretch",
        )
        use_full_sample = st.checkbox(
            "Score built-in dataset sample (first 100 bridges)", value=True
        )
    with up_col:
        uploaded_file = st.file_uploader("Upload Bridge Inventory CSV", type=["csv"])

    batch_input: pd.DataFrame | None = None
    if uploaded_file is not None:
        batch_input = pd.read_csv(uploaded_file)
    elif use_full_sample:
        batch_input = df_reference[FEATURE_COLUMNS].head(100).copy()

    if batch_input is None:
        st.info("Upload a CSV file or check the sample dataset box above to run batch scoring.")
        return

    try:
        scored = predict_batch(model=model, df=batch_input, threshold=threshold)
    except ValueError as exc:
        st.error(f"Input validation error: {exc}")
        return

    k1, k2, k3, k4 = st.columns(4)
    total = len(scored)
    poor_cnt = int((scored["Predicted_Condition"] == 0).sum())
    crit_cnt = int((scored["Maintenance_Priority"] == "Critical Priority").sum())
    avg_risk = float(scored["Poor_Risk_Score"].mean()) * 100

    k1.metric("Total Bridges Scored", f"{total}")
    k2.metric("Predicted Poor Condition", f"{poor_cnt}", delta=f"{poor_cnt/total*100:.1f}%")
    k3.metric("Critical Priority Bridges", f"{crit_cnt}")
    k4.metric("Average Poor Risk Score", f"{avg_risk:.1f}%")

    priority_filter = st.multiselect(
        "Filter by Maintenance Priority",
        options=["Critical Priority", "Elevated Watch", "Routine Monitoring"],
        default=["Critical Priority", "Elevated Watch", "Routine Monitoring"],
    )
    filtered = scored[scored["Maintenance_Priority"].isin(priority_filter)]

    chart = (
        alt.Chart(filtered)
        .mark_bar()
        .encode(
            x=alt.X("Poor_Risk_Score:Q", bin=alt.Bin(maxbins=20), title="Poor Risk Score"),
            y=alt.Y("count()", title="Number of Bridges"),
            color=alt.Color(
                "Maintenance_Priority:N",
                scale=alt.Scale(
                    domain=["Critical Priority", "Elevated Watch", "Routine Monitoring"],
                    range=["#DC2626", "#D97706", "#059669"],
                ),
            ),
            tooltip=["Maintenance_Priority", "count()"],
        )
        .properties(height=260, title="Portfolio Risk Score Distribution")
    )
    st.altair_chart(chart, width="stretch")

    st.dataframe(filtered, width="stretch", hide_index=True)
    st.download_button(
        "Download Prioritized Maintenance Plan (CSV)",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="prioritized_bridge_maintenance_plan.csv",
        mime="text/csv",
        type="primary",
    )


def render_eda_tab(df: pd.DataFrame) -> None:
    st.subheader("Exploratory Data Analysis & Infrastructure Insights")

    k1, k2, k3, k4 = st.columns(4)
    good_rate = df["Bridge_Condition"].mean() * 100
    k1.metric("Total Records", f"{len(df)}")
    k2.metric("Unique Records", f"{len(df.drop_duplicates())}")
    k3.metric("Good Condition (1)", f"{int(df['Bridge_Condition'].sum())} ({good_rate:.1f}%)")
    k4.metric("Poor Condition (0)", f"{int((df['Bridge_Condition'] == 0).sum())} ({100 - good_rate:.1f}%)")

    df_plot = df.copy()
    df_plot["Condition"] = df_plot["Bridge_Condition"].map({1: "Good (1)", 0: "Poor (0)"})

    c1, c2 = st.columns(2)
    with c1:
        scatter = (
            alt.Chart(df_plot)
            .mark_circle(size=55, opacity=0.72)
            .encode(
                x=alt.X("Age_of_Bridge:Q", title="Age of Bridge (years)"),
                y=alt.Y("Traffic_Volume:Q", title="Traffic Volume"),
                color=alt.Color(
                    "Condition:N",
                    scale=alt.Scale(domain=["Poor (0)", "Good (1)"], range=["#DC2626", "#059669"]),
                ),
                tooltip=["Age_of_Bridge", "Traffic_Volume", "Material_Type", "Maintenance_Level", "Condition"],
            )
            .properties(height=340, title="Age vs. Traffic Volume by Bridge Condition")
            .interactive()
        )
        st.altair_chart(scatter, width="stretch")

    with c2:
        grouped = (
            df_plot.groupby(["Maintenance_Level", "Material_Type"])["Bridge_Condition"]
            .mean()
            .reset_index()
        )
        grouped["Good_Rate_Pct"] = (grouped["Bridge_Condition"] * 100).round(1)
        bar = (
            alt.Chart(grouped)
            .mark_bar()
            .encode(
                x=alt.X("Maintenance_Level:N", title="Maintenance Level"),
                y=alt.Y("Good_Rate_Pct:Q", title="Good Condition Rate (%)"),
                color=alt.Color("Material_Type:N", scale=alt.Scale(range=["#0F4C81", "#38BDF8"])),
                xOffset="Material_Type:N",
                tooltip=["Maintenance_Level", "Material_Type", "Good_Rate_Pct"],
            )
            .properties(height=340, title="Good Condition Rate by Maintenance & Material")
        )
        st.altair_chart(bar, width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        age_hist = (
            alt.Chart(df_plot)
            .mark_bar(opacity=0.7)
            .encode(
                x=alt.X("Age_of_Bridge:Q", bin=alt.Bin(maxbins=20), title="Age of Bridge (years)"),
                y=alt.Y("count()", stack=None, title="Bridge Count"),
                color=alt.Color(
                    "Condition:N",
                    scale=alt.Scale(domain=["Poor (0)", "Good (1)"], range=["#DC2626", "#059669"]),
                ),
            )
            .properties(height=280, title="Age Distribution by Bridge Condition")
        )
        st.altair_chart(age_hist, width="stretch")

    with c4:
        traffic_hist = (
            alt.Chart(df_plot)
            .mark_bar(opacity=0.7)
            .encode(
                x=alt.X("Traffic_Volume:Q", bin=alt.Bin(maxbins=20), title="Traffic Volume"),
                y=alt.Y("count()", stack=None, title="Bridge Count"),
                color=alt.Color(
                    "Condition:N",
                    scale=alt.Scale(domain=["Poor (0)", "Good (1)"], range=["#DC2626", "#059669"]),
                ),
            )
            .properties(height=280, title="Traffic Volume Distribution by Bridge Condition")
        )
        st.altair_chart(traffic_hist, width="stretch")

    st.info(
        "**Key Data Observations:**\n"
        "1. **Class Imbalance:** Only **14.0%** (101 / 720) of records are labeled `Good (1)` while **86.0%** (619 / 720) are `Poor (0)`.\n"
        "2. **Spelling Normalization:** The raw CSV contains `No-Maintainance`, which the pipeline automatically normalizes to `No-Maintenance`.\n"
        "3. **Feature Regime:** In this dataset, all `Good (1)` bridges occur at `Age_of_Bridge >= 51` and `Traffic_Volume >= 2039`."
    )


def render_model_performance_tab(metadata: dict) -> None:
    st.subheader("Model Benchmarking, Calibration & Explainability")

    best = metadata["best_model_metrics"]
    dedup = metadata["deduplicated_cv_metrics"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Best Model", metadata["best_model_name"].split(" (")[0])
    m2.metric("5-Fold CV ROC-AUC", f"{best['cv_roc_auc']:.4f}")
    m3.metric("Holdout Test ROC-AUC", f"{best['test_roc_auc']:.4f}")
    m4.metric("Holdout Test F1", f"{best['test_f1']:.4f}")

    st.markdown("#### Classifier Comparison (5-Fold Stratified CV + 20% Holdout Test)")
    comp_df = pd.DataFrame(metadata["model_comparison"]).drop(columns=["confusion_matrix"])
    st.dataframe(comp_df, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        cm = best["confusion_matrix"]
        cm_rows = [
            {"Actual": "Poor (0)", "Predicted": "Poor (0)", "Count": cm[0][0]},
            {"Actual": "Poor (0)", "Predicted": "Good (1)", "Count": cm[0][1]},
            {"Actual": "Good (1)", "Predicted": "Poor (0)", "Count": cm[1][0]},
            {"Actual": "Good (1)", "Predicted": "Good (1)", "Count": cm[1][1]},
        ]
        cm_df = pd.DataFrame(cm_rows)
        heatmap = (
            alt.Chart(cm_df)
            .mark_rect()
            .encode(
                x=alt.X("Predicted:N", title="Predicted Condition"),
                y=alt.Y("Actual:N", title="Actual Condition"),
                color=alt.Color("Count:Q", scale=alt.Scale(scheme="blues")),
                tooltip=["Actual", "Predicted", "Count"],
            )
        )
        text = heatmap.mark_text(fontSize=18, fontWeight="bold").encode(
            text="Count:Q",
            color=alt.condition(alt.datum.Count > max(cm[0][0], 1) / 2, alt.value("white"), alt.value("#1E293B")),
        )
        st.altair_chart(
            (heatmap + text).properties(height=300, title=f"Holdout Confusion Matrix (Threshold = {best['optimal_threshold']})"),
            width="stretch",
        )

    with c2:
        fi_df = pd.DataFrame(metadata["feature_importance"])
        fi_chart = (
            alt.Chart(fi_df)
            .mark_bar(color="#0F4C81")
            .encode(
                x=alt.X("importance_mean:Q", title="Permutation Importance (ROC-AUC drop)"),
                y=alt.Y("feature:N", sort="-x", title="Input Feature"),
                tooltip=["feature", "importance_mean", "importance_std"],
            )
            .properties(height=300, title="Holdout Permutation Feature Importance")
        )
        st.altair_chart(fi_chart, width="stretch")

    st.info(
        f"**Deduplicated Validation Check ({dedup['rows']} unique rows):** "
        f"5-Fold CV ROC-AUC = `{dedup['cv_roc_auc']:.4f}`, PR-AUC = `{dedup['cv_pr_auc']:.4f}`, "
        f"F1 = `{dedup['cv_f1']:.4f}`, Accuracy = `{dedup['cv_accuracy']:.4f}`."
    )


def main() -> None:
    model, metadata = get_model_and_metadata()
    df = load_dataset()
    threshold = render_sidebar(metadata)

    st.title("🌉 Bridge Condition Prediction System")
    st.caption(
        "Predict structural bridge condition (`Good` vs `Poor`), prioritize critical inspections, "
        "and optimize civil infrastructure repair budgets."
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🔍 Single Bridge Prediction",
            "📋 Batch Portfolio Scoring",
            "📊 Exploratory Data Analysis",
            "📈 Model Performance",
        ]
    )

    with tab1:
        render_single_prediction_tab(model, threshold)
    with tab2:
        render_batch_tab(model, df, threshold)
    with tab3:
        render_eda_tab(df)
    with tab4:
        render_model_performance_tab(metadata)


if __name__ == "__main__":
    main()
