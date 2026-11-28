import json
import os

import joblib
import pandas as pd
import streamlit as st

MODEL_DIR = "models"

st.set_page_config(page_title="Bridge Condition Predictor", page_icon="🌉", layout="centered")


@st.cache_resource
def load_meta():
    with open(os.path.join(MODEL_DIR, "model_meta.json")) as f:
        return json.load(f)


@st.cache_resource
def load_model(name):
    return joblib.load(os.path.join(MODEL_DIR, f"{name}_final_model.pkl"))


if not os.path.exists(os.path.join(MODEL_DIR, "model_meta.json")):
    st.error("No trained models found. Run `python bridge_hpt.py` first.")
    st.stop()

meta = load_meta()
label_map = {int(k): v for k, v in meta["label_map"].items()}
results = meta["results"]

st.title("🌉 Bridge Condition Predictor")
st.caption("Predict whether a bridge is in Good or Poor condition from its age, traffic, material and maintenance level.")

tab_predict, tab_compare = st.tabs(["Predict", "Model comparison"])

# ---------------------------------------------------------------- Predict
with tab_predict:
    model_names = list(results.keys())
    default_idx = model_names.index(meta["best_model"])
    model_name = st.selectbox(
        "Model", model_names, index=default_idx,
        help=f"Best model by CV accuracy: {meta['best_model']}",
    )

    col1, col2 = st.columns(2)
    with col1:
        r = meta["num_ranges"]["age_of_bridge"]
        age = st.number_input(
            "Age of bridge (years)", min_value=0.0,
            value=float(round(r["mean"], 1)), step=1.0,
            help=f"Training data range: {r['min']:.0f} – {r['max']:.0f}",
        )
        material = st.selectbox("Material type", meta["categories"]["material_type"])
    with col2:
        r = meta["num_ranges"]["traffic_volume"]
        traffic = st.number_input(
            "Traffic volume", min_value=0.0,
            value=float(round(r["mean"], 0)), step=100.0,
            help=f"Training data range: {r['min']:.0f} – {r['max']:.0f}",
        )
        maintenance = st.selectbox("Maintenance level", meta["categories"]["maintenance_level"])

    if st.button("Predict condition", type="primary", use_container_width=True):
        model = load_model(model_name)
        row = pd.DataFrame([{
            "age_of_bridge": age,
            "traffic_volume": traffic,
            "material_type": material,
            "maintenance_level": maintenance,
        }])
        pred = int(model.predict(row)[0])
        label = label_map.get(pred, str(pred))

        if pred == 1:
            st.success(f"Predicted condition: **{label}**")
        else:
            st.error(f"Predicted condition: **{label}**")

        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(row)[0]
            classes = list(model.classes_)
            st.write("Confidence")
            st.bar_chart(
                pd.DataFrame(
                    {"Probability": proba},
                    index=[label_map.get(int(c), str(c)) for c in classes],
                )
            )

        if not (meta["num_ranges"]["age_of_bridge"]["min"] <= age <= meta["num_ranges"]["age_of_bridge"]["max"]
                and meta["num_ranges"]["traffic_volume"]["min"] <= traffic <= meta["num_ranges"]["traffic_volume"]["max"]):
            st.warning("An input is outside the range seen in training data, so treat this prediction with caution.")

# ---------------------------------------------------------------- Compare
with tab_compare:
    rows = []
    for name, res in results.items():
        rows.append({
            "Model": name,
            "CV Accuracy": res["best_cv_accuracy"],
            "Train Accuracy": res["train_accuracy"],
            "Test Accuracy": res["test_accuracy"],
            "Precision": res["test_precision"],
            "Recall": res["test_recall"],
            "F1": res["test_f1"],
            "Fit Time (s)": res["fit_time"],
            "Size (KB)": res["model_size_bytes"] / 1024,
        })
    comp = pd.DataFrame(rows).set_index("Model")
    st.dataframe(comp.style.format("{:.4f}").highlight_max(
        subset=["CV Accuracy", "Test Accuracy", "F1"], color="#cfe8cf"))
    st.bar_chart(comp[["CV Accuracy", "Test Accuracy"]])

    with st.expander("Best hyperparameters"):
        for name, res in results.items():
            st.markdown(f"**{name}**")
            st.json(res["best_params"])