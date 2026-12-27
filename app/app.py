import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import shap
from tensorflow import keras
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
MODELS, RESULTS = ROOT / "models", ROOT / "results"

st.set_page_config(page_title="Airline Satisfaction AI", page_icon="✈️", layout="wide")

@st.cache_resource
def load_all():
    fnn = keras.models.load_model(MODELS / "fnn_model.keras")
    xgb = XGBClassifier()
    xgb.load_model(MODELS / "xgb_model.json")
    scaler = joblib.load(MODELS / "scaler.pkl")
    cols = json.load(open(MODELS / "feature_columns.json"))
    meta = json.load(open(MODELS / "meta.json"))
    explainer = shap.TreeExplainer(xgb)
    return fnn, xgb, scaler, cols, meta, explainer

fnn, xgb, scaler, cols, meta, explainer = load_all()

st.title("✈️ Airline Passenger Satisfaction Prediction")
st.caption("Feedforward Neural Network vs XGBoost, dengan penjelasan SHAP")

tab1, tab2, tab3 = st.tabs(["🔮 Prediksi", "📊 Perbandingan Model", "ℹ️ Tentang"])

with tab1:
    with st.form("input_form"):
        inputs = {}
        c = st.columns(3)
        i = 0
        for col, options in meta["cat"].items():
            inputs[col] = c[i % 3].selectbox(col.replace("_", " ").title(), options)
            i += 1
        for col, s in meta["num"].items():
            label = col.replace("_", " ").title()
            if s["min"] >= 0 and s["max"] <= 5:      # rating layanan (0 = tidak berlaku)
                inputs[col] = c[i % 3].slider(label, 0, 5, int(s["median"]))
            else:
                inputs[col] = c[i % 3].number_input(
                    label, float(s["min"]), float(s["max"]), float(s["median"]))
            i += 1
        submit = st.form_submit_button("Prediksi", use_container_width=True)

    if submit:
        row = pd.get_dummies(pd.DataFrame([inputs]))
        row = row.reindex(columns=cols, fill_value=0).astype(float)

        p_fnn = float(fnn.predict(scaler.transform(row), verbose=0)[0][0])
        p_xgb = float(xgb.predict_proba(row)[0][1])

        m1, m2 = st.columns(2)
        for box, name, p in [(m1, "FNN", p_fnn), (m2, "XGBoost", p_xgb)]:
            label = "Puas ✅" if p >= 0.5 else "Netral / Tidak Puas ⚠️"
            box.metric(f"{name}: {label}", f"{p*100:.1f}%", help="Probabilitas puas")
            box.progress(min(max(p, 0.0), 1.0))

        st.subheader("Kenapa prediksinya begini? (SHAP, model XGBoost)")
        sv = explainer(row)
        shap.plots.waterfall(sv[0], max_display=10, show=False)
        st.pyplot(plt.gcf(), clear_figure=True)

with tab2:
    if (RESULTS / "metrics.csv").exists():
        st.dataframe(pd.read_csv(RESULTS / "metrics.csv"), use_container_width=True)
    g = st.columns(2)
    for k, name in enumerate(["confusion_matrix.png", "shap_summary.png",
                              "fnn_loss.png"]):
        if (RESULTS / name).exists():
            g[k % 2].image(str(RESULTS / name), use_container_width=True)

with tab3:
    st.write("Dataset: Airline Passenger Satisfaction (Kaggle). "
             "Rating layanan 0 berarti 'tidak berlaku', bukan rating terendah.")