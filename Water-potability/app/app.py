# ============================================================
# 💧 WATER QUALITY INTELLIGENCE LAB (All-in-one Streamlit App)
# Save as: C:\Water-potability\app\app.py
# Requires: streamlit, pandas, numpy, scikit-learn, xgboost, shap, imblearn, matplotlib, seaborn, joblib
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
import warnings

# Attempt to import SHAP - if missing, show a friendly message in-app
try:
    import shap
    SHAP_AVAILABLE = True
except Exception:
    SHAP_AVAILABLE = False

# ============================================================
# ---------- USER PATHS (absolute paths you provided) -------
# ============================================================
MODEL_PATH = r"C:\Water-potability\Model\xgb_model.pkl"
DATA_PATH  = r"C:\Water-potability\Dataset\water_potability.csv"

# ============================================================
#  Page config
# ============================================================
st.set_page_config(page_title="Water Quality Intelligence Lab",
                   page_icon="💧", layout="wide")

st.title("💧 Water Quality Intelligence Lab — SDG-6")
st.markdown("Interactive tool: predict water potability, explore how features affect potability, and inspect model explanations.")

# ============================================================
#  Helper: Load files with friendly errors
# ============================================================
@st.cache_resource
def load_model(path=MODEL_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found at: {path}")
    return joblib.load(path)

@st.cache_data
def load_data(path=DATA_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at: {path}")
    df_local = pd.read_csv(path)
    return df_local

# Try/except to show clear message rather than crash
try:
    model = load_model()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()
except Exception as e:
    st.error("Failed to load model: " + str(e))
    st.stop()

try:
    df = load_data()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()
except Exception as e:
    st.error("Failed to load dataset: " + str(e))
    st.stop()

# Basic validation: ensure columns exist
expected_features = ['ph','Hardness','Solids','Chloramines','Sulfate',
                     'Conductivity','Organic_carbon','Trihalomethanes','Turbidity']
if not set(expected_features).issubset(set(df.columns)):
    st.error("Dataset does not contain the required feature columns. Check dataset file.")
    st.stop()

# ============================================================
#  Prepare scaler (we fit on full df for inference in-app)
#  NOTE: ideally you would save/load the scaler used during training.
# ============================================================
scaler = StandardScaler()
scaler.fit(df[expected_features].values)

# WHO-like guideline thresholds (approx) for overlay visuals
WHO_RANGES = {
    "ph": (6.5, 8.5),
    "Turbidity": (0, 5),
    "Trihalomethanes": (0, 80),   # µg/L guideline (typical)
    "Sulfate": (0, 400),          # mg/L (taste/health guidance)
    # others can be added; these are illustrative
}

# ============================================================
# Sidebar: Mode, info, quick stats
# ============================================================
st.sidebar.header("Controls")
mode = st.sidebar.radio("Select Mode", [
    "Predict Potability",
    "Explore Feature Impact (single)",
    "Dual-feature Heatmap",
    "Model Explainability (SHAP)"
])

st.sidebar.markdown("---")
st.sidebar.subheader("Dataset snapshot")
st.sidebar.write(f"Rows: {df.shape[0]}  •  Columns: {df.shape[1]}")
st.sidebar.write("Class balance:")
balance = df['Potability'].value_counts(normalize=True).to_dict()
st.sidebar.write(f"Unsafe (0): {balance.get(0,0):.2%}")
st.sidebar.write(f"Safe (1):   {balance.get(1,0):.2%}")

st.sidebar.markdown("---")
st.sidebar.markdown("**About**: This app predicts water potability (1 = safe, 0 = unsafe) using a trained XGBoost model. \
It also lets you explore how changing chemical values affects predicted probability of potability. Aligns with SDG-6.")

# ============================================================
# Utility functions
# ============================================================
def predict_from_df(input_df):
    """Scale features and predict with loaded model; returns (pred, prob)."""
    Xs = scaler.transform(input_df[expected_features].values)
    prob = model.predict_proba(Xs)[:, 1][0]
    pred = int(model.predict(Xs)[0])
    return pred, prob

def prob_for_feature_grid(feature, values, base_mean):
    """Return predicted probabilities for array of values for one feature (others fixed to base_mean)."""
    probs = []
    for val in values:
        tmp = base_mean.copy()
        tmp[expected_features.index(feature)] = val
        tmp_scaled = scaler.transform(tmp.reshape(1, -1))
        probs.append(model.predict_proba(tmp_scaled)[0,1])
    return np.array(probs)

# ============================================================
# MODE: Predict Potability (All-features input)
# ============================================================
if mode == "Predict Potability":
    st.header(" Predict Potability — full sample input")
    st.markdown("Enter values (or use defaults) for all chemical/physical features of a water sample:")

    # layout: 3 columns
    col1, col2, col3 = st.columns(3)
    user_vals = {}
    for i, feat in enumerate(expected_features):
        minv = float(df[feat].min())
        maxv = float(df[feat].max())
        meanv = float(df[feat].mean())
        # choose column
        col = [col1, col2, col3][i % 3]
        # create slider with sensible steps — use range to set step dynamically
        step = (maxv - minv) / 200 if (maxv - minv) > 0 else 0.01
        user_vals[feat] = col.slider(feat, minv, maxv, meanv, step=step)

    # Make DataFrame for prediction
    input_df = pd.DataFrame([user_vals], columns=expected_features)
    pred, prob = predict_from_df(input_df)

    st.markdown("---")
    # Result card
    if pred == 1:
        st.success(f" Predicted: **SAFE** — probability: {prob*100:.2f}%")
    else:
        st.error(f" Predicted: **NOT SAFE** — probability safe: {prob*100:.2f}%")

    # Show comparison bar chart: user's sample vs avg safe sample
    st.subheader("Comparison — Your sample vs avg safe-water sample")
    avg_safe = df[df['Potability'] == 1][expected_features].mean()
    comp_df = pd.DataFrame({
        'Feature': expected_features,
        'Your Sample': [user_vals[f] for f in expected_features],
        'Avg Safe': avg_safe.values
    })
    fig, ax = plt.subplots(figsize=(10,4))
    comp_df.plot(x='Feature', y=['Your Sample','Avg Safe'], kind='bar', ax=ax)
    ax.set_ylabel("Value")
    ax.set_xticklabels(expected_features, rotation=45, ha='right')
    st.pyplot(fig)

    # Also show table of user input
    st.markdown("#### Raw input values")
    st.table(input_df.T.rename(columns={0:"value"}))

# ============================================================
# MODE: Explore Feature Impact (single feature with slider)
# ============================================================
elif mode == "Explore Feature Impact (single)":
    st.header("🔬 Feature Impact Explorer (one feature at a time)")
    st.markdown("Select a feature and slide its value to see predicted potability probability while other features are held at dataset mean.")

    feature = st.selectbox("Choose feature", expected_features)
    # range for visualization
    vmin = float(df[feature].min())
    vmax = float(df[feature].max())
    values = np.linspace(vmin, vmax, 200)

    base_mean = df[expected_features].mean().values.copy()
    probs = prob_for_feature_grid(feature, values, base_mean)

    # Plot probability curve
    fig, ax = plt.subplots(figsize=(9,4))
    ax.plot(values, probs, linewidth=2)
    ax.fill_between(values, probs, alpha=0.2)
    ax.set_xlabel(feature)
    ax.set_ylabel("Predicted probability (Safe)")
    ax.set_title(f"How {feature} affects probability of potability")
    ax.grid(alpha=0.3)

    # WHO/Guideline overlay (if available)
    if feature in WHO_RANGES:
        low, high = WHO_RANGES[feature]
        ax.axvspan(low, high, color='green', alpha=0.08)
        ax.text(0.98, 0.02, f"WHO range ~{low}–{high}", transform=ax.transAxes, ha='right', va='bottom', fontsize=9)

    st.pyplot(fig)

    # Show average values for safe vs unsafe
    mean_safe = df[df['Potability'] == 1][feature].mean()
    mean_unsafe = df[df['Potability'] == 0][feature].mean()
    st.markdown(f"**Average** — safe samples: `{mean_safe:.2f}` | unsafe samples: `{mean_unsafe:.2f}`")

    # Allow the user to pick a value and show single-point probability
    chosen = st.number_input(f"Pick a {feature} value to test", vmin, vmax, float(df[feature].mean()))
    tmp = base_mean.copy()
    tmp[expected_features.index(feature)] = chosen
    tmp_scaled = scaler.transform(tmp.reshape(1, -1))
    single_prob = model.predict_proba(tmp_scaled)[0,1]
    st.markdown(f"Predicted probability of safety at {feature}={chosen:.2f}: **{single_prob*100:.2f}%**")

# ============================================================
# MODE: Dual-feature Heatmap
# ============================================================
elif mode == "Dual-feature Heatmap":
    st.header(" Dual-feature heatmap (how two features interact)")
    st.markdown("Pick two features to see how their combination affects potability probability (others fixed at mean).")

    feat_x = st.selectbox("X-axis feature", expected_features, index=0)
    feat_y = st.selectbox("Y-axis feature", expected_features, index=1)

    if feat_x == feat_y:
        st.warning("Choose two different features.")
    else:
        # grid ranges (choose 60x60 to keep compute light)
        x_vals = np.linspace(df[feat_x].min(), df[feat_x].max(), 60)
        y_vals = np.linspace(df[feat_y].min(), df[feat_y].max(), 60)
        base = df[expected_features].mean().values.copy()
        Z = np.zeros((len(y_vals), len(x_vals)))  # row=y, col=x

        # compute grid probabilities
        for i, yv in enumerate(y_vals):
            for j, xv in enumerate(x_vals):
                tmp = base.copy()
                tmp[expected_features.index(feat_x)] = xv
                tmp[expected_features.index(feat_y)] = yv
                tmp_scaled = scaler.transform(tmp.reshape(1, -1))
                Z[i, j] = model.predict_proba(tmp_scaled)[0,1]

        fig, ax = plt.subplots(figsize=(8,6))
        cf = ax.contourf(x_vals, y_vals, Z, levels=25, cmap='RdYlGn')
        fig.colorbar(cf, ax=ax, label="Probability (Safe)")
        ax.set_xlabel(feat_x)
        ax.set_ylabel(feat_y)
        ax.set_title(f"Probability of Safe Water — {feat_x} vs {feat_y}")

        # If WHO ranges exist for either axis, draw rectangles showing "safe zone" approximate intersection
        if feat_x in WHO_RANGES and feat_y in WHO_RANGES:
            lx, hx = WHO_RANGES[feat_x]
            ly, hy = WHO_RANGES[feat_y]
            ax.add_patch(plt.Rectangle((lx, ly), hx-lx, hy-ly, linewidth=1, edgecolor='blue', facecolor='none', linestyle='--'))
            ax.text(0.99, 0.01, "WHO safe intersection (approx)", transform=ax.transAxes, ha='right', va='bottom', fontsize=9, color='blue')
        st.pyplot(fig)

# ============================================================
# MODE: Model Explainability (SHAP)
# ============================================================
elif mode == "Model Explainability (SHAP)":
    st.header(" Model Explainability — SHAP")
    st.write("SHAP explains model predictions by showing feature contributions.")

    if not SHAP_AVAILABLE:
        st.error("SHAP library is not installed in your environment. Install via `pip install shap` and rerun the app to enable SHAP visualizations.")
    else:
        # Prepare a sample for SHAP (use a subset for speed)
        sample_size = min(500, df.shape[0])
        X_for_shap = df[expected_features].sample(sample_size, random_state=42)
        X_scaled_shap = scaler.transform(X_for_shap)

        # Create tree explainer (works well for XGBoost)
        try:
            explainer = shap.Explainer(model, X_scaled_shap)  # modern API
            shap_values = explainer(X_scaled_shap)
        except Exception as e:
            # fallback to TreeExplainer if needed
            try:
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X_scaled_shap)
            except Exception as e2:
                st.error("Failed to create SHAP explainer: " + str(e2))
                shap_values = None

        if shap_values is not None:
            st.subheader("Global feature importance (SHAP)")
            # summary bar
            plt.figure(figsize=(8,4))
            try:
                shap.summary_plot(shap_values, X_for_shap, plot_type="bar", show=False)
                plt.tight_layout()
                st.pyplot(plt.gcf())
                plt.clf()
            except Exception as e:
                st.error("Failed to draw SHAP summary plot: " + str(e))

            st.subheader("SHAP summary (dot) — feature impact distribution")
            try:
                shap.summary_plot(shap_values, X_for_shap, show=False)
                plt.tight_layout()
                st.pyplot(plt.gcf())
                plt.clf()
            except Exception as e:
                st.error("Failed to draw SHAP dot plot: " + str(e))

            st.subheader("Feature dependence (choose one)")
            dep_feat = st.selectbox("Choose feature for dependence plot", expected_features, index=0)
            try:
                plt.figure(figsize=(8,4))
                # shap.dependence_plot works with shap_values.values if necessary
                shap.dependence_plot(dep_feat, shap_values.values, X_for_shap, show=False)
                plt.tight_layout()
                st.pyplot(plt.gcf())
                plt.clf()
            except Exception as e:
                st.error("Failed to draw dependence plot: " + str(e))

            st.markdown("**Interpretation tips:** Red SHAP points mean that feature value is high for that sample; blue means low. Points to the right push prediction toward SAFE (1); left push toward UNSAFE (0).")

# ============================================================
# Footer / credits
# ============================================================
st.markdown("---")
st.caption("Built by Team Caffine & Code Datathon 2025 — Focus: SDG-6 Clean Water & Sanitation")
