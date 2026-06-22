import pandas as pd
import numpy as np
import gradio as gr
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score, mean_squared_error

INPUT_COLS  = ["7d", "28d"]
OUTPUT_COLS = [
    "Cement", "Type of cement", "Ash", "GGBS", "Micro ",
    "Any other additive (Mention name of additive)", "Quantity of additivie",
    "Total binder", "two mm", "One/two mm/ 10 mm", "Fine aggregate",
    "Type of fine aggregate", "Free Water", "Water /binder", "Admixture"
]
CAT_COLS = ["Type of cement", "Any other additive (Mention name of additive)", "Type of fine aggregate"]
NUM_COLS  = [c for c in OUTPUT_COLS if c not in CAT_COLS]

models   = {}
encoders = {}
trained  = {"status": False, "n_rows": 0}

def train(file):
    if file is None:
        return "⚠️ Upload an Excel file first."
    try:
        df = pd.read_excel(file.name)[INPUT_COLS + OUTPUT_COLS].copy()
    except Exception as e:
        return f"❌ Error reading file: {e}"

    # ── KEY FIX 1: Drop rows where ANY numeric output is missing ──────────────
    # Filling 493 missing rows with median was poisoning the models.
    # Only keep rows that have actual measured mix design data.
    df = df.dropna(subset=INPUT_COLS + NUM_COLS)
    n = len(df)
    if n < 20:
        return f"❌ Only {n} complete rows found. Need at least 20."

    enc = {}
    for col in CAT_COLS:
        le = LabelEncoder()
        df[col] = df[col].fillna("Unknown").astype(str)
        df[col] = le.fit_transform(df[col])
        enc[col] = le
    encoders.update(enc)

    X = df[INPUT_COLS].values
    Y = df[OUTPUT_COLS].values

    # ── KEY FIX 2: Use 5-fold CV for honest evaluation (175 rows is too few
    #    for a fixed 80/20 split — random Forest/XGBoost overfit on 140 rows)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    # ── KEY FIX 3: RF/XGB hyperparams tuned for small dataset ─────────────────
    model_defs = {
        "Linear Regression": MultiOutputRegressor(LinearRegression()),
        "Random Forest":     MultiOutputRegressor(
            RandomForestRegressor(n_estimators=300, max_depth=5,
                                  min_samples_leaf=5, random_state=42, n_jobs=-1)),
        "XGBoost":           MultiOutputRegressor(
            XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=3,
                         subsample=0.8, colsample_bytree=0.8,
                         min_child_weight=5, random_state=42, verbosity=0)),
    }

    lines = [f"✅ Trained on {n} complete rows  |  Evaluation: 5-Fold Cross-Validation\n",
             "⚠️  Note: Dataset has 695 rows but only ~175 have full mix design data.\n"]

    for name, m in model_defs.items():
        # CV predictions for honest metrics
        Y_cv = cross_val_predict(m, X, Y, cv=kf)
        # Then fit on ALL data for use in prediction
        m.fit(X, Y)
        models[name] = m

        lines.append(f"── {name} ──")
        lines.append(f"{'Column':<45} {'R²':>8} {'RMSE':>10}")
        lines.append("-" * 65)
        for i, col in enumerate(OUTPUT_COLS):
            r2   = r2_score(Y[:, i], Y_cv[:, i])
            rmse = np.sqrt(mean_squared_error(Y[:, i], Y_cv[:, i]))
            lines.append(f"{col:<45} {r2:>8.4f} {rmse:>10.4f}")
        lines.append("")

    trained["status"] = True
    trained["n_rows"]  = n
    return "\n".join(lines)

def predict(s7, s28, model_choice):
    if not trained["status"]:
        return "⚠️ Upload Excel and train models first."
    row  = np.array([[float(s7 or 0), float(s28 or 0)]])
    pred = models[model_choice].predict(row)[0].copy()

    # Clip all numeric outputs to non-negative
    for i, col in enumerate(OUTPUT_COLS):
        if col not in CAT_COLS:
            pred[i] = max(0.0, pred[i])

    lines = [f"📊 Model: {model_choice}\n", "  Predicted Mix Design:", "─" * 40]
    for col, val in zip(OUTPUT_COLS, pred):
        if col in CAT_COLS:
            le  = encoders[col]
            idx = int(round(np.clip(val, 0, len(le.classes_) - 1)))
            lines.append(f"  {col:<45}: {le.classes_[idx]}")
        else:
            lines.append(f"  {col:<45}: {val:.3f}")
    return "\n".join(lines)

# ── UI ─────────────────────────────────────────────────────────────────────────
with gr.Blocks(title="Inverse Concrete Mix Predictor") as app:
    gr.Markdown("# 🏗️ Inverse Concrete Mix Predictor\n**Input:** 7d & 28d strength → **Output:** Mix design (15 columns)")
    gr.Markdown("> **Note:** Only rows with complete mix design data are used for training. "
                "Rows containing only strength values (no mix design) are excluded.")

    with gr.Row():
        file_in   = gr.File(label="📂 Upload Excel (.xlsx)", file_types=[".xlsx"])
        train_btn = gr.Button("🚀 Train All 3 Models", variant="primary", scale=0)
    train_out = gr.Textbox(label="Training Results — 5-Fold CV R² & RMSE", lines=24, interactive=False)
    train_btn.click(train, inputs=file_in, outputs=train_out)

    gr.Markdown("---\n### Enter Strength Values to Predict Mix Design")
    with gr.Row():
        s7  = gr.Number(label="7-day Strength (MPa)")
        s28 = gr.Number(label="28-day Strength (MPa)")
    model_choice = gr.Radio(
        ["Linear Regression", "Random Forest", "XGBoost"],
        label="Select Model", value="Linear Regression"
    )
    pred_btn = gr.Button("🔮 Predict Mix Design", variant="primary")
    pred_out = gr.Textbox(label="Predicted Mix Design", lines=20, interactive=False)
    pred_btn.click(predict, inputs=[s7, s28, model_choice], outputs=pred_out)

app.launch()
