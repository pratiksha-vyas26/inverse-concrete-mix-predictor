import pandas as pd
import numpy as np
import gradio as gr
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

state = {"model": None, "encoders": {}}

def train(file):
    if file is None:
        return "⚠️ Upload an Excel file first."
    df = pd.read_excel(file.name)[INPUT_COLS + OUTPUT_COLS].copy()
    df = df.dropna(subset=INPUT_COLS + NUM_COLS)
    n = len(df)
    if n < 20:
        return f"❌ Only {n} complete rows. Need at least 20."

    enc = {}
    for col in CAT_COLS:
        le = LabelEncoder()
        df[col] = df[col].fillna("Unknown").astype(str)
        df[col] = le.fit_transform(df[col])
        enc[col] = le
    state["encoders"] = enc

    X = df[INPUT_COLS].values
    Y = df[OUTPUT_COLS].values

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    # max_depth=3 + min_child_weight=5 prevent overfitting on 175 rows
    model = MultiOutputRegressor(
        XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=3,
                     subsample=0.8, colsample_bytree=0.8,
                     min_child_weight=5, random_state=42, verbosity=0)
    )
    Y_cv = cross_val_predict(model, X, Y, cv=kf)
    model.fit(X, Y)
    state["model"] = model

    lines = [f"✅ Trained on {n} complete rows  |  5-Fold CV metrics\n"]
    lines.append(f"{'Column':<45} {'R²':>8} {'RMSE':>10}")
    lines.append("-" * 65)
    for i, col in enumerate(OUTPUT_COLS):
        r2   = r2_score(Y[:, i], Y_cv[:, i])
        rmse = np.sqrt(mean_squared_error(Y[:, i], Y_cv[:, i]))
        lines.append(f"{col:<45} {r2:>8.4f} {rmse:>10.4f}")
    return "\n".join(lines)

def predict(s7, s28):
    if state["model"] is None:
        return "⚠️ Train the model first."
    row  = np.array([[float(s7 or 0), float(s28 or 0)]])
    pred = state["model"].predict(row)[0].copy()
    for i, col in enumerate(OUTPUT_COLS):
        if col not in CAT_COLS:
            pred[i] = max(0.0, pred[i])
    lines = ["  Predicted Mix Design:\n" + "─" * 40]
    for col, val in zip(OUTPUT_COLS, pred):
        if col in CAT_COLS:
            le  = state["encoders"][col]
            idx = int(round(np.clip(val, 0, len(le.classes_) - 1)))
            lines.append(f"  {col:<45}: {le.classes_[idx]}")
        else:
            lines.append(f"  {col:<45}: {val:.3f}")
    return "\n".join(lines)

with gr.Blocks(title="Inverse XGBoost") as app:
    gr.Markdown("# 🏗️ Inverse XGBoost\n**Input:** 7d & 28d strength → **Output:** Mix design (15 columns)")
    with gr.Row():
        file_in   = gr.File(label="📂 Upload Excel (.xlsx)", file_types=[".xlsx"])
        train_btn = gr.Button("🚀 Train Model", variant="primary", scale=0)
    train_out = gr.Textbox(label="Training Results (5-Fold CV R² & RMSE)", lines=20, interactive=False)
    train_btn.click(train, inputs=file_in, outputs=train_out)
    gr.Markdown("---\n### Enter Strength to Predict Mix Design")
    with gr.Row():
        s7  = gr.Number(label="7-day Strength (MPa)")
        s28 = gr.Number(label="28-day Strength (MPa)")
    pred_btn = gr.Button("🔮 Predict Mix Design", variant="primary")
    pred_out = gr.Textbox(label="Predicted Mix Design", lines=20, interactive=False)
    pred_btn.click(predict, inputs=[s7, s28], outputs=pred_out)

app.launch()
