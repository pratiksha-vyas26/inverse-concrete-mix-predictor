# 🏗️ Inverse Concrete Mix Predictor

An enterprise-grade machine learning pipeline that reverse-engineers traditional material design loops by maps structural concrete performance metrics directly back to physical mix compositions.

## 📊 Engineering & Machine Learning Overview
Traditional materials engineering relies on slow, iterative, physical tests to hit target compressive strengths (7-day and 28-day). This system uses multiple regression paradigms to solve the **Inverse Problem**: inputting desired strength boundaries to simultaneously predict a complex 15-column mix design matrix (including binders, aggregates, water-to-binder ratios, and chemical admixtures).

### Key Architectural Highlights:
* **Overfitting Safeguards:** Given smaller dataset characteristics, using a fixed train/test split would poison model reliability. This pipeline enforces a strict **5-Fold Cross-Validation (`KFold`)** architecture to guarantee honest evaluation and generalization capabilities.
* **Hyperparameter Tuning:** Models are explicitly optimized to suppress variance:
  * `RandomForestRegressor`: Tuned with `max_depth=5` and `min_samples_leaf=5` to prevent deep branch overfitting.
  * `XGBRegressor`: Optimized with a conservative learning rate (`0.05`), small tree depth (`max_depth=3`), and data subsampling (`0.8`) to handle high-dimensional multi-output targets gracefully.
* **Physical Boundary Enforcement:** Implements input validation and analytical clipping (`max(0.0, prediction)`) ensuring the system outputs physically possible chemical material weights instead of arbitrary negative anomalies.

## 🛠️ Tech Stack & Dependencies
* **Core Languages & Libraries:** Python, Pandas, NumPy
* **Machine Learning Frameworks:** Scikit-Learn (`LinearRegression`, `RandomForestRegressor`), XGBoost (`XGBRegressor`)
* **Multi-Output Strategy:** Scikit-Learn's `MultiOutputRegressor` meta-estimator wrapper
* **Interface:** Gradio (Session-safe reactive UI dashboard)

## 🖥️ How To Run Locally

1. **Clone the repository:**
```bash
   git clone [https://github.com/pratiksha-vyas26/inverse-concrete-mix-predictor.git](https://github.com/pratiksha-vyas26/inverse-concrete-mix-predictor.git)
   cd inverse-concrete-mix-predictor