# 🏠 House Price Predictor

A End-to-End Machine Learning project focused on predicting residential property prices using Scikit-Learn. This repository details a complete data pipeline covering feature scaling, log transformations, multi-stage missing value imputation, complex categorical encoding, and Linear Regression evaluation.

---

## 📌 Project Overview

Housing datasets present multiple challenges, including high dimensionality, a mixture of ordinal and nominal features, non-normal distributions, and missing data. 

This project demonstrates a multi-step data processing pipeline built with `scikit-learn` transformers and pipelines to transform raw housing data into clean representations suitable for modeling.

### Key Highlights
* **Outlier & Skewness Treatment:** Automated detection of skewed features based on skewness/kurtosis thresholds, followed by `log1p` transformation.
* **Dual-Layer Categorical Encoding:**
  * **Ordinal Encoding:** Custom mapping for ordered features (e.g., quality ratings, land slopes).
  * **Nominal Encoding:** `OneHotEncoder` combined with a missing-value strategy.
* **Hybrid Imputation Strategy:**
  * **Low Missingness (< 5%):** Mode imputation using `SimpleImputer`.
  * **High Missingness (≥ 5%):** Distance-aware `KNNImputer` (k=5) applied post-scaling.
* **Feature Scaling:** `MinMaxScaler` normalization across transformed numerical features.

---

## 📊 Dataset Information

* **Dataset:** Ames Housing Dataset (`train.csv`)
* **Target Variable:** `SalePrice`[cite: 2]
* **Features:** 80 explanatory variables detailing house metrics, quality ratings, build years, and location metadata[cite: 2].

---

## 🛠️ Pipeline Details

1. **Train-Test Split:** `80/20` split (`random_state=2`) to prevent data leakage during feature processing[cite: 2].
2. **Feature Separation:** Distinction between continuous numerical variables, ordinal variables, and nominal categories[cite: 2].
3. **Distribution & Outlier Capping:** IQR and Z-score based clipping on skewed/normal continuous features[cite: 2].
4. **Transformations & Scaling:**
   - Log transformation (`np.log1p`) applied to left/right skewed variables[cite: 2].
   - `MinMaxScaler` applied before k-NN operations to prevent distance bias across varying scales[cite: 2].
5. **Model Training:** `LinearRegression` evaluated on transformed holdout test data[cite: 2].

---

## 📈 Baseline Results

* **RMSE (Root Mean Squared Error):** `~33,131.99`[cite: 2]
* **$R^2$ Score:** `~0.834` (83.4% variance explained)[cite: 2]

---

## 🚀 Getting Started

### Prerequisites

Ensure you have Python 3.8+ installed along with the following libraries:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn

Quickstart

1.Clone the repository:

2.Bash
git clone [https://github.com/your-username/house-price-predictor.git](https://github.com/your-username/house-price-predictor.git)

3.cd house-price-predictor

4.Place train.csv in the root folder[cite: 2].

5.Run the notebook using Jupyter:

##🔮 Future Enhancements
[ ] Wrap feature engineering steps inside a unified sklearn.pipeline.Pipeline to streamline validation.

[ ] Experiment with tree-based regressors (RandomForest, XGBoost, LightGBM).

[ ] Implement hyperparameter optimization via GridSearchCV or Optuna.

[ ] Add cross-validation metrics.