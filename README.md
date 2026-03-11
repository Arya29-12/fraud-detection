# 💳 Financial Fraud Detection with Machine Learning

**An end-to-end ML pipeline for high-precision fraud identification in imbalanced datasets.**



## 🚀 Overview
Financial fraud represents a "needle in a haystack" problem. In this dataset, fraudulent transactions account for only **0.17%** of the total volume. This project implements a robust pipeline using **SMOTE (Synthetic Minority Over-sampling Technique)** and ensemble methods to detect fraud while minimizing false positives.

### **Key Performance Indicators (KPIs)**
* **Best Model:** Random Forest (RF)
* **ROC-AUC:** $0.95+$
* **F1-Score:** $0.72$
* **Recall:** Optimized to capture the maximum number of fraudulent hits without overwhelming investigators.

---

## 📊 The Data Challenge
The dataset contains **22 features** (amount, payment method, merchant category, etc.) with a severe class distribution:
* **Legitimate:** 99.83%
* **Fraudulent:** 0.17%

Because accuracy is misleading in imbalanced sets (a model predicting "never fraud" would be 99.83% accurate), we prioritize **Precision-Recall curves** and the **F1-Score**.

---

## 🛠️ Project Architecture

```text
fraud-detection/
├── data/           # Raw transaction data (bs140513_032310.csv)
├── notebooks/      # EDA & Hyperparameter tuning (GridSearchCV)
├── src/            # Modular pipeline (Preprocessing, SMOTE, Training)
├── models/         # Serialized .pkl files for production
└── results/        # Performance visualizations & ROC curves
```
## The Pipeline Workflow
* **Preprocessing**: Applied StandardScaler to transaction amounts and OneHotEncoder for categorical variables.

* **Oversampling**: Leveraged SMOTE on the training set to address the severe $0.17\%$ minority class imbalance.

* **Cross-Validation**: Utilized 5-fold CV to ensure the model generalizes across different data subsets.

* **Optimization**: Conducted hyperparameter tuning via GridSearchCV to find the optimal configuration for each model.
---
## 📈 Model Comparison
| Model | Accuracy | Precision | Recall | F1 Score |
|-------|---------|----------|-------|----------|
| Logistic Regression | 0.9916 | 0.6347 | 0.7215 | 0.6753 |
| Random Forest | 0.9937 | 0.7887 | 0.6583 | 0.7176 |
| XGBoost | 0.9924 | 0.6702 | 0.7382 | 0.7026 |
---
## 💻 Usage & Deployment
```bash
git clone https://github.com/yourusername/fraud-detection.git
cd fraud-detection
```

### 1. Initialize environment
```python
python -m venv venv
venv\Scripts\activate
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```
### 2. Run the pre-trained model for transaction scoring:
```python
import joblib
import pandas as pd

# Load model and scaler
model = joblib.load("models/fraud_detection_rf_v1.pkl")
scaler = joblib.load("models/scaler.pkl")

# Predict probability
# Assuming 'new_data' is a DataFrame matching the training schema
features_scaled = scaler.transform(new_data)
prob = model.predict_proba(features_scaled)[:, 1]

print(f"Fraud Risk: {prob[0]:.2%}")
```
### 3. Execute full Pipeline to retrain the models and regenerate all result plots:
```bash
python src/model_pipeline.py
```
## 🏁 Key Features & Future Roadmap

*    **✅ Imbalance Handling**: Successful implementation of SMOTE to prevent model bias toward the majority class.
 *   **✅ Production Ready**: Decoupled training and inference scripts for easy scaling.
*    **✅ Interpretability**: Feature importance analysis included to explain model decisions.
---
## Upcoming Enhancements:
*   **SHAP Integration**: Explain why a specific transaction was flagged using SHAP values.
*   **FastAPI Wrapper**: Create a REST API for real-time fraud scoring.
*   **Anomaly Detection**: Experiment with Isolation Forests for unsupervised fraud detection.