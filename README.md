# Financial Fraud Detection using Machine Learning

This project builds a machine learning pipeline to detect fraudulent financial transactions.

The dataset is highly imbalanced, so techniques like SMOTE are used to balance the data before training models.

Three models are evaluated:

- Logistic Regression
- Random Forest
- XGBoost

Performance is compared using Precision, Recall, F1-score, and ROC-AUC.

## Project Structure

fraud-detection/
│
├── data/
│   └── bs140513_032310.csv
│
├── notebooks/
│   └── fraud_detection.ipynb
│
├── src/
│   └── model_pipeline.py
│
├── results/
│   └── roc_curve.png
│
├── requirements.txt
└── README.md

## Project Structure

fraud-detection/
│
├── data/
│   └── bs140513_032310.csv
│
├── notebooks/
│   └── fraud_detection.ipynb
│
├── src/
│   └── model_pipeline.py
│
├── results/
│   └── roc_curve.png
│
├── requirements.txt
└── README.md

## Dataset

The dataset contains financial transaction records with a binary fraud label.

Class imbalance is significant, with fraudulent transactions representing a very small portion of the data.

To address this imbalance, SMOTE from the imbalanced-learn library is applied to the training set.

## Machine Learning Pipeline

1. Data loading and preprocessing
2. Train-test split
3. Handling class imbalance using SMOTE
4. Model training
5. Model evaluation
6. ROC curve comparison

## Model Performance

| Model | Accuracy | Precision | Recall | F1 Score |
|------|------|------|------|------|
| Logistic Regression | 0.9916 | 0.6347 | 0.7215 | 0.6753 |
| Random Forest | 0.9937 | 0.7887 | 0.6583 | 0.7176 |
| XGBoost | 0.9924 | 0.6702 | 0.7382 | 0.7026 |

ROC curve comparison is shown below.

![ROC Curve](results/roc_curve.png)

## Installation

Clone the repository:

git clone https://github.com/yourusername/fraud-detection.git

Install dependencies:

pip install -r requirements.txt

## Installation

Clone the repository:

git clone https://github.com/yourusername/fraud-detection.git

Create and Activate a Virtual Environment (Recommended):

Windows: python -m venv venv
         venv\Scripts\Activate
Linux:  python3 -m venv venv
        source venv/bin/activate
        
Install dependencies:

pip install -r requirements.txt

## Usage

Run the notebook:

jupyter notebook notebooks/fraud_detection.ipynb

Load Pre-trained Models(Pickle):

import joblib

# Load Random Forest
rf_model = joblib.load("models/fraud_detection_rf_v1.pkl")

# Load XGBoost
xgb_model = joblib.load("models/fraud_detection_xgb_v1.pkl")

# Predict on new data
y_pred_rf = rf_model.predict(X_new)      # X_new must be preprocessed the same way
y_pred_xgb = xgb_model.predict(X_new)

## Key Techniques

- Class imbalance handling using SMOTE
- Ensemble learning using Random Forest and XGBoost
- Model comparison using ROC-AUC
- Saving models with Pickle for inference without retraining