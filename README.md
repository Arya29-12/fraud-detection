# 💳 Financial Fraud Detection with Machine Learning

**An end-to-end ML pipeline for high-precision fraud identification in imbalanced datasets.**



## 🚀 Overview
Financial fraud represents a "needle in a haystack" problem. In this dataset, fraudulent transactions account for only **0.17%** of the total volume. This project implements a robust pipeline using **SMOTE (Synthetic Minority Over-sampling Technique)** and ensemble methods to detect fraud while minimizing false positives.
The system is designed for **production-level inference**, not just model experimentation.

## ✨ Key Features

- ✅ Handles extreme class imbalance using **SMOTE**
- ✅ Ensemble-based modeling (Random Forest, XGBoost, Logistic Regression)
- ✅ Hyperparameter tuning with **GridSearchCV**
- ✅ 5-Fold Cross Validation
- ✅ Evaluation using Precision, Recall, F1-Score, ROC-AUC
- ✅ Custom probability threshold for optimized fraud detection
- ✅ Decoupled training and inference pipeline
- ✅ Real-time REST API using **FastAPI**

---

## 📊 Dataset Overview
The dataset contains **22 features** (amount, payment method, merchant category, etc.) with a severe class distribution:
* **Legitimate:** 99.83%
* **Fraudulent:** 0.17%

Because accuracy is misleading in imbalanced sets (a model predicting "never fraud" would be 99.83% accurate), we prioritize **Precision-Recall curves** and the **F1-Score**.

---

## 🛠️ Project Architecture

```text
fraud-detection/
├── app/            # FastAPI production API
├── data/           # Raw transaction data (bs140513_032310.csv)
├── notebooks/      # EDA & experimentation(GridSearchCV)
├── src/            # Preprocessing & training pipeline
├── models/         # Trained models, feature schema, threshold
└── results/        # Performance visualizations & ROC curves
```
---

## 🛠️ Methodology

### 1️⃣ Data Preprocessing
- Handling missing values
- Encoding categorical variables
- Standardization of numerical features
- Feature alignment during inference

### 2️⃣ Feature Engineering
- One-Hot Encoding
- Column consistency across training & inference
- Clean separation of pipeline components

### 3️⃣ Imbalance Handling
- Applied **SMOTE (Synthetic Minority Over-sampling Technique)**
- Oversampling performed only on training data

### 4️⃣ Model Training
- Random Forest
- Logistic Regression
- XGBoost
- 5-fold Cross Validation

### 5️⃣ Hyperparameter Optimization
- GridSearchCV for optimal configuration
- Best parameters selected based on validation performance

### 6️⃣ Evaluation Metrics
- Precision
- Recall
- F1-Score
- ROC-AUC

---

## 📈 Model Performance

| Model                | Accuracy | Precision | Recall | F1 Score |
|---------------------|----------|-----------|--------|----------|
| Logistic Regression | 0.9916   | 0.6347    | 0.7215 | 0.6753   |
| Random Forest       | 0.9937   | 0.7887    | 0.6583 | 0.7176   |
| XGBoost             | 0.9924   | 0.6702    | 0.7382 | 0.7026   |

**Best Model:** Random Forest  
**ROC-AUC:** 0.95+  

---

## 🌐 Real-Time API Deployment (FastAPI)

The trained model is deployed using a REST API for real-time fraud scoring.
### Run the API Server

```bash
uvicorn app.main:app --reload
```
The server will run at: http://127.0.0.1:8000

Swagger Documentation: http://127.0.0.1:8000/docs

---
### Prediction Endpoint

**POST /predict**

**Input format:**
```
{
  "amount": 1000.0,
  "step": 1,
  "age": "3",
  "gender": "M",
  "category": "es_travel",
  "merchant": "M1823072687"
}
```
**System Workflow:**

*   Input converted to DataFrame

*   Preprocessing applied

*   Feature columns aligned

*   Model predicts fraud probability

*   Custom threshold applied

*   Final decision returned

**Example response:**
```
{
  "probability": 0.66,
  "threshold": 0.52,
  "prediction": 1
}
```
---

## 🔄 How to Run the Project
### 1️⃣ Clone Repository
``` bash
git clone https://github.com/Arya29-12/fraud-detection.git
cd fraud-detection
```
### 2️⃣ Create Environment
``` python
python -m venv venv
venv\Scripts\activate      # Windows
source venv/bin/activate   # Mac/Linux
```
### 3️⃣ Install Dependencies
``` bash
pip install -r requirements.txt
```
### 4️⃣ Train the Model (Optional)
``` python
python src/model_pipeline.py
```
### 5️⃣ Start API Server
``` python
uvicorn app.main:app --reload
```
---
## 🧠 Production Design Decisions

The system is designed with deployment reliability, consistency, and business flexibility in mind.

### 🔹 Modular Architecture

Training, preprocessing, and deployment are separated into independent components.  
This ensures maintainability and allows model retraining without modifying the API layer.

### 🔹 Consistent Feature Handling
The exact feature schema used during training is saved and reused during inference.  
This guarantees alignment between training and production inputs and prevents feature mismatch errors.

### 🔹 Configurable Decision Threshold
Instead of relying on a fixed 0.5 cutoff, the model uses a stored probability threshold.  
This allows performance tuning based on business priorities such as maximizing fraud recall or controlling false positives without retraining.

### 🔹 RESTful API built with FastAPI
The FastAPI interface enables real-time fraud scoring using structured JSON requests.  
The deployment structure is designed to support future scaling and integration.

---
## 🚀 Future Roadmap

The system is designed to evolve into a fully explainable and scalable fraud detection platform.

### 🔹 Advanced Anomaly Detection
Integrate unsupervised methods such as Isolation Forest or Autoencoders to complement the supervised model.  
This improves detection of novel fraud patterns that may not match historical data.

### 🔹 Explainability Layer
Add SHAP-based explanations to interpret individual predictions and global feature impact.  
This enhances transparency, supports regulatory compliance, and improves trust in model decisions.

### 🔹 Monitoring and Cloud Deployment
Implement model performance monitoring and deploy the API to a cloud environment for scalable, production-level usage.