# 🚀 DeepCSAT: E-Commerce Customer Satisfaction Score Prediction

---

## 📌 Project Overview

This project aims to develop a **deep learning model** to accurately predict Customer Satisfaction (CSAT) scores based on customer interactions and feedback in the e-commerce domain. The goal is to help businesses proactively monitor and improve customer satisfaction in real-time.

---

## 🎯 Features

- Comprehensive data preprocessing and feature engineering
- Model development using Artificial Neural Networks and ensemble methods
- Extensive evaluation using classification and regression metrics
- Model explainability through SHAP values
- Real-time prediction interface using Streamlit deployment

---

## 📂 Dataset

Contains e-commerce customer interaction data from "Shopzilla" platform, including:

- Customer service channels, issue categories, agent shifts
- Customer feedback and interaction timestamps
- Item prices and product categories
- CSAT scores as target variable

---

## ⚙️ Installation

`git clone https://github.com/yourusername/DeepCSAT.git`

`cd DeepCSAT`

---

## 📈 Usage

Run Streamlit UI for interactive prediction:

`streamlit run deep_CSAT_app.py`

---

## 🛠️ Deployment

- The model is serialized using `joblib`.
- Streamlit serves as the front end to take user inputs, preprocess with OneHotEncoder and StandardScaler (on-the-fly), and predict CSAT category.
- No need to load transformers separately — preprocessing happens within the app directly.

---

## 📊 Model Evaluation

- Evaluation metrics include **F1-score (macro & weighted), Precision, Recall, Accuracy, RMSE, MAE, and R²**.
- Selected **XGBoost** model for deployment due to balanced performance and explainability.
- Model interpretability implemented via **SHAP values**, highlighting key drivers of customer satisfaction.

---

## 🎯 Conclusion

✅ The project successfully developed a deep learning-based model to predict customer satisfaction (CSAT) scores in the e-commerce sector.

✅ Careful selection of evaluation metrics—such as macro and weighted F1 scores, precision, recall, and regression measures (RMSE, MAE, \(R^2\))—ensured that the model performance was aligned with positive business impact, balancing overall accuracy and critical minority class detection.

✅ XGBoost was chosen as the final model for its robustness, scalability, superior predictive performance, and compatibility with interpretability via SHAP values, which allowed clear insights into feature importance and decision-making transparency.

✅ Deployment using Streamlit provided an accessible interface for real-time predictions, seamlessly integrating on-the-fly preprocessing (one-hot encoding, scaling) without needing to load explicit pre-fitted transformers.

🔍 The use of explainability tools empowered business users to trust and act on model outputs, facilitating data-driven customer service improvement strategies.

📈 Overall, this end-to-end pipeline from data preparation, modeling, evaluation, explanation, to deployment offers a powerful solution to enhance customer satisfaction monitoring and proactive service enhancement.

---

Thank you for exploring this project! 🚀

