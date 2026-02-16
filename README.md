# 🧠 NeuroGuard: Panic Disorder Prediction System

## 📌 Project Overview
NeuroGuard is a Clinical Decision Support System designed to predict the risk of panic disorders before they happen. Unlike traditional methods that rely solely on subjective surveys (like GAD-7), NeuroGuard integrates **biological markers** (HRV, Heart Rate) with **behavioral patterns** (Sleep Deficit) to provide a more accurate, objective risk assessment.

## 🚀 Key Features
* **Hybrid Analysis:** Combines psychometric scores with physiological data.
* **Feature Engineering:** specific custom metrics like `Stress Index` (HR/HRV) and `Sleep Deficit`.
* **High Accuracy:** Built on a Random Forest architecture with ~96% accuracy.
* **Interactive Dashboard:** A Streamlit-based interface for real-time clinical use.

## 📂 File Structure
* `app.py`: The main application code (Streamlit).
* `NeuroGuard_Training.ipynb`: The model training, evaluation, and feature engineering process.
* `panic_model.pkl` & `scaler.pkl`: The trained model artifacts.
* `dataset.csv`: The dataset used for training.

## 🛠️ Installation & Setup
To run this project locally, follow these steps:

1.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

2.  **Run the Application:**
    ```bash
    streamlit run app.py
    ```

3.  **Access the Dashboard:**
    The app will open automatically in your browser at `http://localhost:8501`.

## 🧪 Model Details
* **Algorithm:** Random Forest Classifier (Selected over SVM and XGBoost for superior sensitivity).
* **Key Predictors:** Heart Rate Variability (HRV), Stress Index, and Sleep Consistency.
* **Performance:** 96% Accuracy on the test set.

---
*Submitted by [Your Team Name] for [Hackathon Name]*
