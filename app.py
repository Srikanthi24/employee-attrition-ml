import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    matthews_corrcoef,
    confusion_matrix
)

# Page title
st.title("Employee Attrition Prediction App")
st.write("Upload test dataset (CSV) to evaluate the model.")

# Load saved model and scaler
model = joblib.load("model/logistic_model.pkl")
scaler = joblib.load("model/scaler.pkl")

# File uploader
uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

if uploaded_file is not None:

    # Read uploaded data
    data = pd.read_csv(uploaded_file)

    st.write("Dataset Preview:")
    st.write(data.head())

    # Convert target column if exists
    if 'Attrition' in data.columns:
        data['Attrition'] = data['Attrition'].map({'Yes': 1, 'No': 0})

    # Drop unnecessary columns
    drop_cols = ['EmployeeNumber', 'EmployeeCount', 'StandardHours', 'Over18']
    data = data.drop(columns=[col for col in drop_cols if col in data.columns], errors='ignore')

    # Apply one-hot encoding
    data = pd.get_dummies(data, drop_first=True)


    # Load original training dataset to get correct columns
    training_data = pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")
    training_data['Attrition'] = training_data['Attrition'].map({'Yes':1, 'No':0})
    training_data = training_data.drop(columns=['EmployeeNumber','EmployeeCount','StandardHours','Over18'])
    training_data = pd.get_dummies(training_data, drop_first=True)

    training_columns = training_data.drop('Attrition', axis=1).columns

    # Separate target if present
    if 'Attrition' in data.columns:
        y_true = data['Attrition']
        X = data.drop('Attrition', axis=1)
    else:
        X = data
        y_true = None

    # Align uploaded columns with training columns
    X = X.reindex(columns=training_columns, fill_value=0)

    # Scale features
    X_scaled = scaler.transform(X)

    # Predict
    y_pred = model.predict(X_scaled)

    # Show predictions
    st.subheader("Predictions")
    st.write(y_pred)

    # If true labels exist → show metrics
    if y_true is not None:

        acc = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred)
        recall = recall_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)
        auc = roc_auc_score(y_true, y_pred)
        mcc = matthews_corrcoef(y_true, y_pred)

        st.subheader("Evaluation Metrics")
        st.write(f"Accuracy: {acc:.4f}")
        st.write(f"AUC: {auc:.4f}")
        st.write(f"Precision: {precision:.4f}")
        st.write(f"Recall: {recall:.4f}")
        st.write(f"F1 Score: {f1:.4f}")
        st.write(f"MCC: {mcc:.4f}")

        # Confusion Matrix
        st.subheader("Confusion Matrix")

        cm = confusion_matrix(y_true, y_pred)

        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

        st.pyplot(fig)
