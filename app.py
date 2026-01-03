# ============================================================
# STREAMLIT APP: EARNINGS MANIPULATION DETECTION
# Models: Random Forest, XGBoost, Naive Bayes
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score,
    f1_score, roc_auc_score
)

from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier

# ------------------------------------------------------------
# PAGE CONFIG
# ------------------------------------------------------------
st.set_page_config(page_title="Earnings Manipulation Detection", layout="wide")

st.title("📊 Earnings Manipulation Detection – Machine Learning Models")
st.write("Models: Random Forest, XGBoost, Naive Bayes")

# ------------------------------------------------------------
# DATA LOADING
# ------------------------------------------------------------
st.sidebar.header("📂 Data Input")

train_file = st.sidebar.file_uploader("Upload Training Data", type=["xlsx"])
val_file   = st.sidebar.file_uploader("Upload Validation Data", type=["xlsx"])

if train_file and val_file:

    train_df = pd.read_excel(train_file)
    val_df   = pd.read_excel(val_file)

    # Clean column names
    train_df.columns = train_df.columns.str.strip()
    val_df.columns   = val_df.columns.str.strip()

    # Detect target column
    possible_targets = ["Manipulator", "Manipulater"]

    train_target = next(col for col in train_df.columns if col in possible_targets)
    val_target   = next(col for col in val_df.columns if col in possible_targets)

    # Encode Yes / No
    target_map = {"Yes": 1, "No": 0}
    train_df[train_target] = train_df[train_target].map(target_map)
    val_df[val_target]     = val_df[val_target].map(target_map)

    features = ["DSRI", "GMI", "AQI", "SGI", "DEPI", "SGAI", "ACCR", "LEVI"]

    X = train_df[features]
    y = train_df[train_target]

    X_val = val_df[features]
    y_val = val_df[val_target]

    # --------------------------------------------------------
    # TRAIN-TEST SPLIT
    # --------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # --------------------------------------------------------
    # SCALING (For Naive Bayes & XGBoost stability)
    # --------------------------------------------------------
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)
    X_val_s   = scaler.transform(X_val)

    # --------------------------------------------------------
    # METRIC FUNCTION
    # --------------------------------------------------------
    def metrics(y_true, y_pred, y_prob):
        cm = confusion_matrix(y_true, y_pred)
        TN, FP, FN, TP = cm.ravel()

        return {
            "FPR": FP / (FP + TN),
            "FNR": FN / (FN + TP),
            "Precision": precision_score(y_true, y_pred),
            "Recall": recall_score(y_true, y_pred),
            "F1": f1_score(y_true, y_pred),
            "ROC-AUC": roc_auc_score(y_true, y_prob)
        }, cm

    # --------------------------------------------------------
    # MODEL DEFINITIONS
    # --------------------------------------------------------
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=6,
        class_weight="balanced",
        random_state=42
    )

    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42
    )

    nb = GaussianNB()

    models = {
        "Random Forest": (rf, X_train, X_test, X_val),
        "XGBoost": (xgb, X_train_s, X_test_s, X_val_s),
        "Naive Bayes": (nb, X_train_s, X_test_s, X_val_s)
    }

    # --------------------------------------------------------
    # TRAIN & EVALUATE
    # --------------------------------------------------------
    results = []

    st.subheader("📈 Model Performance Comparison")

    for name, (model, Xt, Xte, Xv) in models.items():
        model.fit(Xt, y_train)

        y_pred = model.predict(Xte)
        y_prob = model.predict_proba(Xte)[:, 1]

        m, cm = metrics(y_test, y_pred, y_prob)

        results.append([
            name,
            m["Precision"],
            m["Recall"],
            m["F1"],
            m["FPR"],
            m["FNR"],
            m["ROC-AUC"]
        ])

        # Confusion Matrix
        st.write(f"### {name} – Confusion Matrix (Test)")
        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        st.pyplot(fig)

        # Feature Importance
        if name != "Naive Bayes":
            st.write(f"### {name} – Feature Importance")
            importance = model.feature_importances_
            imp_df = pd.DataFrame({
                "Feature": features,
                "Importance": importance
            }).sort_values(by="Importance", ascending=False)
            st.dataframe(imp_df)

    # --------------------------------------------------------
    # SUMMARY TABLE
    # --------------------------------------------------------
    summary_df = pd.DataFrame(
        results,
        columns=["Model", "Precision", "Recall", "F1", "FPR", "FNR", "ROC-AUC"]
    )

    st.subheader("📊 Overall Model Comparison")
    st.dataframe(summary_df)

    # --------------------------------------------------------
    # FINAL INSIGHT
    # --------------------------------------------------------
    st.success(
        "📌 Recall is prioritized in this case study. "
        "Tree-based models (Random Forest, XGBoost) generally achieve higher recall, "
        "while Naive Bayes offers faster but less expressive performance."
    )

else:
    st.info("⬅️ Please upload both Training and Validation Excel files to proceed.")
