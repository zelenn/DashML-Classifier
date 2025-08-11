#!/usr/bin/env python3
"""
utils.py

Utility functions for the DashML Classifier application.

Functions:
    train_evaluate_model: Train a specified classification model and compute evaluation metrics.
    create_confusion_matrix_table: Convert a confusion matrix to a formatted Dash DataTable.
    preprocess_features: Preprocess the input features by imputing missing values and encoding categorical variables.
"""

import pandas as pd
import numpy as np
from dash import html, dash_table
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from joblib import Parallel, delayed
from config import classification_models, model_translations, TEXTS
import io
import base64
import matplotlib
matplotlib.use('Agg')
import seaborn as sns

def train_evaluate_model(model_name, X_train, y_train, X_test, y_test, texts, lang):
    """
    Trains the model specified by model_name and computes evaluation metrics.
    
    Parameters:
        model_name (str): Name of the model.
        X_train, y_train, X_test, y_test: Training and testing data.
        texts (dict): Dictionary of language-specific texts.
        lang (str): Language code ("en" or "ru").
    
    Returns:
        tuple: (Dictionary of evaluation metrics, confusion matrix as a numpy array or None)
    """
    model = classification_models.get(model_name)
    cm = None
    try:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='macro', zero_division=0)
        rec = recall_score(y_test, y_pred, average='macro', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
        return {
            texts["model_col"]: model_translations[lang].get(model_name, model_name),
            texts["accuracy"]: round(acc, 4),
            texts["precision"]: round(prec, 4),
            texts["recall"]: round(rec, 4),
            texts["f1"]: round(f1, 4)
        }, cm
    except Exception as e:
        return {
            texts["model_col"]: model_translations[lang].get(model_name, model_name),
            texts["accuracy"]: f"Error: {str(e)}",
            texts["precision"]: "",
            texts["recall"]: "",
            texts["f1"]: ""
        }, cm

def create_confusion_matrix_table(cm, lang="en"):
    """
    Renders confusion matrix as a Seaborn heatmap and returns 
    an <img> tag with embedded PNG.
    """
    if cm is None:
        return html.Div()
    labels = list(range(cm.shape[0]))
    
    fig, ax = matplotlib.pyplot.subplots(figsize=(4, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=labels, yticklabels=labels, ax=ax
    )
    texts = TEXTS[lang]
    ax.set_xlabel(texts["predicted"])
    ax.set_ylabel(texts["actual"])
    ax.set_title(f"{texts['conf_matrix']}", pad=12)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    matplotlib.pyplot.close(fig)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")

    return html.Img(src="data:image/png;base64," + encoded,
                    style={"maxWidth": "100%", "height": "auto"})

def preprocess_features(X):
    """
    Preprocesses the feature DataFrame by imputing missing values and encoding categorical variables.
    
    Parameters:
        X (pd.DataFrame): Input feature DataFrame.
    
    Returns:
        pd.DataFrame: Preprocessed feature DataFrame.
    """
    num_cols = X.select_dtypes(include=[np.number]).columns
    cat_cols = X.select_dtypes(exclude=[np.number]).columns
    if len(num_cols) > 0:
        imp_num = SimpleImputer(strategy='mean')
        X[num_cols] = imp_num.fit_transform(X[num_cols])
    if len(cat_cols) > 0:
        imp_cat = SimpleImputer(strategy='most_frequent')
        X[cat_cols] = imp_cat.fit_transform(X[cat_cols])
        for col in cat_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
    return X
