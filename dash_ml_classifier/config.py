#!/usr/bin/env python3
"""
config.py

Global configuration for the DashML Classifier application.

- TEXTS: Contains static texts in English and Russian.
- model_translations: Contains translations for model names.
- classification_models: Dictionary mapping model names to scikit-learn estimators.
- available_datasets_df: A reference DataFrame listing available datasets from the UCI repository.
"""

import io
import re
import pandas as pd
from contextlib import redirect_stdout
from ucimlrepo import list_available_datasets
from sklearn.linear_model import Perceptron, SGDClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

TEXTS = {
    "en": {
        "app_title": "Report: Classification with scikit-learn",
        "header": "Classification Report using scikit-learn",
        "dataset_section": "1. Dataset Loading",
        "dataset_label": "Enter dataset name or ID:",
        "load_dataset_btn": "Load Dataset",
        "experiment_section": "2. Experiment with Classification Models",
        "select_models": "Select models for the experiment:",
        "run_experiment_btn": "Run Experiment",
        "conf_matrix": "Confusion matrix for model:",
        "available_datasets": "Available Datasets (reference)",
        "error_no_input": "Please enter a dataset name or ID.",
        "error_not_found_id": "Dataset with this ID not found.",
        "error_not_found_name": "Dataset with this name not found.",
        "error_processing": "Error processing dataset:",
        "error_no_dataset": "No dataset loaded. Please load a dataset first.",
        "error_no_model": "Select at least one model.",
        "model_col": "Model",
        "accuracy": "Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1-score",
        "predicted": "Predicted",
        "actual": "Actual"

    },
    "ru": {
        "app_title": "Отчётная работа: Классификация с scikit-learn",
        "header": "Отчётная работа по классификации с использованием scikit-learn",
        "dataset_section": "1. Загрузка датасета",
        "dataset_label": "Введите имя или ID датасета:",
        "load_dataset_btn": "Загрузить датасет",
        "experiment_section": "2. Эксперимент с классификационными моделями",
        "select_models": "Выберите модели для эксперимента:",
        "run_experiment_btn": "Запустить эксперимент",
        "conf_matrix": "Матрица ошибок для модели:",
        "available_datasets": "Доступные датасеты (справка)",
        "error_no_input": "Пожалуйста, введите имя или ID датасета.",
        "error_not_found_id": "Датасет с таким ID не найден.",
        "error_not_found_name": "Датасет с таким именем не найден.",
        "error_processing": "Ошибка при обработке датасета:",
        "error_no_dataset": "Датасет не загружен. Сначала загрузите датасет.",
        "error_no_model": "Выберите хотя бы одну модель.",
        "model_col": "Модель",
        "accuracy": "Точность",
        "precision": "Прецизионность",
        "recall": "Полнота",
        "f1": "F1-мера",
        "predicted": "Предсказанное",
        "actual": "Факт"

    }
}

model_translations = {
    "en": {
       "Rosenblatt Perceptron": "Rosenblatt Perceptron",
       "Multilayer Perceptron": "Multilayer Perceptron",
       "Stochastic Gradient Descent": "Stochastic Gradient Descent",
       "Decision Tree": "Decision Tree",
       "Random Forest": "Random Forest",
       "K-Nearest Neighbors": "K-Nearest Neighbors",
       "Support Vector Machine": "Support Vector Machine"
    },
    "ru": {
       "Rosenblatt Perceptron": "Персептрон Розенблатта",
       "Multilayer Perceptron": "Многослойный персептрон",
       "Stochastic Gradient Descent": "Стохастический градиентный спуск",
       "Decision Tree": "Дерево решений",
       "Random Forest": "Случайный лес",
       "K-Nearest Neighbors": "k ближайших соседей",
       "Support Vector Machine": "Машина опорных векторов"
    }
}

classification_models = {
    "Rosenblatt Perceptron": Perceptron(random_state=42),
    "Multilayer Perceptron": MLPClassifier(random_state=42, max_iter=1000, tol=1e-4),
    "Stochastic Gradient Descent": SGDClassifier(random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "K-Nearest Neighbors": KNeighborsClassifier(),
    "Support Vector Machine": SVC(kernel='linear', random_state=42)
}

def get_available_datasets_df():
    """
    Fetch and return a DataFrame containing available datasets from the UCI repository.
    
    Returns:
        pd.DataFrame: A DataFrame with 'Name' and 'ID' columns.
    """
    o = io.StringIO()
    with redirect_stdout(o):
        list_available_datasets()
    out_str = o.getvalue()
    out_list = re.split('\n', out_str)[5:]
    out_list_of_list = [re.split(r' +', x) for x in out_list if x.strip() != '']
    l1 = [' '.join(x[:-2]) for x in out_list_of_list if len(x) >= 2]
    l2 = [x[len(x) - 2] for x in out_list_of_list if len(x) >= 2]
    return pd.DataFrame({'Name': l1, 'ID': l2})

available_datasets_df = get_available_datasets_df()
