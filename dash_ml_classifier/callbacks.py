#!/usr/bin/env python3
"""
callbacks.py

Registers all Dash callback functions for the DashML Classifier application.

Callbacks include:
    - update_language: Update the language store.
    - update_texts: Update static texts based on selected language.
    - update_model_options: Update checklist options for models.
    - load_dataset: Load a dataset from UCI and clear previous experiment results.
    - update_experiment_results: Combined callback to update experiment results and confusion matrices.
"""

import dash
from dash import html, dash_table, callback_context
from dash.dependencies import Input, Output, State
from dash.exceptions import PreventUpdate
import pandas as pd
from io import StringIO
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from config import TEXTS, model_translations, classification_models
from config import available_datasets_df
from utils import train_evaluate_model, create_confusion_matrix_table, preprocess_features

def register_language_callback(app):
    """Registers callback to update the language store."""
    @app.callback(
        Output('language-store', 'data'),
        Input('language-dropdown', 'value')
    )
    def update_language(lang_value):
        return lang_value

def register_texts_callback(app):
    """Registers callback to update static texts based on the selected language."""
    @app.callback(
        Output('header-title', 'children'),
        Output('dataset-section-title', 'children'),
        Output('dataset-label', 'children'),
        Output('load-dataset-btn', 'children'),
        Output('experiment-section-title', 'children'),
        Output('select-models-label', 'children'),
        Output('run-experiment-btn', 'children'),
        Output('confusion-title', 'children'),
        Output('available-datasets-title', 'children'),
        Input('language-store', 'data')
    )
    def update_texts(lang):
        texts = TEXTS.get(lang, TEXTS["en"])
        return (
            texts["header"],
            texts["dataset_section"],
            texts["dataset_label"],
            texts["load_dataset_btn"],
            texts["experiment_section"],
            texts["select_models"],
            texts["run_experiment_btn"],
            texts["conf_matrix"],
            texts["available_datasets"]
        )

def register_model_options_callback(app):
    """Registers callback to update the model checklist options based on the selected language."""
    @app.callback(
        Output('model-checklist', 'options'),
        Input('language-store', 'data')
    )
    def update_model_options(lang):
        return [{"label": model_translations[lang].get(key, key), "value": key}
                for key in classification_models.keys()]

def register_load_dataset_callback(app):
    """Registers callback to load a dataset from UCI and clear previous experiment results."""
    @app.callback(
        Output('dataset-info', 'children'),
        Output('dataset-table', 'data'),
        Output('dataset-table', 'columns'),
        Output('stored-dataset', 'data'),
        Input('load-dataset-btn', 'n_clicks'),
        State('dataset-input', 'value'),
        State('language-store', 'data')
    )
    def load_dataset(n_clicks, input_value, lang):
        texts = TEXTS.get(lang, TEXTS["en"])
        if not n_clicks:
            raise PreventUpdate
        if not input_value:
            return texts["error_no_input"], [], [], None
        try:
            dataset_id = int(input_value)
            is_int = True
        except ValueError:
            is_int = False
        error_message = None
        dataset = None
        from ucimlrepo import fetch_ucirepo
        if is_int:
            try:
                dataset = fetch_ucirepo(id=dataset_id)
            except Exception:
                error_message = texts["error_not_found_id"]
        else:
            try:
                dataset = fetch_ucirepo(input_value)
            except Exception:
                error_message = texts["error_not_found_name"]
        if error_message:
            return error_message, [], [], None
        metadata_info = [
            html.P(f"NAME: {dataset.metadata.name}"),
            html.P(f"ID: {dataset.metadata.uci_id}")
        ]
        try:
            df = pd.concat([dataset.data.features, dataset.data.targets], axis=1)
        except Exception as e:
            return f"{texts['error_processing']} {str(e)}", [], [], None
        dataset_json = df.to_json(date_format='iso', orient='split')
        data = df.to_dict('records')
        columns = [{"name": col, "id": col} for col in df.columns]
        return metadata_info, data, columns, dataset_json

def register_experiment_callback(app):
    """
    Registers a combined callback that updates experiment results and confusion matrices.
    This callback is triggered by the load or run experiment button.
    """
    @app.callback(
        Output('experiment-results', 'children'),
        Output('confusion-matrices', 'children'),
        Input('load-dataset-btn', 'n_clicks'),
        Input('run-experiment-btn', 'n_clicks'),
        State('stored-dataset', 'data'),
        State('model-checklist', 'value'),
        State('language-store', 'data')
    )
    def update_experiment_results(load_clicks, run_clicks, dataset_json, selected_models, lang):
        texts = TEXTS.get(lang, TEXTS["en"])
        triggered = [p['prop_id'] for p in callback_context.triggered]
        # If only the load button was triggered, clear previous results.
        if any("load-dataset-btn" in t for t in triggered) and not any("run-experiment-btn" in t for t in triggered):
            return "", ""
        if not run_clicks or not dataset_json:
            raise PreventUpdate
        if not selected_models:
            return texts["error_no_model"], ""
        df = pd.read_json(StringIO(dataset_json), orient='split')
        target_col = df.columns[-1]
        X = df.drop(target_col, axis=1)
        y = df[target_col]
        X = preprocess_features(X)
        if y.dtype == object or y.dtype.name == 'category':
            le_target = LabelEncoder()
            y = le_target.fit_transform(y.astype(str))
        stratify_param = y if (pd.Series(y).value_counts().min() >= 2) else None
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=stratify_param
        )
        results_list = Parallel(n_jobs=len(selected_models))(
            delayed(train_evaluate_model)(m, X_train, y_train, X_test, y_test, texts, lang)
            for m in selected_models
        )
        results = []
        confusion_blocks = []
        for result, cm in results_list:
            results.append(result)
            confusion_blocks.append(
                html.Div([
                    html.H6(f"{texts['conf_matrix']} {result[texts['model_col']]}"),
                    create_confusion_matrix_table(cm, lang)
                ], style={'marginBottom': '20px'})
            )
        results_df = pd.DataFrame(results)
        col_model = texts["model_col"]
        if "Model" in results_df.columns and col_model != "Model":
            results_df.rename(columns={"Model": col_model}, inplace=True)
        results_table = dash_table.DataTable(
            data=results_df.to_dict('records'),
            columns=[{"name": col, "id": col} for col in results_df.columns],
            style_table={'overflowX': 'auto'},
            page_action="native",
            page_current=0,
            page_size=10
        )
        return results_table, confusion_blocks
