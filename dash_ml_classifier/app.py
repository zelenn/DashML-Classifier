#!/usr/bin/env python3
"""
app.py

Main entry point for the DashML Classifier application.
Sets up the layout, registers all callbacks, and runs the Dash server.
"""

import dash
import dash_bootstrap_components as dbc
from ui.layout import layout
from config import TEXTS
from callbacks import (
    register_language_callback,
    register_texts_callback,
    register_model_options_callback,
    register_load_dataset_callback,
    register_experiment_callback
)

app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
app.title = TEXTS["en"]["app_title"]
app.layout = layout

register_language_callback(app)
register_texts_callback(app)
register_model_options_callback(app)
register_load_dataset_callback(app)
register_experiment_callback(app)

if __name__ == '__main__':
    app.run(debug=True)
