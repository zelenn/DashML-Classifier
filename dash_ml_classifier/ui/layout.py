#!/usr/bin/env python3
"""
layout.py

Defines the UI layout for the DashML Classifier application.
All UI elements are declared here.
Design details (colors, fonts, spacing) are centralized in assets/style.css.
"""

import dash_bootstrap_components as dbc
from dash import dcc, html, dash_table
from config import available_datasets_df

layout = dbc.Container([
    # Language switch
    dbc.Row([
        dbc.Col([
            html.Div([
                html.Label("Language:"),
                dcc.Dropdown(
                    id='language-dropdown',
                    options=[
                        {"label": "English", "value": "en"},
                        {"label": "Русский", "value": "ru"}
                    ],
                    value="en",
                    clearable=False,
                    className="language-dropdown"
                )
            ])
        ])
    ]),
    html.H1(id='header-title', className="header-title"),
    # Dataset loading section
    dbc.Row([
        dbc.Col([
            html.H4(id='dataset-section-title'),
            html.Label(id='dataset-label'),
            dcc.Input(id='dataset-input', type='text', placeholder=""),
            html.Br(), html.Br(),
            dbc.Button(id='load-dataset-btn', color="primary"),
            html.Br(), html.Br(),
            html.Div(id='dataset-info'),
            html.Br(),
            html.Div(
                dash_table.DataTable(
                    id='dataset-table',
                    data=[],
                    columns=[],
                    page_action="native",
                    page_current=0,
                    page_size=10
                ),
                className="table-container"
            ),
            dcc.Store(id='stored-dataset'),
            dcc.Store(id='language-store', data="en")
        ], width=12)
    ]),
    html.Hr(),
    # Experiment section
    dbc.Row([
        dbc.Col([
            html.H4(id='experiment-section-title'),
            html.Label(id='select-models-label'),
            dcc.Checklist(
                id='model-checklist',
                value=[],
                labelStyle={'display': 'block'}
            ),
            html.Br(),
            dbc.Button(id='run-experiment-btn', color="success"),
            html.Br(), html.Br(),
            html.Div(id='experiment-results'),
            html.Br(),
            html.H5(id='confusion-title'),
            html.Div(id='confusion-matrices')
        ], width=12)
    ]),
    html.Hr(),
    dbc.Row([
        dbc.Col([
            html.H4(id='available-datasets-title'),
            html.Div(
                dash_table.DataTable(
                    id='available-datasets-table',
                    data=available_datasets_df.to_dict('records'),
                    columns=[{"name": i, "id": i} for i in available_datasets_df.columns],
                    page_action="native",
                    page_current=0,
                    page_size=10
                ),
                className="table-container"
            )
        ], width=12)
    ])
], fluid=True)
