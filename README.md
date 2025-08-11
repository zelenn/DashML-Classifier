# DashML Classifier

**DashML Classifier** is a modular **Dash application** that demonstrates **the use of scikit-learn for classification tasks**. The application allows users to **load datasets from the UCI Machine Learning Repository**, **select multiple classification models**, **run experiments in parallel**, and **view evaluation results along with formatted confusion matrices**.

![main_picture](dash_ml_classifier/misc/cover_strongly_trimmed.png)

## Features

- **Dataset Loading:**  
  Enter a dataset name or ID to load data from the UCI repository. View dataset metadata and a reference table of available datasets.

- **Model Selection:**  
  Choose from models including:
  - Rosenblatt Perceptron
  - Multilayer Perceptron
  - Stochastic Gradient Descent
  - Decision Tree
  - Random Forest
  - K-Nearest Neighbors
  - Support Vector Machine

- **Parallel Experimentation:**  
  Train and evaluate models concurrently using joblib for fast processing.

- **Result Visualization:**  
  Displays a summary table of evaluation metrics (Accuracy, Precision, Recall, F1-score) and formatted confusion matrices.

- **Multi-language Support:**  
  The interface supports both English (default) and Russian.

- **Centralized Styling:**  
  All UI styling is maintained in the `assets/style.css` file. The UI layout is separated into its own module.

## Project Structure

```
project
├──dash_ml_classifier/
│   ├── app.py
│   ├── callbacks.py
│   ├── config.py
│   ├── utils.py
│   ├── ui/
│   │   └── layout.py
│   └── assets/
│       └── style.css
│
└── Readme.md
```

- **config.py:** Global configuration (static texts, model translations, model definitions, dataset reference).
- **utils.py:** Utility functions for preprocessing, model training/evaluation, and formatting output tables.
- **callbacks.py:** Contains all of the Dash callback functions.
- **ui/layout.py:** Contains the UI layout of the application.
- **app.py:** The main entry point that sets up the layout, registers callbacks, and runs the server.
- **assets/style.css:** Custom CSS styling for the application (automatically loaded by Dash).

## Installation

1. **Clone the repository:**

   ```bash
   git clone https://github.com/zelenn/dashml-classifier.git
   cd dashml-classifier
   ```

2. **Create and activate a virtual environment (optional but recommended):**

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install the dependencies:**

  File with the list of required libraries is [here](dash_ml_classifier/misc/requirements.txt)

   Ensure your `requirements.txt` includes packages such as:
   - dash
   - dash-bootstrap-components
   - matplotlib
   - pandas
   - scikit-learn
   - seaborn
   - joblib
   - ucimlrepo

   Then run:

   ```bash
   pip install -r requirements.txt
   ```

## Running the Application

Start the application by running:

```bash
python app.py
```

Then open your browser and navigate to [http://127.0.0.1:8050](http://127.0.0.1:8050).
