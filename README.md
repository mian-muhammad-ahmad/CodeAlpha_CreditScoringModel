# Credit Scoring Model using Machine Learning

## Overview

This project develops a **Credit Scoring Model** to predict whether a customer is a **good** or **bad** credit risk based on historical financial information. Three supervised machine learning algorithms are trained and evaluated to determine the most effective model for credit risk classification.

The project demonstrates a complete machine learning workflow, including data preprocessing, exploratory data analysis (EDA), model training, evaluation, visualization, and model selection.

---

## Dataset

**Dataset:** German Credit Dataset

The dataset contains **1,000 customer records** and **20 input features** with one binary target variable.

### Features

* Status
* Duration
* Credit History
* Purpose
* Credit Amount
* Savings
* Employment Duration
* Installment Rate
* Personal Status/Sex
* Other Debtors
* Present Residence
* Property
* Age
* Other Installment Plans
* Housing
* Number of Credits
* Job
* People Liable
* Telephone
* Foreign Worker

### Target Variable

* **Credit_Risk**

  * 1 = Good Credit Risk
  * 0 = Bad Credit Risk

---

## Project Structure

```text
Credit-Scoring-Model/
│
├── data/
│   └── german_credit_data.csv
│
├── models/
│   ├── best_model.pkl
│   ├── decision_tree.pkl
│   ├── logistic_regression.pkl
│   └── random_forest.pkl
│
├── notebooks/
│   └── data_exploration.ipynb
│
├── results/
│   ├── class_distribution.png
│   ├── correlation_heatmap.png
│   ├── feature_importance.png
│   ├── roc_curve.png
│   ├── confusion matrices
│   └── metrics.csv
│
├── src/
│   ├── config.py
│   ├── evaluate.py
│   ├── logger.py
│   ├── preprocess.py
│   ├── train.py
│   ├── visualize.py
│   └── __init__.py
│
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Seaborn
* Joblib
* Jupyter Notebook

---

## Machine Learning Models

The following classification algorithms were implemented and compared:

* Logistic Regression
* Decision Tree Classifier
* Random Forest Classifier

The best-performing model is automatically saved as:

```
models/best_model.pkl
```

---

## Data Preprocessing

The preprocessing pipeline includes:

* Loading the dataset
* Data inspection
* Missing value checking
* Duplicate record checking
* Feature and target separation
* Train-test split (80% training, 20% testing)

---

## Exploratory Data Analysis

The notebook includes:

* Dataset overview
* Dataset dimensions
* Feature information
* Missing value analysis
* Duplicate record analysis
* Statistical summary

---

## Evaluation Metrics

Each model is evaluated using:

* Accuracy
* Precision
* Recall
* F1-Score
* ROC-AUC Score
* Confusion Matrix

---

## Visualizations

The project automatically generates:

* Class Distribution
* Correlation Heatmap
* Feature Importance
* ROC Curve
* Confusion Matrix for each model

All visualizations are stored in the **results/** directory.

---

## How to Run

### 1. Clone the repository

```bash
git clone <repository-url>
cd Credit-Scoring-Model
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Execute the project

```bash
python main.py
```

---

## Output

After execution, the project automatically:

* Trains all machine learning models
* Saves trained models
* Evaluates each model
* Saves the best-performing model
* Generates evaluation metrics
* Produces visualizations

---

## Future Improvements

Potential enhancements include:

* Hyperparameter tuning using GridSearchCV
* XGBoost and LightGBM implementation
* Cross-validation
* Feature engineering
* Model deployment using Flask or FastAPI
* Interactive dashboard development

---

## Author

**Muhammad Ahmad**

Machine Learning Internship Project
