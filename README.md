# Bank Marketing Classification Project

## Overview
This project implements a binary classification model to predict whether a bank client will subscribe to a term deposit. The model uses Logistic Regression to classify clients based on their interaction features.

## Dataset
- **File**: `data/bankdata.csv`
- **Purpose**: Binary classification of bank marketing campaign outcomes
- **Target Variable**: `y` (subscription outcome: yes/no)

## Features Used
The model uses the following features for prediction:
- **duration**: Duration of the last contact (in seconds)
- **age**: Age of the client
- **campaign**: Number of contacts performed during this campaign

## Model & Approach

### Algorithm
- **Model**: Logistic Regression
- **Train/Test Split**: 70% training, 30% testing
- **Random State**: 42 (for reproducibility)

### Data Preprocessing
- Target variable encoded using `LabelEncoder` to convert categorical values to numeric format

## Installation & Requirements

### Dependencies
```
pandas
scikit-learn
matplotlib
```

### Install Dependencies
```bash
pip install pandas scikit-learn matplotlib
```

## Running the Project

Execute the main script:
```bash
python main.py
```

### Output
The script will display:
- **Accuracy Score**: Percentage of correct predictions
- **Classification Report**: Precision, recall, and F1-score for each class
- **Confusion Matrix**: True/False positives and negatives
- **ROC AUC Score**: Area Under the ROC Curve metric
- **ROC Curve Plot**: Visual representation of model performance

## Model Evaluation Metrics

- **Accuracy**: Overall correctness of the model
- **Precision**: Ratio of correct positive predictions
- **Recall**: Ratio of actual positives correctly identified
- **F1-Score**: Harmonic mean of precision and recall
- **ROC AUC**: Performance metric for binary classification across all thresholds
- **Confusion Matrix**: Breakdown of prediction correctness

## Project Structure
```
mlproject/
├── main.py
├── data/
│   └── bankdata.csv
└── README.md
```

## Author
ML Project - Bank Marketing Classification

## License
MIT
