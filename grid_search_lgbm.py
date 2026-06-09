import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
import numpy as np
import os
from lightgbm import LGBMClassifier
import csv 
from sklearn.metrics import confusion_matrix, roc_curve
results_csv = []

df = pd.read_csv("/home/michelle/FINEP/CLASSIFIERS/FINEP-Classifier/prep_balanced_data_normalized.csv")
df['Age'] = df['Age'].astype(str).str.split('.').str[0]
df["Age"].astype(int)
df['Age'] = pd.to_numeric(df['Age'], errors='coerce')
colums_to_exclude = ["Subject", "Session", "GENDER"]

df.drop(columns=colums_to_exclude, inplace=True)

X = df.drop(columns=["AD"], axis=1)
y = df["AD"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

param_grid = {
    'learning_rate': [0.005, 0.01],
    'n_estimators': [8,16,24],
    'num_leaves': [6,8,12,16], # large num_leaves helps improve accuracy but might lead to over-fitting
    'boosting_type' : ['gbdt', 'dart'], # for better accuracy -> try dart
    'objective' : ['binary'],
    'max_bin':[255, 510], # large max_bin helps improve accuracy but might slow down training progress
    'random_state' : [500],
    'colsample_bytree' : [0.64, 0.65, 0.66],
    'subsample' : [0.7,0.75],
    'reg_alpha' : [1,1.2],
    'reg_lambda' : [1,1.2,1.4],
    'random_state' :[42],
    }
model = LGBMClassifier()

grid_search = GridSearchCV(model, param_grid, cv=5, scoring='accuracy')
grid_search.fit(X_train, y_train)

csv_file_path = '/home/michelle/FINEP/CLASSIFIERS/FINEP-Classifier/lgbm_models_age_normalized_dataset_50_50.csv'

with open(csv_file_path, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(['Params', 'Youden', 'TN_youden', "FP_youden", "FN_youden", "TP_youden", "sensitivity_youden", "precision_youden", "TN", "FP", "FN", "TP", "sensitivity", "precision", "f1_score", "f1_score_youden"])

for model_idx, params in enumerate(grid_search.cv_results_['params']):
    model.set_params(**params)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    
    results = pd.DataFrame()
    results['prob'] = y_proba[:, 1]
    results['label'] = y_test

    conf_matrix = confusion_matrix(y_test, y_pred)

    TN = conf_matrix[0, 0]
    FP = conf_matrix[0, 1]
    FN = conf_matrix[1, 0]
    TP = conf_matrix[1, 1]
    sensitivity = round(TP / (TP + FN), 2)
    precision = round(TP / (TP + FP), 2)
    f1_score = 2 * (precision * sensitivity) / (precision + sensitivity)


    fpr, tpr, thresholds = roc_curve(y_test, y_proba[:, 1])
    J = tpr - fpr
    ix = np.argmax(J)
    best_thresh = thresholds[ix]

    y_df = pd.DataFrame(y_proba[:, 1]).copy()
    y_df[y_df[0] < best_thresh] = 0
    y_df[y_df[0] >= best_thresh] = 1
    y_pred_novo = y_df[0].values

    conf_matrix_youden = confusion_matrix(y_test, y_pred_novo)


    TN_youden = conf_matrix_youden[0, 0]
    FP_youden = conf_matrix_youden[0, 1]
    FN_youden = conf_matrix_youden[1, 0]
    TP_youden = conf_matrix_youden[1, 1]
    sensitivity_youden = round(TP_youden / (TP_youden + FN_youden), 2)
    precision_youden = round(TP_youden / (TP_youden + FP_youden), 2)
    f1_score_youden = 2 * (precision_youden * sensitivity_youden) / (precision_youden + sensitivity_youden)

    results_csv.append((params, best_thresh, TN_youden, FP_youden, FN_youden, TP_youden, sensitivity_youden, precision_youden, TN, FP, FN, TP, sensitivity, precision, f1_score, f1_score_youden))

    with open(csv_file_path, mode='a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow([params, best_thresh, TN_youden, FP_youden, FN_youden, TP_youden, sensitivity_youden, precision_youden, TN, FP, FN, TP, sensitivity, precision, f1_score, f1_score_youden])

print("CSV file created successfully.")


