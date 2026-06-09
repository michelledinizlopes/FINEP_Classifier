from sklearn.model_selection import GridSearchCV
from sklearn.metrics import confusion_matrix, roc_curve
from sklearn.svm import SVC
import pandas as pd
import numpy as np
import csv
from sklearn.preprocessing import MinMaxScaler


df_train = pd.read_csv("/home/michelle/FINEP/CLASSIFIERS/FINEP-Classifier/OASIS3_rois_fast_surfer_hpcr_eye_choroid_B1_A5_C1_B4_AD_Age.csv")
df_test = pd.read_csv("/home/michelle/FINEP/CLASSIFIERS/FINEP-Classifier/final_df_test 1.csv")


merged_df = df_train.merge(df_test, on=['Subject', 'Session', 'Run'], how='inner')


indices_to_drop = merged_df.index.tolist()


df_train = df_train.drop(indices_to_drop)


columns_to_exclude_test = ['Subject', 'Session', "Run", 'memory', 'orient', 'commun', 'judgment', 'digfor', 'digback', 'bnt', 'trailb', 'CBSTROKE', 'TRAUMCHR',
                   'HYPERTEN', 'DIABETES','ALCOHOL', 'WEIGHT','HEIGHT', "AgeatEntry", "Volume_eye_both", "Right_eye_volume", "Left_eye_volume", "Age", "CC_Posterior", "CC_Mid_Posterior", "CC_Central", "CC_Mid_Anterior", "CC_Anterior", "GENDER", "Left-Lateral-Ventricle", "Left-Amygdala", "Left-VentralDC", "ctx-lh-lateralorbitofrontal", "ctx-lh-middletemporal", "ctx-lh-precuneus", "Right-VentralDC", "ctx-rh-precuneus", "ctx-rh-inferiortemporal", "ctx-rh-lateralorbitofrontal", "ctx-rh-superiorfrontal", "ctx-rh-superiorparietal", "Right-Amygdala", "Right-Cerebellum-Cortex", "Right-Cerebellum-White-Matter", "Right-Cerebral-White-Matter", "Right-Pallidum", "Right-Thalamus", "ctx-lh-inferiorparietal", "ctx-lh-inferiortemporal", "ctx-lh-medialorbitofrontal", "ctx-lh-postcentral", "ctx-lh-rostralanteriorcingulate", "ctx-lh-superiorfrontal", "ctx-lh-superiorparietal", "Left-Amygdala", "Left-Cerebellum-Cortex", "Left-Cerebellum-White-Matter", "Left-Cerebral-White-Matter", "Left-Lateral-Ventricle", "Left-Pallidum", "Left-Thalamus"] 

columns_to_exclude_train = ["Unnamed: 0", 'Subject', 'Session', "Run", 'memory', 'orient', 'commun', 'judgment', 'digfor', 'digback', 'bnt', 'trailb', 'CBSTROKE', 'TRAUMCHR',
                   'HYPERTEN', 'DIABETES','ALCOHOL', 'WEIGHT','HEIGHT', "AgeatEntry", "Volume_eye_both", "Right_eye_volume", "Left_eye_volume", "Age", "CC_Posterior", "CC_Mid_Posterior", "CC_Central", "CC_Mid_Anterior", "CC_Anterior", "Left-Lateral-Ventricle", "Left-Amygdala", "Left-VentralDC", "ctx-lh-lateralorbitofrontal", "ctx-lh-middletemporal", "ctx-lh-precuneus", "Right-VentralDC", "ctx-rh-precuneus", "ctx-rh-inferiortemporal", "ctx-rh-lateralorbitofrontal", "ctx-rh-superiorfrontal", "ctx-rh-superiorparietal", "Right-Amygdala", "Right-Cerebellum-Cortex", "Right-Cerebellum-White-Matter", "Right-Cerebral-White-Matter", "Right-Pallidum", "Right-Thalamus", "ctx-lh-inferiorparietal", "ctx-lh-inferiortemporal", "ctx-lh-medialorbitofrontal", "ctx-lh-postcentral", "ctx-lh-rostralanteriorcingulate", "ctx-lh-superiorfrontal", "ctx-lh-superiorparietal", "Left-Amygdala", "Left-Cerebellum-Cortex", "Left-Cerebellum-White-Matter", "Left-Cerebral-White-Matter", "Left-Lateral-Ventricle", "Left-Pallidum", "Left-Thalamus"]

df_train = df_train.drop(columns=columns_to_exclude_train)
df_test = df_test.drop(columns=columns_to_exclude_test)

df_train.dropna(axis = 0, inplace =True)

np.random.seed(42)


scaler = MinMaxScaler()

df_train_normalized = scaler.fit_transform(df_train)
df_train_normalized = pd.DataFrame(df_train_normalized, columns=df_train.columns)


df_test_normalized = scaler.transform(df_test)
df_test_normalized = pd.DataFrame(df_test_normalized, columns=df_test.columns)

results_csv = []

X_train = df_train_normalized.drop("AD", axis=1)
y_train = df_train_normalized["AD"]

X_test = df_test_normalized.drop("AD", axis=1)
y_test = df_test_normalized["AD"]

param_grid = {
    'C': [0.1, 1, 10, 100],  
    'kernel': ['rbf', 'poly', 'sigmoid'],
    'gamma': ['scale', 'auto', 0.1, 1],
    'degree': [2, 3, 4],
}

svc_model = SVC(probability=True)

grid_search = GridSearchCV(svc_model, param_grid, cv=5, scoring='accuracy')
grid_search.fit(X_train, y_train)

csv_file_path = '/home/michelle/FINEP/CLASSIFIERS/FINEP-Classifier/svm_models_complete_dataset_50_50.csv'

with open(csv_file_path, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(['Params', 'Youden', 'TN_youden', "FP_youden", "FN_youden", "TP_youden", "sensitivity_youden", "precision_youden", "TN", "FP", "FN", "TP", "sensitivity", "precision", "f1_score", "f1_score_youden"])

for model_idx, params in enumerate(grid_search.cv_results_['params']):
    svc_model.set_params(**params)
    svc_model.fit(X_train, y_train)
    y_pred = svc_model.predict(X_test)
    y_proba = svc_model.predict_proba(X_test)
    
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