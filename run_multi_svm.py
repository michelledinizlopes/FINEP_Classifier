import pandas as pd 
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVC
import itertools
import csv

df = pd.read_csv("/home/michelle/FINEP/CLASSIFIERS/FINEP-Classifier/final_dataset.csv")

class_counts = df['AD'].value_counts()
minority_class = class_counts.idxmin()
majority_class = class_counts.idxmax()


minority_count = class_counts[minority_class]
majority_count = class_counts[majority_class]
difference = majority_count - minority_count


majority_samples = df[df['AD'] == majority_class].sample(n=difference, random_state=42)

balanced_df = df.drop(majority_samples.index)

balanced_df_normalized = balanced_df.copy(deep=True)
for column in ["Left-Cerebral-White-Matter", "Left-Lateral-Ventricle", "Left-Inf-Lat-Vent", "Left-Cerebellum-White-Matter", "Left-Cerebellum-Cortex", "Left-Thalamus", "Left-Caudate", "Left-Putamen", "Left-Pallidum", "3rd-Ventricle", "4th-Ventricle", "Brain-Stem", "Left-Hippocampus", "Left-Amygdala", "CSF", "Left-Accumbens-area", "Left-VentralDC", "Left-choroid-plexus", "Right-Cerebral-White-Matter", "Right-Lateral-Ventricle", "Right-Inf-Lat-Vent", "Right-Cerebellum-White-Matter", "Right-Cerebellum-Cortex", "Right-Thalamus", "Right-Caudate", "Right-Putamen", "Right-Pallidum", "Right-Hippocampus", "Right-Amygdala", "Right-Accumbens-area", "Right-VentralDC", "Right-choroid-plexus", "WM-hypointensities", "ctx-lh-caudalanteriorcingulate", "ctx-lh-caudalmiddlefrontal", "ctx-lh-cuneus", "ctx-lh-entorhinal", "ctx-lh-fusiform", "ctx-lh-inferiorparietal", "ctx-lh-inferiortemporal", "ctx-lh-isthmuscingulate", "ctx-lh-lateraloccipital", "ctx-lh-lateralorbitofrontal", "ctx-lh-lingual", "ctx-lh-medialorbitofrontal", "ctx-lh-middletemporal", "ctx-lh-parahippocampal", "ctx-lh-paracentral", "ctx-lh-parsopercularis", "ctx-lh-parsorbitalis", "ctx-lh-parstriangularis", "ctx-lh-pericalcarine", "ctx-lh-postcentral", "ctx-lh-posteriorcingulate", "ctx-lh-precentral", "ctx-lh-precuneus", "ctx-lh-rostralanteriorcingulate", "ctx-lh-rostralmiddlefrontal", "ctx-lh-superiorfrontal", "ctx-lh-superiorparietal", "ctx-lh-superiortemporal", "ctx-lh-supramarginal", "ctx-lh-transversetemporal", "ctx-lh-insula", "ctx-rh-caudalanteriorcingulate", "ctx-rh-caudalmiddlefrontal", "ctx-rh-cuneus", "ctx-rh-entorhinal", "ctx-rh-fusiform", "ctx-rh-inferiorparietal", "ctx-rh-inferiortemporal", "ctx-rh-isthmuscingulate", "ctx-rh-lateraloccipital", "ctx-rh-lateralorbitofrontal", "ctx-rh-lingual", "ctx-rh-medialorbitofrontal", "ctx-rh-middletemporal", "ctx-rh-parahippocampal", "ctx-rh-paracentral", "ctx-rh-parsopercularis", "ctx-rh-parsorbitalis", "ctx-rh-parstriangularis", "ctx-rh-pericalcarine", "ctx-rh-postcentral", "ctx-rh-posteriorcingulate", "ctx-rh-precentral", "ctx-rh-precuneus", "ctx-rh-rostralanteriorcingulate", "ctx-rh-rostralmiddlefrontal", "ctx-rh-superiorfrontal", "ctx-rh-superiorparietal", "ctx-rh-superiortemporal", "ctx-rh-supramarginal", "ctx-rh-transversetemporal", "ctx-rh-insula", "hpcr_mask_left", "hpcr_mask_right", "hpcr_wm_left", "hpcr_wm_right", "Right_choroid_volume", "Left_choroid_volume"]:
    min_val = balanced_df[column].min()
    max_val = balanced_df[column].max()
    balanced_df_normalized[column] = (balanced_df[column] - min_val) / (max_val - min_val)

balanced_df_normalized.to_csv("/home/michelle/FINEP/CLASSIFIERS/FINEP-Classifier/svm_balanced_dataset.csv", index = False)

columns_to_exclude = ['Subject', 'Session', "Run", "Unnamed: 0", 'memory', 'orient', 'commun', 'judgment', 'digfor', 'digback', 'bnt', 'trailb', 'CBSTROKE', 'TRAUMCHR',
                   'HYPERTEN', 'DIABETES','ALCOHOL', 'WEIGHT','HEIGHT', "AgeatEntry", "Volume_eye_both", "Right_eye_volume", "Left_eye_volume", "Age", "CC_Posterior", "CC_Mid_Posterior", "CC_Central", "CC_Mid_Anterior", "CC_Anterior"]  # Specify the columns you want to exclude

balanced_df_normalized = balanced_df_normalized.drop(columns=columns_to_exclude)


balanced_df_normalized.dropna(inplace = True, axis = 0)

print(balanced_df_normalized.shape)

all_features = balanced_df_normalized.drop('AD', axis=1).columns

best_score = 0
best_features = None
best_model = None
best_params = None
best_report = None
results_data = []
# Iterate through different combinations of features
for r in range(1, len(all_features) + 1):
    for subset in itertools.combinations(all_features, r):
        # Select subset of features
        X_subset = balanced_df_normalized[list(subset)]
        y = balanced_df_normalized['AD']  # Target column
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(X_subset, y, test_size=0.2, random_state=42)
        
        # Define SVM classifier
        svm = SVC()
        
        # Define parameter grid
        param_grid = {'C': [0.1, 1, 10, 100, 1000],
                      'gamma': [1, 0.1, 0.01, 0.001, 0.0001],
                      'kernel': ['rbf']}
        
        # Perform GridSearchCV
        grid_svc = GridSearchCV(svm, param_grid, refit=True, verbose=0)
        
        # Fit the model
        grid_svc.fit(X_train, y_train)
        
        # Evaluate the model
        y_pred = grid_svc.predict(X_test)
        
        # Calculate metrics
        # Evaluate the model
        

        score = grid_svc.score(X_test, y_test)       
        # Check if this model is better than the current best model
        if score > best_score:
            best_score = score
            best_features = subset
            best_model = grid_svc.best_estimator_
            best_params = grid_svc.best_params_
            best_report = classification_report(y_test, y_pred, output_dict=True)

results_data.append([best_score, best_features, best_params, best_report])

# Print or further process results_data as needed

csv_file_path = '/home/michelle/FINEP/CLASSIFIERS/FINEP-Classifier/best_svm_model.csv'
with open(csv_file_path, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(['Score', 'Features', 'Params', "Report"])
    writer.writerows(results_data)

print("CSV file created successfully.")
