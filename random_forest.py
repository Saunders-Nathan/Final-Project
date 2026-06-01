import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import precision_score, recall_score, f1_score, roc_curve, auc, roc_auc_score

#Load data
df = pd.read_csv("../Raw Data/dataset_model_v1.csv")

#Declare predictors
X = df[[
    "age",
    "va_best_recorded",
    "sex",
    "polypharmacy_indicated",
    "peripheral_vf_pathology",
    "stroke_indicated",
    "diabetes_indicated"
]]

# Target non-faller/faller (0/1)
y = df["faller"]

#Define Random Forest model
rf_model = RandomForestClassifier(
    random_state=42,
    class_weight="balanced"
)

#Define hyperparameters for GridSearchCV
param_grid_rf = {
    "n_estimators": [200, 300, 400], #Total no. of trees
    "max_depth": [1, 3, 5], #Size of trees
    "min_samples_split": [5, 10, 15], #Split or leaf node
    "min_samples_leaf": [1, 2, 4], #Min samples required to be at a leaf node
}

#Inner CV for hyperparameter tuning across 10 folds
inner_cv = StratifiedKFold(
    n_splits=10,
    shuffle=True,
    random_state=42
)

#Tests all combinations of hyperparams for tuning
grid_search_rf = GridSearchCV(
    estimator=rf_model,
    param_grid=param_grid_rf,
    scoring="roc_auc",
    cv=inner_cv,
    n_jobs=-1,
    refit=True
)

#Outer CV loop to estimate model performance
outer_cv = StratifiedKFold(
    n_splits=10,
    shuffle=True,
    random_state=42
)

#Generate mean ROC from outer folds
mean_fpr = np.linspace(0, 1, 100)
interp_tprs = []
roc_auc_scores = []
precision_scores = []
recall_scores = []
f1_scores = []

for train_idx, test_idx in outer_cv.split(X, y):

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]
    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    #Clone model so tuning is per fold
    fold_model = clone(grid_search_rf)

    #Inner CV tuningd
    fold_model.fit(X_train, y_train)

    #Predict the probabilities on unseen outer fold
    y_prob = fold_model.predict_proba(X_test)[:, 1]
    y_pred = fold_model.predict(X_test)

    #Metrics for this fold
    roc_auc_scores.append(roc_auc_score(y_test, y_prob))
    precision_scores.append(precision_score(y_test, y_pred, zero_division=0))
    recall_scores.append(recall_score(y_test, y_pred, zero_division=0))
    f1_scores.append(f1_score(y_test, y_pred, zero_division=0))

    #ROC curve for this fold and insert into grid
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    interp_tpr = np.interp(mean_fpr, fpr, tpr)
    interp_tpr[0] = 0.0
    interp_tprs.append(interp_tpr)

#Calculate mean ROC
tpr_rf = np.mean(interp_tprs, axis=0)
tpr_rf[-1] = 1.0 #Fix endpoint at 1,1
fpr_rf = mean_fpr
auc_rf = auc(fpr_rf, tpr_rf) #Calc AUC of curve
sd_auc_rf = np.std(roc_auc_scores)

#Summary table of mean performance and SD
summary_rf = pd.DataFrame({
    "Metric": ["ROC-AUC", "Precision", "Recall", "F1"],
    "Mean": [
        np.mean(roc_auc_scores),
        np.mean(precision_scores),
        np.mean(recall_scores),
        np.mean(f1_scores)
    ],
    "SD": [
        np.std(roc_auc_scores),
        np.std(precision_scores),
        np.std(recall_scores),
        np.std(f1_scores)
    ]
})

print("Random Forest overall performance:")
print(summary_rf.round(3))

#Refit final model on full dataset
grid_search_rf.fit(X, y)
print("Best Random Forest hyperparameters from tuning:")
print(grid_search_rf.best_params_)
print("Best mean ROC-AUC from tuning:", round(grid_search_rf.best_score_, 3))
final_rf_model = grid_search_rf.best_estimator_

#Final model feature importance
rf_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": final_rf_model.feature_importances_
})
rf_importance = rf_importance.sort_values("Importance", ascending=False)
print("Random Forest feature importance:")
print(rf_importance.round(3))

#Save model outputs for plot generation
'''joblib.dump(final_rf_model, "final_rf_model.pkl")
summary_rf.to_csv("rf_summary.csv", index=False)
rf_importance.to_csv("rf_feature_importance.csv", index=False)
np.save("rf_cv_roc_auc.npy", np.array(roc_auc_scores))
np.save("rf_cv_precision.npy", np.array(precision_scores))
np.save("rf_cv_recall.npy", np.array(recall_scores))
np.save("rf_cv_f1.npy", np.array(f1_scores))
np.save("rf_mean_fpr.npy", fpr_rf)
np.save("rf_mean_tpr.npy", tpr_rf)
np.save("rf_mean_auc.npy", np.array([auc_rf]))
np.save("rf_mean_auc_sd.npy", np.array([sd_auc_rf]))'''

#Reimport outputs
final_rf_model = joblib.load("final_rf_model.pkl")
summary_rf = pd.read_csv("rf_summary.csv")
feature_importance = pd.read_csv("rf_feature_importance.csv")
roc_auc_scores = np.load("rf_cv_roc_auc.npy")
precision_scores = np.load("rf_cv_precision.npy")
recall_scores = np.load("rf_cv_recall.npy")
f1_scores = np.load("rf_cv_f1.npy")
fpr_rf = np.load("rf_mean_fpr.npy")
tpr_rf = np.load("rf_mean_tpr.npy")
auc_rf = np.load("rf_mean_auc.npy")[0]
sd_auc_rf = np.load("rf_mean_auc_sd.npy")[0]

#Plots
#Feature Importance
'''label_map = { #Updating values to reader friendly labels
    "va_best_recorded": "Best Visual Acuity (LogMAR)",
    "age": "Age (Years)",
    "sex": "Sex (Female vs Male)",
    "peripheral_vf_pathology": "Peripheral Visual Field\nPathology Indicated",
    "polypharmacy_indicated": "Polypharmacy Indicated",
    "diabetes_indicated": "Diabetes Indicated",
    "stroke_indicated": "Stroke Indicated"
}
feature_importance["Feature"] = feature_importance["Feature"].map(label_map)
feature_importance_sorted = feature_importance.sort_values("Importance", ascending=True)
plt.figure(figsize=(8, 5))
sns.barplot(
    x="Importance",
    y="Feature",
    data=feature_importance_sorted,
    width=0.6,
    color=plt.cm.viridis(0.5)
)
plt.title("Random Forest Feature Importance\nfor Fall Risk Prediction")
plt.xlabel("Relative Feature Importance")
plt.tight_layout()
plt.show()'''

#Cross-fold variability
'''df_cv = pd.DataFrame({
    "ROC-AUC": roc_auc_scores,
    "Precision": precision_scores,
    "Recall": recall_scores,
    "F1": f1_scores
})
df_long = df_cv.melt(var_name="Metric", value_name="Score")
plt.figure(figsize=(6, 5))
sns.boxplot(
    data=df_long,
    x="Metric",
    y="Score",
    color=plt.cm.viridis(0.5)
)
plt.title("Random Forest Model Cross-Validation\nPerformance Distribution")
plt.tight_layout()
plt.show()'''

#Plot ROC Curve
'''plt.figure(figsize=(6, 5))
plt.plot(
    fpr_rf,
    tpr_rf,
    linewidth=2,
    color=plt.cm.viridis(0.8),
    label=f"Random Forest (Mean AUC = {np.mean(roc_auc_scores):.3f} ± {np.std(roc_auc_scores):.3f})"
)
plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="#E69F00",
    label="Reference Line"
)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Cross-Validated Mean ROC Curve for\nRandom Forest Model")
plt.legend()
plt.tight_layout()
plt.show()'''