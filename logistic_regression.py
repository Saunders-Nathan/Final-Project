import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import precision_score, recall_score, f1_score, roc_curve, auc, roc_auc_score

#Load data
df = pd.read_csv("../Raw Data/dataset_model_v1.csv")

#Decalre predictors
X = df[[
    "age",
    "va_best_recorded",
    "sex",
    "polypharmacy_indicated",
    "peripheral_vf_pathology",
    "stroke_indicated",
    "diabetes_indicated",
]]

#Target non-faller/faller (0/1)
y = df["faller"]

#Define pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()), #Scale predictors
    ("model", LogisticRegression(max_iter=1000)) #Fit log res
])

#Define hyperparameters for GridSearchCV
param_grid = {
    "model__C": [0.01, 0.1, 1, 10, 100], #Regularisation strength
    "model__l1_ratio": [0, 1], #0 = Ridge, 1 = Lasso
    "model__solver": ["saga"]
}

#Inner CV for hyperparameter tuning across 10 folds
inner_cv = StratifiedKFold(
    n_splits=10,
    shuffle=True,
    random_state=42
)

#Tests all combinations of hyperparameters for tuning
grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="roc_auc", #Select based on AUROC
    cv=inner_cv, #Compare to inner_cv
    n_jobs=-1, #Use all CPU
    refit=True #Refit best model after tuning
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
    fold_model = clone(grid_search)

    #Inner CV tuning
    fold_model.fit(X_train, y_train)

    #Predict the probabilities on unseen outer fold
    y_prob = fold_model.predict_proba(X_test)[:, 1]
    y_pred = fold_model.predict(X_test)

    #Metrics for this fold
    roc_auc_scores.append(roc_auc_score(y_test, y_prob))
    precision_scores.append(precision_score(y_test, y_pred, zero_division=0))
    recall_scores.append(recall_score(y_test, y_pred, zero_division=0))
    f1_scores.append(f1_score(y_test, y_pred, zero_division=0))

    # ROC curve for this fold and insert into grid
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    interp_tpr = np.interp(mean_fpr, fpr, tpr)
    interp_tpr[0] = 0.0
    interp_tprs.append(interp_tpr)

#Calculate mean ROC curve
tpr_lr = np.mean(interp_tprs, axis=0)
tpr_lr[-1] = 1.0 #Fix endpoint at 1,1
fpr_lr = mean_fpr
auc_lr = auc(fpr_lr, tpr_lr) #Calc AUC of curve
sd_auc_lr = np.std(roc_auc_scores)

#Summary table of mean performance and SD
summary = pd.DataFrame({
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

print("Logistic Regression overall performance:")
print(summary.round(3))

#Refit final model on full dataset
grid_search.fit(X, y)
print("Best Logisitc Regresstion hyperparameters from tuning:")
print(grid_search.best_params_)
print("Best mean ROC-AUC from tuning:", round(grid_search.best_score_, 3))
print("gridfit",grid_search.fit(X, y))

#Final model coefficients
final_model = grid_search.best_estimator_.named_steps["model"]
coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": final_model.coef_[0],
    "Odds Ratio": np.exp(final_model.coef_[0])
})
print("Final tuned logistic regression coefficients:")
print(coefficients.round(3))

#Save model outputs for plot generation
'''joblib.dump(grid_search.best_estimator_, "final_logreg_model.pkl") #Save final fitted model for later
summary.to_csv("logreg_summary.csv", index=False)
coefficients.to_csv("logreg_coefficients.csv", index=False)
np.save("logreg_cv_roc_auc.npy", np.array(roc_auc_scores))
np.save("logreg_cv_precision.npy", np.array(precision_scores))
np.save("logreg_cv_recall.npy", np.array(recall_scores))
np.save("logreg_cv_f1.npy", np.array(f1_scores))
np.save("logreg_mean_fpr.npy", fpr_lr)
np.save("logreg_mean_tpr.npy", tpr_lr)
np.save("logreg_mean_auc.npy", np.array([auc_lr]))
np.save("logreg_mean_auc_sd.npy", np.array([sd_auc_lr]))'''

#Reimport outputs
final_pipeline = joblib.load("final_logreg_model.pkl")
summary = pd.read_csv("logreg_summary.csv")
coefficients = pd.read_csv("logreg_coefficients.csv")
roc_auc_scores = np.load("logreg_cv_roc_auc.npy")
precision_scores = np.load("logreg_cv_precision.npy")
recall_scores = np.load("logreg_cv_recall.npy")
f1_scores = np.load("logreg_cv_f1.npy")

#Plots
#Feature Importance
label_map = { #Updating values to reader friendly labels
    "va_best_recorded": "Best Visual Acuity (LogMAR)",
    "age": "Age (Years)",
    "sex": "Sex (Female vs Male)",
    "peripheral_vf_pathology": "Peripheral Visual Field\nPathology Indicated",
    "polypharmacy_indicated": "Polypharmacy Indicated",
    "diabetes_indicated": "Diabetes Indicated",
    "stroke_indicated": "Stroke Indicated"
}
coefficients["Feature"] = coefficients["Feature"].map(label_map)
coefficients_sorted = coefficients.sort_values("Odds Ratio")
plt.figure(figsize=(8,5))
plt.axvline(1, linestyle="--", color="black", alpha=0.4)
sns.barplot(
    x="Odds Ratio",
    y="Feature",
    data=coefficients_sorted,
    width=0.6,
    color=plt.cm.viridis(0.5)
)
plt.title("Logistic Regression Odds Ratios\nfor Fall Risk Prediction")
plt.tight_layout()
plt.show()

#Cross-fold variability
df_cv = pd.DataFrame({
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
plt.title("Logistic Regression Model Cross-Validation\nPerformance Distribution")
plt.tight_layout()
plt.show()

#Plot ROC Curve
plt.figure(figsize=(6, 5))

plt.plot(
    fpr_lr,
    tpr_lr,
    linewidth=2,
    color=plt.cm.viridis(0.3),
    label=f"Logistic Regression (Mean AUC = {np.mean(roc_auc_scores):.3f} ± {np.std(roc_auc_scores):.3f})"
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
plt.title("Cross-Validated Mean ROC Curve for\nLogistic Regression")
plt.legend()
plt.tight_layout()
plt.show()