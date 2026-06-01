import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import shap

#Overrides for poster. Might keep for main write-up
plt.rcParams.update({
    "font.size": 14,
    "axes.titlesize": 18,
    "axes.labelsize": 15,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 10
})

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
    "diabetes_indicated"
]]

#Load LR ROC-AUC
fpr_lr = np.load("logreg_mean_fpr.npy")
tpr_lr = np.load("logreg_mean_tpr.npy")
roc_auc_scores_lr = np.load("logreg_cv_roc_auc.npy")

#Load RF ROC-AUC
fpr_rf = np.load("rf_mean_fpr.npy")
tpr_rf = np.load("rf_mean_tpr.npy")
roc_auc_scores_rf = np.load("rf_cv_roc_auc.npy")

#Load final RF model
final_rf_model = joblib.load("final_rf_model.pkl")

#ROC Comparison Plot
plt.figure(figsize=(6, 5))
#Log Reg
plt.plot(
    fpr_lr,
    tpr_lr,
    linewidth=2,
    color=plt.cm.viridis(0.3),
    label=f"Logistic Regression (AUC = {np.mean(roc_auc_scores_lr):.3f} ± {np.std(roc_auc_scores_lr):.3f})",
    alpha=0.7
)
#Random Forest
plt.plot(
    fpr_rf,
    tpr_rf,
    linewidth=2,
    color=plt.cm.viridis(0.8),
    label=f"Random Forest (AUC = {np.mean(roc_auc_scores_rf):.3f} ± {np.std(roc_auc_scores_rf):.3f})",
    alpha=0.9
)
plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="#E69F00",
    #label="Random Classifier (AUC = 0.5)",
    label="Random Guess (AUC = 0.5)" # Poster label
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
#plt.title("Comparison of Cross-Validated Mean ROC Curves\nfor Both Models")
plt.title("Model Performance (ROC Curve)") # Poster title
plt.legend()
plt.tight_layout()
plt.savefig("poster_roc_comp.svg", format="svg", bbox_inches="tight" )
plt.show()

#SHAP RF
#Readable labels for plots
label_map = {
    "age": "Age (Years)",
    "va_best_recorded": "Best Visual Acuity (LogMAR)",
    "sex": "Sex (Female/Male)",
    "polypharmacy_indicated": "Polypharmacy Indicated",
    "peripheral_vf_pathology": "Peripheral Visual Field\nPathology Indicated",
    "stroke_indicated": "Stroke Indicated",
    "diabetes_indicated": "Diabetes Indicated"
}
#Poster labels
'''label_map = {
    "age": "Age",
    "va_best_recorded": "Visual Acuity",
    "sex": "Sex",
    "polypharmacy_indicated": "Polypharmacy",
    "peripheral_vf_pathology": "Peripheral Visual\nField Pathology",
    "stroke_indicated": "Stroke",
    "diabetes_indicated": "Diabetes"
}'''
X_labelled = X.rename(columns=label_map)

#Create SHAP explainer
explainer = shap.TreeExplainer(final_rf_model)

#Calculate SHAP values
shap_values = explainer(X)

#Extract SHAP values for fallers (1)
if len(shap_values.values.shape) == 3:
    shap_values_faller = shap.Explanation(
        values=shap_values.values[:, :, 1],
        base_values=shap_values.base_values[:, 1],
        data=X_labelled.values,
        feature_names=X_labelled.columns
    )
else:
    shap_values_faller = shap.Explanation(
        values=shap_values.values,
        base_values=shap_values.base_values,
        data=X_labelled.values,
        feature_names=X_labelled.columns
    )

#Summary plot
'''shap.summary_plot(
    shap_values_faller,
    X_labelled,
    show=False
)
#Hack to update case on feature value label
fig = plt.gcf()
axes = fig.axes
cbar_ax = axes[-1]
cbar_ax.set_ylabel("Feature Value")

plt.title("SHAP Summary Plot for Random Forest Model")
#plt.title("SHAP Feature Impact") #Poster title
plt.xlabel("SHAP value (Impact on Predicted Fall Risk)")
#plt.xlabel("Impact on Predicted Fall Risk") #Poster label

plt.ylabel("Feature")
plt.tight_layout(pad=0.1)
plt.savefig("poster_shap_summary.svg", format="svg", bbox_inches="tight" )
plt.show()'''

#Mean importance plot
'''shap.plots.bar(
    shap_values_faller,
    show=False
)
plt.title("Random Forest SHAP Feature Importance")
plt.xlabel("Mean Absolute SHAP Value")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()'''

#Waterfall plot
#predicted_probs = final_rf_model.predict_proba(X)[:, 1]

#High risk patient
'''high_idx = np.argmax(predicted_probs)
shap.plots.waterfall(
    shap_values_faller[high_idx],
    show=False
)
plt.title("SHAP Waterfall Plot for a High-Risk Patient")
plt.tight_layout()
plt.show()'''

#Validate patient against original dataset
'''print("Highest risk patient index:", high_idx)
print("Predicted fall probability:", round(predicted_probs[high_idx], 3))'''

#Standard Clinical case (faller)
'''shap.plots.waterfall(
    shap_values_faller[19],
    show=False
)
plt.title("SHAP Waterfall Plot for a Moderate Risk Patient")
plt.tight_layout()
plt.show()'''

#print("Predicted fall probability:", round(predicted_probs[19], 3))
