import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mannwhitneyu, chi2_contingency


#Load data
df = pd.read_csv("../Raw Data/dataset_model_v1.csv")
pd.set_option("display.max_columns", None)

#General data structure checks
'''
print(df.head())
("shape",df.shape)
print("columns",df.columns)
Data type and blank checks
print("info", df.info())
print("Blank check", df.isna().sum())
Class balance check
print(df["faller"].value_counts())
'''

#Summary stats for continuous variables
#print(df[["age", "va_best_recorded", "va_worst_recorded"]].describe())

#VA Types
'''df_melted = df.melt(
    value_vars=["va_best_recorded", "va_worst_recorded"],
    var_name="VA_type",
    value_name="VA"
)

plt.xticks([0,1], ["Best Recorded VA", "Worst Recorded VA"])
sns.boxplot(x="VA_type", y="VA", hue="VA_type", data=df_melted, width=0.4, palette="viridis", legend=False) #hue and legend=false assigned as using palette without hue is being depreciated
plt.xlabel("VA Measures")
plt.ylabel("VA (logMAR)")
plt.title("Distribution of Visual Acuity (VA) Measures")
plt.tight_layout()
plt.show()
'''

#Age
'''sns.boxplot(x=df["age"], width=0.4, palette="viridis")
plt.title("Distribution of Age")
plt.xlabel("Age (Years)")
plt.tight_layout()
plt.show()'''
#Histogram for better visibility
'''sns.histplot(df["age"], bins=19, kde=True) # square root rule for bins
plt.title("Distribution of Age")
plt.xlabel("Age (Years)")
plt.show()'''
#Investigating bimodality between fall groups
'''sns.histplot(data=df, x="age", hue="faller", bins=19, kde=True)
plt.title("Age Distribution by Fall Status")
plt.xlabel("Age (Years)")
plt.ylabel("Count")
plt.legend(labels=["Non-faller", "Faller"])
plt.show()'''

#Compare continuous variables by fall group
continuous_vars = ["age", "va_best_recorded", "va_worst_recorded"]
summary = df.groupby("faller")[continuous_vars].agg([
    "mean",
    "std",
    "median",
    "min",
    "max",
    lambda x: x.quantile(0.25),
    lambda x: x.quantile(0.75)
])
summary = summary.round(3)
print(summary)

#Binary variables by group
'''binary_cols = [
    "stroke_indicated",
    "diabetes_indicated",
    "type2_flag",
    "glaucoma_indicated",
    "polypharmacy_indicated",
    "central_vf_pathology",
    "peripheral_vf_pathology",
    "any_vf_pathology",
    "sex"
]
mean_binary_vars = df.groupby("faller")[binary_cols].mean()
print("Mean Binary", mean_binary_vars)'''

#Severities by group
'''percentage_dr_severity = pd.crosstab(df["dr_severity"], df["faller"],normalize="index")
percentage_arm_severity = pd.crosstab(df["arm_severity"], df["faller"],normalize="index")
percentage_cataract_severity = pd.crosstab(df["cataract_severity"], df["faller"],normalize="index")

print(percentage_dr_severity)
print(percentage_arm_severity)
print(percentage_cataract_severity)'''

#Plots for potential high signal variables

#Overrides for poster. Might keep for main write-up
'''plt.rcParams.update({
    "font.size": 14,
    "axes.titlesize": 18,
    "axes.labelsize": 15,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 10
})'''

#Age vs Faller
'''
sns.boxplot(x="faller", y="age", data=df, width=0.4, palette="viridis")
plt.xticks(ticks=[0,1], labels=["Non-faller", "Faller"])
plt.xlabel("Fall Status")
plt.ylabel("Age (Years)")
plt.title("Age by Fall Status")
plt.show()
'''

#VAs vs Faller
'''
df_melted = df.melt(
    id_vars="faller",
    value_vars=["va_best_recorded", "va_worst_recorded"],
    var_name="VA_type",
    value_name="VA"
)

plt.xticks(ticks=[0,1], labels=["Non-faller", "Faller"])
sns.boxplot(x="faller", y="VA", hue="VA_type", data=df_melted, width=0.4, palette="viridis")
plt.xlabel("Fall Status")
plt.ylabel("VA (logMAR)")
handles, labels = plt.gca().get_legend_handles_labels()
legend = plt.legend(handles, ["Best VA", "Worst VA"], title="Recorded VA", borderpad=1)
legend.get_frame().set_facecolor("#f9f9f9")
legend.get_frame().set_edgecolor("black")
plt.title("Comparison of Visual Acuity (VA) by Fall Status")
plt.tight_layout()
plt.show()
'''
# VA vs Faller (Best VA only)
plt.figure(figsize=(6, 5))
sns.boxplot(x="faller", y="va_best_recorded", data=df, width=0.4, color=plt.cm.viridis(0.5))
plt.xticks([0, 1], ["Non-Faller", "Faller"])
plt.title("Best Visual Acuity by Fall Status")
plt.xlabel("Fall Status")
plt.ylabel("Best Visual Acuity (LogMAR)")
plt.tight_layout()
plt.savefig("va_best_vs_faller.svg", format="svg", bbox_inches="tight")
plt.show()

#VF Pathology vs Falls
'''sns.countplot(x="any_vf_pathology", hue="faller", data=df, width=0.4, palette="viridis")
plt.xlabel("Visual Field Affecting Pathology")
plt.ylabel("Count")
plt.xticks(ticks=[0,1], labels=["Absent", "Present"])
handles, labels = plt.gca().get_legend_handles_labels()
legend = plt.legend(handles, ["Non-faller", "Faller"], title="Fall Status", borderpad=1, loc="upper center")
legend.get_frame().set_facecolor("#f9f9f9")
legend.get_frame().set_edgecolor("black")
plt.title("Visual Field Pathology by Fall Status")
plt.show()'''

'''df_vf = df.melt(id_vars="faller", value_vars=["central_vf_pathology", "peripheral_vf_pathology"], var_name="VF_type", value_name="VF_present")
df_vf["VF_type"] = df_vf["VF_type"].str.replace("_vf_pathology", "").str.title()
sns.countplot(data=df_vf[df_vf["VF_present"] == 1], x="VF_type", hue="faller", palette="viridis")
plt.xlabel("Visual Field Pathology (Type)")
plt.ylabel("Count")
plt.xticks(ticks=[0,1], labels=["Central", "Peripheral"])
handles, labels = plt.gca().get_legend_handles_labels()
legend = plt.legend(handles, ["Non-faller", "Faller"], title="Fall Status", borderpad=1, loc="upper center", bbox_to_anchor=(0.6, 1.0))
legend.get_frame().set_facecolor("#f9f9f9")
legend.get_frame().set_edgecolor("black")
plt.title("Type of Visual Field Pathology by Fall Status")
plt.show()'''

#Glaucoma by Falls
'''sns.countplot(x='glaucoma_indicated', hue='faller', data=df, width=0.4, palette="viridis")
plt.xlabel("Glaucoma (Indicated)")
plt.ylabel("Count")
plt.xticks(ticks=[0,1], labels=["Absent", "Present"])
handles, labels = plt.gca().get_legend_handles_labels()
legend = plt.legend(handles, ["Non-faller", "Faller"], title="Fall Status", borderpad=1, loc="upper center")
legend.get_frame().set_facecolor("#f9f9f9")
legend.get_frame().set_edgecolor("black")
plt.title("Glaucoma (Indicated) by Fall Status")
plt.show()'''

#Polypharmacy by Falls
'''sns.countplot(x="polypharmacy_indicated", hue="faller", data=df, width=0.4, palette="viridis")
plt.xlabel("Polypharmacy (Indicated)")
plt.ylabel("Count")
plt.xticks(ticks=[0,1], labels=["Absent", "Present"])
handles, labels = plt.gca().get_legend_handles_labels()
legend = plt.legend(handles, ["Non-faller", "Faller"], title="Fall Status", borderpad=1, loc="upper center")
legend.get_frame().set_facecolor("#f9f9f9")
legend.get_frame().set_edgecolor("black")
plt.title("Polypharmacy (Indicated) by Fall Status")
plt.show()'''

#DR by Falls
'''sns.countplot(x="dr_severity", hue="faller", data=df, width=0.4, palette="viridis")
plt.xlabel("Diabetic Retinopathy (Severity)", labelpad=10)
plt.ylabel("Count")
plt.xticks(ticks=[0,1,2,3], labels=["Absent", "Background", "Pre-proliferative", "Proliferative"])
handles, labels = plt.gca().get_legend_handles_labels()
legend = plt.legend(handles, ["Non-faller", "Faller"], title="Fall Status", borderpad=1, loc="upper center")
legend.get_frame().set_facecolor("#f9f9f9")
legend.get_frame().set_edgecolor("black")
plt.title("Diabetic Retinopathy (Severity) by Fall Status")
plt.show()'''

#Fall location
'''df_loc = pd.read_csv("../Raw Data/fall_location_data.csv")
df_loc = df_loc.sort_values(by="Count", ascending=False)
plt.figure(figsize=(10, 6))
sns.barplot(data=df_loc, x="Location", y="Count", palette="viridis")
plt.xticks(rotation=45, ha="right")
plt.xlabel("Fall Location")
plt.ylabel("Count")
plt.title("Distribution of Fall Locations")
plt.tight_layout()
plt.show()'''

#Feature Selection
'''results = []
#Mann-Whitney
continuous_vars = ["age", "va_best_recorded", "va_worst_recorded"]

for col in continuous_vars:
    group0 = df[df["faller"] == 0][col]
    group1 = df[df["faller"] == 1][col]

    stat, p = mannwhitneyu(group0, group1)

    results.append({"variable": col, "test": "Mann-Whitney U", "p_value": p })
#Chi-square
categorical_vars = [
    "glaucoma_indicated",
    "polypharmacy_indicated",
    "stroke_indicated",
    "diabetes_indicated",
    "type2_flag",
    "central_vf_pathology",
    "peripheral_vf_pathology",
    "any_vf_pathology",
    "sex",
    "dr_severity",
    "arm_severity",
    "cataract_severity"
]

for col in categorical_vars:
    table = pd.crosstab(df[col], df["faller"])
    chi2, p, dof, expected = chi2_contingency(table)

    results.append({"variable": col, "test": "Chi-square", "p_value": p})

#Convert to df
results_df = pd.DataFrame(results)
#Sort by p-value
results_df = results_df.sort_values(by="p_value")
print(results_df)
'''

#Multicollinearity test
'''df_corr = df.drop(columns=["ID", "faller"]) # Excluded to reduce noise
plt.figure(figsize=(8,6))
sns.heatmap(df_corr.corr(), annot=True, cmap="coolwarm", center=0)
plt.xticks(rotation=45, ha="right")
plt.title("Correlation Matrix of Predictors")
plt.tight_layout()
plt.show()'''
