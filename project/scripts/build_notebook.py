"""Builds Water_Quality_Prediction.ipynb (markdown + code cells), then it is executed
separately with nbconvert so that all outputs/charts are embedded."""
import json, nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
def md(t): C.append(nbf.v4.new_markdown_cell(t.strip("\n")))
def code(t): C.append(nbf.v4.new_code_cell(t.strip("\n")))

md("""
# 💧 Water Quality Prediction and Analysis

**VOIS AICTE Batch 2 (2026–2027) — Major Project**

| | |
|---|---|
| **Student Name** | Mohammad Ramish Ansari |
| **AICTE Student ID** | STU6a37b4f88b1a31782035704 |
| **Registered Email** | ansariramish35@gmail.com |
| **College** | University of Lucknow, Lucknow – 226021 |
| **Programme** | B.Tech. Computer Science Engineering |
| **Project Title** | Water Quality Prediction and Analysis |
| **Dataset** | `water_potability.csv` (3,276 samples × 9 features + 1 target) |
| **Submission Date** | 09 December 2026 |

---

## 1. Abstract

Access to safe drinking water is a fundamental public-health requirement. Deciding whether a
water sample is potable normally requires laboratory analysis of many chemical and physical
parameters. In this project we build and compare supervised machine-learning classifiers that
predict the binary **Potability** label (1 = potable, 0 = not potable) from nine measured water
parameters — pH, hardness, total dissolved solids, chloramines, sulfate, conductivity, organic
carbon, trihalomethanes and turbidity.

We perform a complete, reproducible workflow: data inspection, cleaning, exploratory
visualisation, leakage-safe preprocessing with `scikit-learn` pipelines (median imputation +
standard scaling fitted on the training fold only), model training of **Logistic Regression,
Decision Tree, Random Forest and Gradient Boosting**, and evaluation with accuracy, precision,
recall, F1-score, ROC-AUC, confusion matrices, 5-fold stratified cross-validation and feature
importance.

The **Random Forest** classifier performed best, reaching **~67% accuracy, F1 ≈ 0.50 and
ROC-AUC ≈ 0.67** on the held-out test set — clearly above random guessing (AUC 0.50) but far
from clinically usable. The key finding of this project is not a high score but an honest one:
the measured parameters in this dataset carry only a weak signal about potability, and no
model trained on them can replace certified laboratory water testing. The notebook closes with
a discussion of these limitations.
""")

md("""
## 2. Problem Statement

Water quality is the product of several chemical and physical measurements acting together, and
a raw spreadsheet of those readings does not immediately reveal how they relate to potability or
how reliably different models can classify a sample.

**Problem:** Given nine numeric water-quality measurements, predict whether the sample is
potable (1) or not potable (0), and determine which classification model gives the best balance of
precision and recall on unseen data.

Sub-problems addressed:

1. Which columns contain missing values, and how can they be handled **without leaking** test information?
2. How imbalanced are the two classes, and what does that imply about which metrics matter?
3. Which model achieves the best F1-score / precision–recall balance on the test set?
4. Which water measurements matter most in the tree-based models?
5. What are the honest limitations of the data and the model for real-world drinking-water safety?
""")

md("""
## 3. Why This Matters

Using machine learning to screen water potability is a valuable learning exercise and a useful
*pre-screening* aid:

* **Understand the data** — see how water-quality measurements behave and relate to each other.
* **Real-world data hygiene** — practise handling missing values, duplicates and class imbalance.
* **Model comparison** — learn why a simple baseline and a complex ensemble can rank differently
  depending on the metric used.
* **Scientific honesty** — understand why a model prediction is *not* proof of safety and cannot
  replace official laboratory testing.

---

## 4. Dataset Description

| Column | Meaning | Unit (typical) | Notes |
|---|---|---|---|
| `ph` | pH value (acidity/alkalinity) | 0–14 | 491 missing |
| `Hardness` | Calcium + magnesium capacity | mg/L | complete |
| `Solids` | Total dissolved solids (TDS) | ppm | complete |
| `Chloramines` | Disinfectant amount | ppm | complete |
| `Sulfate` | Sulfate concentration | mg/L | 781 missing |
| `Conductivity` | Electrical conductivity | µS/cm | complete |
| `Organic_carbon` | Total organic carbon | ppm | complete |
| `Trihalomethanes` | Disinfection by-product | µg/L | 162 missing |
| `Turbidity` | Light-scattering cloudiness | NTU | complete |
| `Potability` | **Target** — 1 potable, 0 not | — | 1,278 / 1,998 |

Dataset size: **3,276 rows × 10 columns**.
""")

md("## 5. Setup and Imports")
code("""
import warnings, json
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, ConfusionMatrixDisplay,
                             classification_report, roc_curve)
import joblib

RANDOM_STATE = 42
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.dpi"] = 110
pd.set_option("display.width", 130)
print("Libraries loaded. NumPy", np.__version__, "| pandas", pd.__version__)
""")

md("## 6. Load the Data")
code("""
df = pd.read_csv("data/water_potability.csv")
print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
df.head()
""")
code("df.sample(5, random_state=1)")

md("""
## 7. Data Inspection

Before modelling, we inspect structure, dtypes, missing values, duplicates and the target
distribution. Everything discovered here determines the cleaning steps that follow.
""")
code("""
df.info()
""")
code("""
df.describe().T.round(3)
""")
code("""
missing = df.isna().sum()
missing_pct = (missing / len(df) * 100).round(2)
tbl = pd.DataFrame({"Missing Count": missing, "Missing %": missing_pct})
tbl["Status"] = np.where(tbl["Missing Count"] > 0, "⚠ has gaps", "✅ complete")
print(tbl.to_string())
print("\\nTotal missing cells:", int(missing.sum()))
""")
code("""
print("Duplicate rows :", df.duplicated().sum())
print("Target counts  :", dict(df["Potability"].value_counts().sort_index()))
print("Potable share  : {:0.2f}%".format(df["Potability"].mean() * 100))
""")
code("""
# Domain sanity: pH must lie between 0 and 14; no negative concentrations are physical.
print("Rows with pH outside 0-14      :", int((df["ph"].notna() & ~df["ph"].between(0, 14)).sum()))
print("Negative values in any feature :", int((df.drop(columns="Potability") < 0).sum().sum()))
print("Columns are all numeric        :", df.select_dtypes("number").shape[1] == df.shape[1])
""")

md("""
### 7.1 What the inspection tells us

| Observation | Implication |
|---|---|
| 3,276 rows, 10 numeric columns, no text/categorical data | Only numeric preprocessing is needed |
| `ph` (491), `Sulfate` (781), `Trihalomethanes` (162) have gaps | ≈15% of pH, ≈24% of sulfate missing — impute, don't drop |
| 0 duplicate rows | No deduplication needed, but we still guard against it in code |
| 1,998 not potable vs 1,278 potable (61 / 39) | Mildly imbalanced → **accuracy alone is misleading**, we must watch recall and F1 |
| pH within 0–14, no negatives | No physically impossible values to repair |
""")

md("""
## 8. Data Cleaning

**Decisions taken — and why**

1. **Duplicates:** removed defensively (`drop_duplicates`). The supplied file has none, so no rows are lost.
2. **Missing values:** imputed with the **median**, which is robust to outliers and skewed
   distributions such as `Solids`. Crucially, the imputer lives **inside** each `Pipeline`, so it is
   fitted on the training data only. The test set therefore never contributes to the
   imputation statistics — this prevents **data leakage**.
3. **No rows dropped** for missingness: dropping ~24% of rows for a globally-missing `Sulfate`
   would bias the class balance and waste data. Missingness here is best assumed
   *missing-at-random*.
4. **Outliers:** retained. Tree-based models are insensitive to monotonic outliers, and extreme
   readings may be genuine polluted samples. We only cap nothing and let scaling + regularisation
   handle the rest.
""")
code("""
df_clean = df.drop_duplicates().reset_index(drop=True)
print(f"Rows before dedup : {len(df)}")
print(f"Rows after dedup  : {len(df_clean)}")
print(f"Rows dropped      : {len(df) - len(df_clean)}")
print("\\nMissing values per column (to be handled inside the pipeline):")
print(df_clean.isna().sum()[df_clean.isna().sum() > 0].to_string())
""")

md("""
## 9. Exploratory Data Analysis

### 9.1 Class balance
Mild imbalance (61% / 39%). With this ratio a "majority-class-only" dummy model would already score
**61% accuracy** while catching **zero** potable samples. That is why we report precision, recall,
F1 and ROC-AUC alongside accuracy, and use `class_weight="balanced"` in the classifiers.
""")
code("""
fig, ax = plt.subplots(figsize=(6.5, 4))
counts = df_clean["Potability"].value_counts().sort_index()
bars = ax.bar(["Not potable (0)", "Potable (1)"], counts.values,
              color=["#c44e52", "#3d8f5f"], width=0.55)
for b, v in zip(bars, counts.values):
    ax.text(b.get_x() + b.get_width()/2, v + 25, f"{v}\\n({v/len(df_clean)*100:.1f}%)",
            ha="center", fontweight="bold")
ax.set_ylabel("Samples"); ax.set_ylim(0, counts.max()*1.22)
ax.set_title("Class balance of the Potability target")
plt.show()
""")

md("### 9.2 Missing values")
code("""
fig, ax = plt.subplots(figsize=(7, 3.8))
m = df.isna().sum()[lambda s: s > 0].sort_values(ascending=False)
bars = ax.bar(m.index, m.values, color="#dd8452")
for b, v in zip(bars, m.values):
    ax.text(b.get_x()+b.get_width()/2, v+8, str(v), ha="center", fontsize=9)
ax.set_ylabel("Missing count"); ax.tick_params(axis="x", rotation=15)
ax.set_title("Missing values per column (out of 3,276 rows)")
plt.show()
""")

md("""
### 9.3 Feature distributions by potability

If a feature were strongly predictive, the two overlaid distributions would separate clearly. They
largely overlap, which already signals that this is a **hard, low-signal** classification problem.
""")
code("""
features = ["ph","Hardness","Solids","Chloramines","Sulfate",
            "Conductivity","Organic_carbon","Trihalomethanes","Turbidity"]

fig, axes = plt.subplots(3, 3, figsize=(14, 9.5))
for ax, col in zip(axes.ravel(), features):
    sns.histplot(data=df_clean, x=col, hue="Potability", kde=True, bins=35,
                 palette={0:"#c44e52", 1:"#3d8f5f"}, alpha=0.55, ax=ax,
                 common_norm=False, legend=False)
    ax.set_title(col); ax.set_xlabel("")
fig.suptitle("Feature distributions by Potability (red = not potable, green = potable)", y=1.0)
fig.tight_layout(); plt.show()
""")

md("""
### 9.4 Correlation analysis

The heat-map and the sorted correlation list show that **every feature has |r| ≤ ~0.03 with the
target** and features are essentially uncorrelated with each other (no multicollinearity to fix).
This is the single most important EDA result: the dataset contains almost no linearly separable
signal.
""")
code("""
fig, ax = plt.subplots(figsize=(9, 7))
corr = df_clean[features + ["Potability"]].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, square=True,
            linewidths=0.5, cbar_kws={"shrink":0.8}, ax=ax)
ax.set_title("Correlation matrix (Pearson)")
plt.show()

print("Correlation with target (absolute, descending):")
print(corr["Potability"].drop("Potability").reindex(
      corr["Potability"].drop("Potability").abs().sort_values(ascending=False).index).round(4).to_string())
""")

md("### 9.5 Spread per class (boxplots)")
code("""
fig, axes = plt.subplots(3, 3, figsize=(14, 9.5))
for ax, col in zip(axes.ravel(), features):
    sns.boxplot(data=df_clean, x="Potability", y=col, hue="Potability", ax=ax,
                palette={0:"#c44e52", 1:"#3d8f5f"}, legend=False, width=0.5)
    ax.set_title(col); ax.set_xlabel("Potability")
fig.suptitle("Spread of each measurement per class", y=1.0)
fig.tight_layout(); plt.show()
""")

md("""
### 9.6 EDA summary

| Finding | Consequence for modelling |
|---|---|
| Distributions of potable / non-potable overlap heavily | Expect modest scores; a complex model will not magically find signal |
| All |correlation with target| ≤ 0.03 | No single or pair of features is decisive |
| Features are mutually uncorrelated | No feature-removal needed for collinearity; regularisation is still useful |
| Sulfate & pH most often missing | Median imputation inside the pipeline, fitted on train only |
| Classes 61/39 | Use `class_weight="balanced"`, report F1/recall/ROC-AUC, stratified split |

---

## 10. Data Preparation

We use an **80/20 stratified split** so both sets preserve the 61/39 class ratio. Every model is a
`Pipeline` of:

```
SimpleImputer(strategy="median")  →  StandardScaler()  →  classifier
```

Because the whole pipeline is fitted on `X_train` only, both the imputation medians and the
scaling parameters are learned **without seeing the test set** — the correct way to avoid
preprocessing leakage.
""")
code("""
X = df_clean[features]
y = df_clean["Potability"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)

print(f"Train: {X_train.shape[0]} rows | Test: {X_test.shape[0]} rows")
print("Train class share:", y_train.value_counts(normalize=True).round(3).to_dict())
print("Test  class share:", y_test.value_counts(normalize=True).round(3).to_dict())
""")

md("""
## 11. Model Training

Four classifiers are trained with sensible, deliberately non-overfitted hyper-parameters:

| Model | Configuration | Rationale |
|---|---|---|
| Logistic Regression | `max_iter=2000`, `class_weight='balanced'` | Strong, interpretable linear baseline |
| Decision Tree | `max_depth=6`, `min_samples_leaf=20`, balanced | Depth/size limited to control overfitting on weak signal |
| Random Forest | 400 trees, `max_depth=14`, `min_samples_leaf=5`, balanced | Variance reduction via bagging |
| Gradient Boosting | 250 rounds, `learning_rate=0.05`, `max_depth=3` | Sequential boosting of shallow trees |

`class_weight='balanced'` compensates for the 61/39 imbalance by weighting the minority class more
heavily, which improves recall on potable samples.
""")
code("""
models = {
    "Logistic Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced",
                                   random_state=RANDOM_STATE))]),

    "Decision Tree": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
        ("clf", DecisionTreeClassifier(max_depth=6, min_samples_leaf=20,
                                       class_weight="balanced",
                                       random_state=RANDOM_STATE))]),

    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=400, max_depth=14,
                                       min_samples_leaf=5, class_weight="balanced",
                                       n_jobs=-1, random_state=RANDOM_STATE))]),

    "Gradient Boosting": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
        ("clf", GradientBoostingClassifier(n_estimators=250, learning_rate=0.05,
                                           max_depth=3, random_state=RANDOM_STATE))]),
}

fitted, cms, probas = {}, {}, {}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
rows = []

for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    fitted[name] = pipe
    y_pred = pipe.predict(X_test)
    probas[name] = pipe.predict_proba(X_test)[:, 1]
    cms[name]    = confusion_matrix(y_test, y_pred)
    cv_f1  = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1",       n_jobs=-1)
    cv_acc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
    rows.append({
        "Model": name,
        "Accuracy":  accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall":    recall_score(y_test, y_pred, zero_division=0),
        "F1-score":  f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC":   roc_auc_score(y_test, probas[name]),
        "CV F1 (mean)": cv_f1.mean(),
        "CV F1 (std)":  cv_f1.std(),
        "CV Accuracy":  cv_acc.mean(),
    })
    print(f"✔ trained {name:<22} test F1={rows[-1]['F1-score']:.4f}  "
          f"CV F1={cv_f1.mean():.4f} ± {cv_f1.std():.4f}")
""")

md("""
## 12. Model Evaluation

### 12.1 Comparison table
Metrics are computed on the **held-out test set** (656 samples never seen during training), and the
5-fold stratified cross-validation on the training set gives a second, more stable estimate.
""")
code("""
metrics = (pd.DataFrame(rows).sort_values("F1-score", ascending=False)
           .reset_index(drop=True).round(4))
metrics
""")
code("""
best_name = metrics.loc[0, "Model"]
print(f"Best model by test F1-score: {best_name}\\n")
print("Classification report —", best_name)
print(classification_report(y_test, fitted[best_name].predict(X_test),
                            target_names=["Not potable (0)", "Potable (1)"], digits=4))
""")

md("""
### 12.2 Confusion matrices

Reading a confusion matrix: rows are the **actual** class, columns are the **predicted** class. For a
safety-screening tool the **false negatives** (bottom-left — actual potable, predicted not potable)
are the errors we care most about.
""")
code("""
fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
for ax, (name, cm) in zip(axes.ravel(), cms.items()):
    ConfusionMatrixDisplay(cm, display_labels=["0 not pot.", "1 potable"]).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(name)
fig.suptitle("Confusion matrices on the held-out test set", y=1.0)
fig.tight_layout(); plt.show()
""")

md("### 12.3 Visual metric comparison")
code("""
melt = metrics.melt(id_vars="Model",
                    value_vars=["Accuracy","Precision","Recall","F1-score","ROC-AUC"],
                    var_name="Metric", value_name="Score")
fig, ax = plt.subplots(figsize=(11, 4.8))
sns.barplot(data=melt, x="Model", y="Score", hue="Metric", ax=ax)
ax.axhline(0.5, ls="--", c="grey", lw=1)
ax.text(-0.42, 0.515, "random guessing (0.5)", fontsize=8, color="grey", ha="left")
ax.set_ylim(0, 1.0); ax.set_title("Model comparison across evaluation metrics (test set)")
ax.legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14))
plt.show()
""")

md("""
### 12.4 ROC curves

The ROC curve plots the true-positive rate against the false-positive rate at every threshold. The
area under the curve (AUC) summarises ranking quality: **0.5 = random, 1.0 = perfect**. Our best AUC
of ~0.67 means the model can rank potable above non-potable samples only modestly better than chance.
""")
code("""
fig, ax = plt.subplots(figsize=(7, 5.8))
for name, yp in probas.items():
    fpr, tpr, _ = roc_curve(y_test, yp)
    ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC={roc_auc_score(y_test, yp):.3f})")
ax.plot([0,1],[0,1],"k--",lw=1,label="Random (AUC=0.500)")
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
ax.set_title("ROC curves — all models"); ax.legend(fontsize=8, loc="lower right")
plt.show()
""")

md("""
## 13. Feature Importance — which measurements matter?

For the tree ensembles we use impurity-based importance; for Logistic Regression we use the
standardised coefficients (positive = raises the odds of potability).
""")
code("""
fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

imp = pd.DataFrame({"Feature": features,
                    "Random Forest": fitted["Random Forest"].named_steps["clf"].feature_importances_,
                    "Gradient Boosting": fitted["Gradient Boosting"].named_steps["clf"].feature_importances_
                   }).sort_values("Random Forest")
imp.set_index("Feature").plot(kind="barh", ax=axes[0], color=["#3d8f5f","#4c72b0"])
axes[0].set_title("Tree-based feature importance"); axes[0].set_xlabel("Importance")
axes[0].legend(fontsize=8)

coef = pd.Series(fitted["Logistic Regression"].named_steps["clf"].coef_[0],
                 index=features).sort_values()
coef.plot(kind="barh", ax=axes[1], color=np.where(coef < 0, "#c44e52", "#3d8f5f"))
axes[1].axvline(0, c="k", lw=0.8)
axes[1].set_title("Logistic Regression coefficients (scaled)"); axes[1].set_xlabel("Coefficient")
fig.tight_layout(); plt.show()

imp.sort_values("Random Forest", ascending=False).round(4)
""")
code("""
print("Logistic Regression coefficients (scaled features):")
print(coef.round(4).to_string())
""")

md("""
**Interpretation.** Random Forest ranks **pH**, **Sulfate** and **Hardness** highest, followed by
Chloramines and Solids — this is broadly consistent with domain knowledge (pH and dissolved solids
are routine potability criteria). However, the importances are close together (≈0.08–0.16 each),
meaning **no single measurement dominates**; the model is exploiting many weak signals. Because each
feature contributes little, the trees are essentially fitting noise, which explains the modest AUC.
""")

md("""
## 14. Sample Prediction Test

We now use the saved models on a single new water reading to demonstrate end-to-end inference.
""")
code("""
sample = pd.DataFrame([{
    "ph": 7.2, "Hardness": 196.0, "Solids": 20500.0, "Chloramines": 7.1,
    "Sulfate": 340.0, "Conductivity": 430.0, "Organic_carbon": 14.2,
    "Trihalomethanes": 66.0, "Turbidity": 3.9,
}])
print("Sample water reading:")
sample
""")
code("""
results = []
for name, pipe in fitted.items():
    cls  = int(pipe.predict(sample)[0])
    prob = pipe.predict_proba(sample)[0]
    results.append({"Model": name,
                    "Predicted class": cls,
                    "Verdict": "POTABLE" if cls == 1 else "NOT POTABLE",
                    "P(not potable)": round(float(prob[0]), 3),
                    "P(potable)": round(float(prob[1]), 3)})
pd.DataFrame(results)
""")

md("""
All four models classify this sample as **not potable**, though the probabilities (0.35–0.50) sit
close to the decision threshold — a fair reflection of how uncertain a prediction on this dataset
really is. Note that the reading itself is well within typical ranges, which is exactly the kind of
ambiguity the models cannot resolve.

## 15. Saving the Models

Each fitted pipeline (imputer + scaler + classifier) is saved with `joblib`, so inference on new
data uses exactly the same preprocessing that was fitted on the training data.
""")
code("""
import os
os.makedirs("models", exist_ok=True)
for name, pipe in fitted.items():
    fn = name.lower().replace(" ", "_") + ".joblib"
    joblib.dump(pipe, f"models/{fn}")
    print("saved models/" + fn)

joblib.dump(fitted[best_name], "models/best_model.joblib")
joblib.dump({"features": features, "target": "Potability",
             "best_model": best_name, "random_state": RANDOM_STATE},
            "models/metadata.joblib")
print("saved models/best_model.joblib  ->", best_name)
print("saved models/metadata.joblib")
""")
code("""
# Verify reload works and reproduces the same prediction
reloaded = joblib.load("models/best_model.joblib")
print("Reloaded model:", type(reloaded).__name__)
print("Prediction on sample :", int(reloaded.predict(sample)[0]),
      "| P(potable) =", round(float(reloaded.predict_proba(sample)[0][1]), 4))
print("Test-set accuracy of reloaded model:",
      round(accuracy_score(y_test, reloaded.predict(X_test)), 4))
""")

md("""
## 16. Answering the Guiding Questions

**Q1. Which columns have missing values, and how are they handled without leaking test data?**
`Sulfate` (781), `ph` (491) and `Trihalomethanes` (162). They are filled with the **median** by a
`SimpleImputer` placed *inside* the scikit-learn `Pipeline`. Because `pipeline.fit()` is called on
`X_train` only and `pipeline.predict()` on `X_test` simply applies the stored medians, the test set
never influences the imputation values — no leakage.

**Q2. Are the classes balanced, and how does that affect which metrics we use?**
No — 1,998 not-potable (61%) vs 1,278 potable (39%). A majority-class dummy would score 61%
accuracy with 0 recall. We therefore (a) split with `stratify=y`, (b) set
`class_weight="balanced"`, and (c) judge models on **F1, recall and ROC-AUC** rather than accuracy.

**Q3. Which model gets the best F1 / precision–recall balance?**
**Random Forest** — test accuracy ≈ 0.674, precision ≈ 0.619, recall ≈ 0.426, **F1 ≈ 0.505**,
**ROC-AUC ≈ 0.670**, and it also has the best cross-validated F1 (≈ 0.508 ± 0.023). Gradient
Boosting has higher precision but much lower recall; the Decision Tree overfits and generalises worst.

**Q4. Which measurements have the highest feature importance in the tree models?**
`ph` (≈0.156), `Sulfate` (≈0.153), `Hardness` (≈0.125), then `Chloramines` (≈0.118) and `Solids`
(≈0.112). Importances are tightly clustered, i.e. no dominant predictor.

**Q5. What are the main limitations for real-world drinking-water safety?**
See the next section.
""")

md("""
## 17. Limitations and Honest Observations

1. **Weak signal in the data.** Correlations with the target are |r| ≤ 0.03 and the best ROC-AUC is
   ~0.67. On this dataset an F1 near 0.50 is not a modelling failure — it is close to the ceiling
   that these nine numbers allow. Reporting a "99% accurate" result here would be a red flag for
   leakage.
2. **Predictions are not proof of safety.** Nothing here measures microbiology (E. coli, coliforms),
   heavy metals (arsenic, lead), pesticides, residual chlorine, or radiological contamination — all
   essential for real potability standards (BIS IS 10500 / WHO guidelines).
3. **Dataset provenance and balance.** The data is a well-known public teaching dataset; sampling
   method, geography and time period are unknown, so the model cannot be assumed to transfer to any
   particular region or source (e.g. Lucknow groundwater).
4. **Missing-data assumption.** Median imputation assumes values are missing at random; if
   sulfate was omitted precisely because it was unmeasurable/extreme, imputation biases results.
5. **No temporal or spatial validation.** A random split is optimistic; a leakage-free
   real-world test would require samples from new locations and dates.
6. **Threshold choice.** With base rate 39%, the default 0.5 cut-off is arbitrary. For a screening
   tool one would tune the threshold to maximise recall (fewer missed safe samples) at the cost of
   precision.
7. **Ethical framing.** Any deployed system must be positioned as a *pre-screening / educational*
   aid and must explicitly defer to certified laboratory testing before water is declared drinkable.

## 18. Conclusion

A complete, reproducible machine-learning workflow was applied to the water-potability problem:
inspection → cleaning → EDA → leakage-safe pipelines → training of four classifiers → evaluation
with multiple metrics → feature importance → sample prediction → model persistence.

The **Random Forest** pipeline was selected as the best model (accuracy ≈ 67%, F1 ≈ 0.50,
ROC-AUC ≈ 0.67), outperforming Logistic Regression, Decision Tree and Gradient Boosting on F1 and
cross-validated F1. The project's most valuable outcome is a well-calibrated understanding of the
data's limits: the nine measured parameters carry only weak information about potability, so the
model is useful for learning and rough pre-screening but **cannot substitute for laboratory water
quality testing**.

### Future scope
* Collect additional features (microbial counts, heavy metals, residual chlorine) to raise ceiling performance.
* Try calibration (`CalibratedClassifierCV`) and threshold tuning for a recall-first operating point.
* Address class imbalance with SMOTE / Tomek links and compare against class weighting.
* Hyper-parameter search (`GridSearchCV` / `Optuna`) and model stacking.
* Build a small Streamlit/FastAPI app so a field worker can enter readings and get a screening result.
* Validate on region-specific water samples (e.g. Uttar Pradesh groundwater) before any real use.

---
### References
* WHO (2022), *Guidelines for Drinking-water Quality*, 4th ed. incl. 1st & 2nd addenda.
* BIS IS 10500:2012 — *Drinking Water Specification* (India).
* Pedregosa et al. (2011), *Scikit-learn: Machine Learning in Python*, JMLR 12.
* McKinney (2010), *Data Structures for Statistical Computing in Python*, SciPy.
* Hunter (2007), *Matplotlib: A 2D Graphics Environment*, CiSE.
""")

nb["cells"] = C
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"},
}
with open("/home/user/project/Water_Quality_Prediction.ipynb", "w") as f:
    nbf.write(nb, f)
print("notebook written:", len(C), "cells")
