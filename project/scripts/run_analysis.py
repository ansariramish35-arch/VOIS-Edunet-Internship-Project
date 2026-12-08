"""
Water Quality Prediction and Analysis
=====================================
VOIS AICTE Batch 2 (2026-27) - Major Project

Reproducible end-to-end pipeline:
  1. Load & inspect the data
  2. Clean (missing values, duplicates, dtype sanity)
  3. Visualise (class balance, distributions, correlation, boxplots)
  4. Prepare (stratified split + leakage-safe pipelines)
  5. Train & compare Logistic Regression / Decision Tree / Random Forest / Gradient Boosting
  6. Evaluate (accuracy, precision, recall, F1, ROC-AUC, confusion matrices, CV)
  7. Explain (feature importance / coefficients)
  8. Persist models + figures + metrics JSON
  9. Score a sample water reading

Author : Mohammad Ramish Ansari
AICTE  : STU6a37b4f88b1a31782035704
Email  : ansariramish35@gmail.com
"""

import json
import os
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.bbox"] = "tight"

RANDOM_STATE = 42
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data", "water_potability.csv")
FIG = os.path.join(BASE, "figures")
MODELS = os.path.join(BASE, "models")
REPORTS = os.path.join(BASE, "reports")
for d in (FIG, MODELS, REPORTS):
    os.makedirs(d, exist_ok=True)

TARGET = "Potability"
FEATURES = ["ph", "Hardness", "Solids", "Chloramines", "Sulfate",
            "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"]

log = []


def say(msg=""):
    print(msg)
    log.append(str(msg))


# ----------------------------------------------------------------------------
# 1. LOAD & INSPECT
# ----------------------------------------------------------------------------
say("=" * 74)
say("STEP 1 - LOAD & INSPECT")
say("=" * 74)
df = pd.read_csv(DATA)
say(f"Rows: {df.shape[0]}   Columns: {df.shape[1]}")
say(f"Column dtypes:\n{df.dtypes.to_string()}")

missing = df.isna().sum()
missing_pct = (missing / len(df) * 100).round(2)
miss_tbl = pd.DataFrame({"missing": missing, "percent": missing_pct})
miss_tbl = miss_tbl[miss_tbl["missing"] > 0].sort_values("missing", ascending=False)
say(f"\nMissing values:\n{miss_tbl.to_string()}")
say(f"\nDuplicate rows: {df.duplicated().sum()}")
say(f"Target balance:\n{df[TARGET].value_counts().to_string()}")
say(f"Potable share: {df[TARGET].mean()*100:.2f}%  -> mildly imbalanced (~40/60)")

say(f"\nDescriptive statistics:\n{df[FEATURES].describe().T.round(2).to_string()}")

# Physically impossible values check (domain sanity)
sanity = {
    "ph outside 0-14": int((~df["ph"].between(0, 14) & df["ph"].notna()).sum()),
    "negative values anywhere": int((df[FEATURES] < 0).sum().sum()),
}
say(f"\nDomain sanity checks: {sanity}")

# ----------------------------------------------------------------------------
# 2. CLEAN
# ----------------------------------------------------------------------------
say("\n" + "=" * 74)
say("STEP 2 - CLEAN")
say("=" * 74)

df_clean = df.copy()
before = df_clean.duplicated().sum()
df_clean = df_clean.drop_duplicates().reset_index(drop=True)
say(f"Dropped duplicated rows: {before} (remaining {len(df_clean)}).")

# Missing values -> imputed INSIDE the pipeline (median, fitted on train only)
# so that no test-set information leaks. Nothing is dropped here.
say("Missing values are handled by a SimpleImputer(strategy='median') that lives")
say("inside each scikit-learn Pipeline. It is fitted on the TRAINING fold only,")
say("so the test set never influences the imputation statistics (no leakage).")
say(f"Rows retained for modelling: {len(df_clean)}")

# ----------------------------------------------------------------------------
# 3. VISUALISE
# ----------------------------------------------------------------------------
say("\n" + "=" * 74)
say("STEP 3 - VISUALISE")
say("=" * 74)

# 3a class balance
fig, ax = plt.subplots(figsize=(6, 4))
counts = df_clean[TARGET].value_counts().sort_index()
bars = ax.bar(["Not potable (0)", "Potable (1)"], counts.values,
              color=["#c44e52", "#3d8f5f"], width=0.55)
for b, v in zip(bars, counts.values):
    ax.text(b.get_x() + b.get_width() / 2, v + 25, f"{v}\n({v/len(df_clean)*100:.1f}%)",
            ha="center", fontsize=10, fontweight="bold")
ax.set_ylabel("Number of samples")
ax.set_title("Class balance of the Potability target")
ax.set_ylim(0, counts.max() * 1.22)
fig.savefig(os.path.join(FIG, "01_class_balance.png"))
plt.close(fig)

# 3b missing values
fig, ax = plt.subplots(figsize=(7, 4))
m = df.isna().sum().sort_values(ascending=False)
m = m[m > 0]
bars = ax.bar(m.index, m.values, color="#dd8452")
for b, v in zip(bars, m.values):
    ax.text(b.get_x() + b.get_width() / 2, v + 8, f"{v}", ha="center", fontsize=9)
ax.set_ylabel("Missing count")
ax.set_title("Missing values per column (out of 3,276 rows)")
ax.tick_params(axis="x", rotation=20)
fig.savefig(os.path.join(FIG, "02_missing_values.png"))
plt.close(fig)

# 3c distributions by potability
fig, axes = plt.subplots(3, 3, figsize=(14, 10))
for ax, col in zip(axes.ravel(), FEATURES):
    sns.histplot(data=df_clean, x=col, hue=TARGET, kde=True, bins=35,
                 palette={0: "#c44e52", 1: "#3d8f5f"}, alpha=0.55, ax=ax,
                 common_norm=False, legend=False)
    ax.set_title(col, fontsize=11)
    ax.set_xlabel("")
fig.suptitle("Feature distributions by Potability (red = not potable, green = potable)",
             fontsize=13, y=1.00)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "03_feature_distributions.png"))
plt.close(fig)

# 3d correlation heatmap
fig, ax = plt.subplots(figsize=(9, 7))
corr = df_clean[FEATURES + [TARGET]].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, square=True,
            linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax)
ax.set_title("Correlation matrix (Pearson)")
fig.savefig(os.path.join(FIG, "04_correlation_heatmap.png"))
plt.close(fig)
say("Correlation with the target (sorted):")
tc = corr[TARGET].drop(TARGET).sort_values(key=abs, ascending=False)
say(tc.round(3).to_string())
say("-> All |r| values are very small (<= ~0.03): no single measurement")
say("   separates potable from non-potable water on its own.")

# 3e boxplots
fig, axes = plt.subplots(3, 3, figsize=(14, 10))
for ax, col in zip(axes.ravel(), FEATURES):
    sns.boxplot(data=df_clean, x=TARGET, y=col, hue=TARGET, ax=ax,
                palette={0: "#c44e52", 1: "#3d8f5f"}, legend=False, width=0.5)
    ax.set_title(col, fontsize=11)
    ax.set_xlabel("Potability")
fig.suptitle("Spread of each measurement per class", fontsize=13, y=1.00)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "05_boxplots_by_potability.png"))
plt.close(fig)

# ----------------------------------------------------------------------------
# 4. PREPARE
# ----------------------------------------------------------------------------
say("\n" + "=" * 74)
say("STEP 4 - PREPARE (split + leakage-safe pipelines)")
say("=" * 74)
X = df_clean[FEATURES]
y = df_clean[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)
say(f"Train: {X_train.shape[0]} rows | Test: {X_test.shape[0]} rows (80/20, stratified)")
say(f"Train class share: {y_train.value_counts(normalize=True).round(3).to_dict()}")
say(f"Test  class share: {y_test.value_counts(normalize=True).round(3).to_dict()}")

# ----------------------------------------------------------------------------
# 5. TRAIN
# ----------------------------------------------------------------------------
say("\n" + "=" * 74)
say("STEP 5 - TRAIN MODELS")
say("=" * 74)

models = {
    "Logistic Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced",
                                   random_state=RANDOM_STATE)),
    ]),
    "Decision Tree": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", DecisionTreeClassifier(max_depth=6, min_samples_leaf=20,
                                       class_weight="balanced",
                                       random_state=RANDOM_STATE)),
    ]),
    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=400, max_depth=14,
                                       min_samples_leaf=5, class_weight="balanced",
                                       n_jobs=-1, random_state=RANDOM_STATE)),
    ]),
    "Gradient Boosting": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(n_estimators=250, learning_rate=0.05,
                                           max_depth=3, random_state=RANDOM_STATE)),
    ]),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
rows, fitted, probas, cms = [], {}, {}, {}
for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    fitted[name] = pipe
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]
    probas[name] = y_prob
    cms[name] = confusion_matrix(y_test, y_pred)
    cv_f1 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1)
    cv_acc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
    rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1": f1_score(y_test, y_pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_test, y_prob),
        "CV_F1_mean": cv_f1.mean(),
        "CV_F1_std": cv_f1.std(),
        "CV_Acc_mean": cv_acc.mean(),
    })
    say(f"  trained: {name:<22} test F1 = {rows[-1]['F1']:.4f} | "
        f"CV F1 = {cv_f1.mean():.4f} +/- {cv_f1.std():.4f}")

metrics = pd.DataFrame(rows).sort_values("F1", ascending=False).reset_index(drop=True)
say("\nModel comparison (sorted by test F1):")
say(metrics.round(4).to_string(index=False))
metrics.to_csv(os.path.join(REPORTS, "model_comparison.csv"), index=False)

best_name = metrics.loc[0, "Model"]
best = fitted[best_name]
say(f"\nBest model by test F1: {best_name}")
say("\nClassification report for the best model:")
say(classification_report(y_test, best.predict(X_test),
                          target_names=["Not potable (0)", "Potable (1)"], digits=4))

# ----------------------------------------------------------------------------
# 6. EVALUATE - plots
# ----------------------------------------------------------------------------
say("\n" + "=" * 74)
say("STEP 6 - EVALUATION PLOTS")
say("=" * 74)

fig, axes = plt.subplots(2, 2, figsize=(11, 9))
for ax, (name, cm) in zip(axes.ravel(), cms.items()):
    ConfusionMatrixDisplay(cm, display_labels=["0 not potable", "1 potable"]).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(name, fontsize=11)
fig.suptitle("Confusion matrices on the held-out test set", fontsize=13, y=1.00)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "06_confusion_matrices.png"))
plt.close(fig)

melt = metrics.melt(id_vars="Model",
                    value_vars=["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"],
                    var_name="Metric", value_name="Score")
fig, ax = plt.subplots(figsize=(11, 5))
sns.barplot(data=melt, x="Model", y="Score", hue="Metric", ax=ax)
ax.set_ylim(0, 1.0)
ax.axhline(0.5, ls="--", c="grey", lw=1)
ax.text(-0.42, 0.515, "random guessing (0.5)", fontsize=8, color="grey", ha="left")
ax.set_title("Model comparison across evaluation metrics (test set)")
ax.legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12))
ax.tick_params(axis="x", rotation=10)
fig.savefig(os.path.join(FIG, "07_model_comparison.png"))
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 6))
for name, yp in probas.items():
    fpr, tpr, _ = roc_curve(y_test, yp)
    ax.plot(fpr, tpr, lw=2,
            label=f"{name} (AUC={roc_auc_score(y_test, yp):.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC=0.500)")
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_title("ROC curves - all models")
ax.legend(fontsize=8, loc="lower right")
fig.savefig(os.path.join(FIG, "08_roc_curves.png"))
plt.close(fig)

# feature importance (tree models) + coefficients (logistic)
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
rf = fitted["Random Forest"].named_steps["clf"]
gb = fitted["Gradient Boosting"].named_steps["clf"]
imp = pd.DataFrame({"Feature": FEATURES,
                    "Random Forest": rf.feature_importances_,
                    "Gradient Boosting": gb.feature_importances_}).sort_values("Random Forest")
imp.set_index("Feature")[["Random Forest", "Gradient Boosting"]].plot(
    kind="barh", ax=axes[0], color=["#3d8f5f", "#4c72b0"])
axes[0].set_title("Tree-based feature importance (Gini / split gain)")
axes[0].set_xlabel("Importance")
axes[0].legend(fontsize=8)

coef = pd.Series(fitted["Logistic Regression"].named_steps["clf"].coef_[0],
                 index=FEATURES).sort_values()
coef.plot(kind="barh", ax=axes[1], color=np.where(coef < 0, "#c44e52", "#3d8f5f"))
axes[1].set_title("Logistic Regression coefficients (scaled features)")
axes[1].set_xlabel("Coefficient (negative = lowers potability odds)")
axes[1].axvline(0, c="k", lw=0.8)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "09_feature_importance.png"))
plt.close(fig)

say("Tree importance ranking (Random Forest):")
say(imp.sort_values("Random Forest", ascending=False).round(4).to_string(index=False))

# ----------------------------------------------------------------------------
# 7. SAMPLE PREDICTION
# ----------------------------------------------------------------------------
say("\n" + "=" * 74)
say("STEP 7 - SAMPLE PREDICTION TEST")
say("=" * 74)
sample = pd.DataFrame([{
    "ph": 7.2, "Hardness": 196.0, "Solids": 20500.0, "Chloramines": 7.1,
    "Sulfate": 340.0, "Conductivity": 430.0, "Organic_carbon": 14.2,
    "Trihalomethanes": 66.0, "Turbidity": 3.9,
}])
say("Sample reading:")
say(sample.to_string(index=False))
say("")
for name, pipe in fitted.items():
    p = pipe.predict(sample)[0]
    prob = pipe.predict_proba(sample)[0]
    say(f"  {name:<22} -> class {p} ({'POTABLE' if p == 1 else 'NOT POTABLE'})"
        f"  P(potable) = {prob[1]:.3f}")

# ----------------------------------------------------------------------------
# 8. PERSIST
# ----------------------------------------------------------------------------
say("\n" + "=" * 74)
say("STEP 8 - SAVE MODELS & ARTEFACTS")
say("=" * 74)
for name, pipe in fitted.items():
    fn = name.lower().replace(" ", "_") + ".joblib"
    joblib.dump(pipe, os.path.join(MODELS, fn))
    say(f"  saved models/{fn}")
joblib.dump(best, os.path.join(MODELS, "best_model.joblib"))
joblib.dump({"features": FEATURES, "target": TARGET, "best_model": best_name,
             "test_size": 0.2, "random_state": RANDOM_STATE},
            os.path.join(MODELS, "metadata.joblib"))
say(f"  saved models/best_model.joblib  (=> {best_name})")
say("  saved models/metadata.joblib")

summary = {
    "student": {"name": "Mohammad Ramish Ansari",
                "aicte_id": "STU6a37b4f88b1a31782035704",
                "email": "ansariramish35@gmail.com",
                "programme": "VOIS AICTE Batch 2 (2026-2027)"},
    "dataset": {"rows_raw": int(df.shape[0]), "rows_after_dedup": int(len(df_clean)),
                "features": FEATURES, "missing": missing_pct.to_dict(),
                "duplicates": int(before),
                "class_counts": df_clean[TARGET].value_counts().sort_index().to_dict()},
    "evaluation": {"split": "80/20 stratified, random_state=42",
                   "cv": "5-fold stratified on training data"},
    "metrics": metrics.round(4).to_dict(orient="records"),
    "best_model": best_name,
    "sample_prediction": {n: {"class": int(p.predict(sample)[0]),
                              "p_potable": round(float(p.predict_proba(sample)[0][1]), 4)}
                          for n, p in fitted.items()},
}
with open(os.path.join(REPORTS, "metrics.json"), "w") as f:
    json.dump(summary, f, indent=2)
with open(os.path.join(REPORTS, "analysis_log.txt"), "w") as f:
    f.write("\n".join(log))
say("  saved reports/metrics.json, reports/model_comparison.csv, reports/analysis_log.txt")
say("\nDONE.")
