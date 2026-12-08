# 💧 Water Quality Prediction and Analysis

**VOIS AICTE Batch 2 (2026–2027) — Major Project**

| | |
|---|---|
| **Student** | Mohammad Ramish Ansari |
| **AICTE Student ID** | `STU6a37b4f88b1a31782035704` |
| **Registered Email** | ansariramish35@gmail.com |
| **College** | University of Lucknow, Lucknow – 226021 |
| **Programme** | B.Tech. Computer Science Engineering |
| **Project** | Water Quality Prediction and Analysis |
| **Dataset** | `data/water_potability.csv` — 3,276 samples × 9 features + target |
| **Best Model** | Random Forest — Acc **0.674** · F1 **0.505** · ROC-AUC **0.670** |

A complete, reproducible machine-learning study that predicts whether a water sample is
**potable (1)** or **not potable (0)** from nine physicochemical measurements.

---

## 1. Problem Statement

Water potability is the product of nine interacting chemical and physical measurements
(pH, hardness, total dissolved solids, chloramines, sulfate, conductivity, organic carbon,
trihalomethanes, turbidity). A raw table of readings does not reveal how those numbers relate
to potability, nor how well a model can classify them.

**Goal:** build and compare classification models that predict `Potability` from these nine
features, evaluate them honestly, and identify which measurements matter most.

**Why it is hard**
- Three columns have missing values: `Sulfate` (781 / 23.8%), `ph` (491 / 15.0%), `Trihalomethanes` (162 / 4.9%)
- The target is imbalanced: **1,998 not potable (61%)** vs **1,278 potable (39%)**
- Every feature's correlation with the target is **|r| ≤ 0.03** — the dataset carries very weak signal

---

## 2. Repository Structure

```
aloo123/
├── Water_Quality_Prediction.ipynb      ← MAIN DELIVERABLE (fully executed, all outputs embedded)
├── README.md
├── requirements.txt
├── data/
│   └── water_potability.csv            ← prescribed project dataset
├── scripts/
│   ├── run_analysis.py                 ← end-to-end pipeline (one command reproduces everything)
│   ├── build_notebook.py               ← generates the notebook programmatically
│   └── predict.py                      ← score a new water reading from the command line
├── models/
│   ├── best_model.joblib               ← Random Forest (best on test F1)
│   ├── logistic_regression.joblib
│   ├── decision_tree.joblib
│   ├── random_forest.joblib
│   ├── gradient_boosting.joblib
│   └── metadata.joblib                 ← feature order, best-model name, seed
├── figures/                            ← 9 exported charts (also embedded in the notebook)
│   ├── 01_class_balance.png
│   ├── 02_missing_values.png
│   ├── 03_feature_distributions.png
│   ├── 04_correlation_heatmap.png
│   ├── 05_boxplots_by_potability.png
│   ├── 06_confusion_matrices.png
│   ├── 07_model_comparison.png
│   ├── 08_roc_curves.png
│   └── 09_feature_importance.png
└── reports/
    ├── Water_Quality_Prediction_Presentation.pptx   ← filled official VOIS PPT template
    ├── model_comparison.csv
    ├── metrics.json
    ├── analysis_log.txt
    └── Major_Project_WaterQualityPrediction.docx    ← original project brief
```

---

## 3. How to Run

```bash
# 1. install dependencies
pip install -r requirements.txt

# 2a. open the notebook and run all cells
jupyter notebook Water_Quality_Prediction.ipynb

# 2b. ...or reproduce every artefact from the command line
python scripts/run_analysis.py

# 3. score your own water reading
python scripts/predict.py --ph 7.2 --hardness 196 --solids 20500 \
    --chloramines 7.1 --sulfate 340 --conductivity 430 \
    --organic_carbon 14.2 --trihalomethanes 66 --turbidity 3.9
```

Everything is seeded (`random_state=42`), so results reproduce exactly.

---

## 4. Methodology

| Stage | What was done |
|---|---|
| **Inspection** | Shape, dtypes, `describe()`, missing-value table, duplicate count, target counts, domain sanity (pH within 0–14, no negatives) |
| **Cleaning** | Duplicates removed defensively (0 found); missing values imputed with the **median**; no rows dropped (avoid biasing the class balance) |
| **EDA** | Class balance, missing-value bar chart, distributions by class, correlation heat-map, per-class boxplots |
| **Preparation** | **80/20 stratified split** (2,620 / 656). Each model is a `Pipeline`: `SimpleImputer(median) → StandardScaler → classifier`, **fitted on `X_train` only**, so no preprocessing leakage |
| **Models** | Logistic Regression (balanced, `max_iter=2000`) · Decision Tree (`max_depth=6`, `min_samples_leaf=20`) · Random Forest (400 trees, `max_depth=14`, `min_samples_leaf=5`) · Gradient Boosting (250 rounds, `lr=0.05`, `max_depth=3`) |
| **Evaluation** | Accuracy, precision, recall, F1, ROC-AUC + confusion matrices on the test set, plus **5-fold stratified cross-validation** on the training set |
| **Interpretation** | Impurity-based feature importance (RF, GB) and standardised coefficients (Logistic Regression) |
| **Persistence** | All pipelines saved with `joblib`; reload verified to reproduce identical predictions |

### Why median imputation inside a pipeline?

The imputer is part of the estimator, so `pipeline.fit()` computes the medians from the
**training fold only**. When `pipeline.predict()` runs on the test set it applies those stored
medians. If we imputed before splitting (a very common mistake), test-set statistics would leak
into training and inflate the reported scores.

---

## 5. Results

### 5.1 Model comparison (held-out test set, 656 samples)

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | CV F1 (mean ± std) |
|---|---|---|---|---|---|---|
| **Random Forest** ⭐ | **0.6738** | **0.6193** | **0.4258** | **0.5046** | **0.6700** | **0.5076 ± 0.0230** |
| Logistic Regression | 0.5244 | 0.4146 | 0.5312 | 0.4658 | 0.5474 | 0.4155 ± 0.0283 |
| Gradient Boosting | 0.6677 | 0.6827 | 0.2773 | 0.3944 | 0.6472 | 0.3557 ± 0.0457 |
| Decision Tree | 0.6220 | 0.5323 | 0.2578 | 0.3474 | 0.5878 | 0.3875 ± 0.0476 |

### 5.2 Best model — Random Forest

```
                 precision    recall  f1-score   support

Not potable (0)     0.6937    0.8325    0.7568       400
    Potable (1)     0.6193    0.4258    0.5046       256

       accuracy                         0.6738       656
      macro avg     0.6565    0.6291    0.6307       656
   weighted avg     0.6647    0.6738    0.6584       656
```

Confusion matrix: **333 TN · 67 FP · 147 FN · 109 TP**

### 5.3 Feature importance

| Feature | Random Forest | Gradient Boosting |
|---|---|---|
| `ph` | 0.1564 | 0.2451 |
| `Sulfate` | 0.1532 | 0.1878 |
| `Hardness` | 0.1250 | 0.1092 |
| `Chloramines` | 0.1184 | 0.1329 |
| `Solids` | 0.1118 | 0.1260 |
| `Conductivity` | 0.0887 | 0.0636 |
| `Turbidity` | 0.0831 | 0.0520 |
| `Organic_carbon` | 0.0828 | 0.0491 |
| `Trihalomethanes` | 0.0806 | 0.0343 |

Importances are tightly clustered (0.08–0.16) — **no dominant predictor**, which explains the
modest ROC-AUC.

### 5.4 Sample prediction test

Reading: `ph 7.2, Hardness 196, Solids 20500, Chloramines 7.1, Sulfate 340, Conductivity 430, Organic_carbon 14.2, Trihalomethanes 66, Turbidity 3.9`

| Model | Predicted class | Verdict | P(potable) |
|---|---|---|---|
| Logistic Regression | 0 | NOT POTABLE | 0.497 |
| Decision Tree | 0 | NOT POTABLE | 0.483 |
| **Random Forest** | **0** | **NOT POTABLE** | **0.365** |
| Gradient Boosting | 0 | NOT POTABLE | 0.348 |

All four agree on the verdict, but probabilities sit near the 0.5 threshold — a fair reflection
of how uncertain predictions on this dataset really are.

---

## 6. Answering the Guiding Questions

1. **Which columns have missing values, and how are they handled without leaking test data?**
   `Sulfate` (781), `ph` (491), `Trihalomethanes` (162) — filled with the **median** by a
   `SimpleImputer` inside the pipeline, fitted on `X_train` only.
2. **Are the classes balanced, and how does that affect the metrics?**
   No — 61% / 39%. A majority-class dummy already scores 61% accuracy with 0 recall, so models are
   judged on **F1, recall and ROC-AUC**, split with `stratify=y`, and trained with `class_weight="balanced"`.
3. **Which model has the best F1 / precision–recall balance?**
   **Random Forest** — F1 0.5046, ROC-AUC 0.6700, best cross-validated F1 (0.5076 ± 0.0230).
   Gradient Boosting has higher precision (0.683) but far lower recall (0.277).
4. **Which measurements are most important in the tree models?**
   `ph` (0.156) → `Sulfate` (0.153) → `Hardness` (0.125) → `Chloramines` (0.118) → `Solids` (0.112).
5. **What are the main limitations for real-world drinking-water safety?** See below.

---

## 7. Limitations — Read This Honestly

1. **The signal is weak.** Correlations with the target are |r| ≤ 0.03 and the best ROC-AUC is 0.67.
   F1 ≈ 0.50 here is close to the ceiling these nine parameters permit. A "99% accuracy" result on
   this dataset would indicate leakage, not skill.
2. **A prediction is not proof of safety.** This dataset contains **no microbiology** (E. coli,
   coliforms), **no heavy metals** (arsenic, lead, mercury), no pesticides, no residual chlorine and
   no radiological data — all essential under BIS IS 10500 and WHO guidelines.
3. **Unknown provenance.** The dataset's sampling method, geography and time period are unstated,
   so the model cannot be assumed to transfer to Lucknow groundwater or any specific source.
4. **Missing-at-random assumption.** Median imputation assumes gaps are random; if sulfate was
   skipped because it was unmeasurable, imputation introduces bias.
5. **Optimistic validation.** A random split is easier than real deployment; spatial and temporal
   cross-validation would give a truer picture.
6. **Arbitrary threshold.** At a 39% base rate the default 0.5 cut-off is not optimal. A screening
   tool should tune the threshold for higher recall (fewer missed safe samples).
7. **Intended use.** Educational and *pre-screening* only. Any real decision about drinking water
   must come from certified laboratory testing.

---

## 8. Conclusion

A full supervised-ML workflow was executed — inspection → cleaning → EDA → leakage-safe pipelines
→ four classifiers → multi-metric evaluation → feature importance → sample inference → model
persistence. **Random Forest** was selected as the best model (accuracy ≈ 67%, F1 ≈ 0.50,
ROC-AUC ≈ 0.67), outperforming Logistic Regression, Decision Tree and Gradient Boosting on F1 and
cross-validated F1.

The most valuable outcome is an honest one: the nine measured parameters carry only weak information
about potability, so the model is a useful learning artefact and a rough pre-screening aid — **not a
substitute for laboratory water-quality testing**.

### Future scope
- Richer features: microbial counts, heavy metals, residual chlorine, pesticides.
- Probability calibration and recall-first threshold tuning.
- SMOTE / Tomek-link resampling versus class weighting.
- Hyper-parameter search (GridSearchCV / Optuna) and model stacking.
- Streamlit or FastAPI front-end for field use.
- Regional validation on Uttar Pradesh water samples; SHAP explanations per prediction.

---

## 9. Tech Stack

Python 3 · pandas · NumPy · scikit-learn · Matplotlib · Seaborn · joblib · Jupyter Notebook · Git + GitHub

## 10. References

- WHO (2022), *Guidelines for Drinking-water Quality*, 4th ed. incl. 1st & 2nd addenda.
- BIS IS 10500:2012, *Drinking Water — Specification* (India).
- Pedregosa et al. (2011), *Scikit-learn: Machine Learning in Python*, JMLR 12:2825–2830.
- McKinney (2010), *Data Structures for Statistical Computing in Python*, Proc. SciPy.
- Hunter (2007), *Matplotlib: A 2D Graphics Environment*, Comput. Sci. Eng. 9(3):90–95.

---

*Submitted for the VOIS AICTE Batch 2 (2026–2027) Major Project — deadline 09 December 2026.*
