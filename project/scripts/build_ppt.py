"""Fills the official VOIS PPT template with project content + real result screenshots."""
import os
from pptx import Presentation


def is_ph(sh, idx=None):
    try:
        i = sh.placeholder_format.idx
    except (ValueError, AttributeError):
        return False
    return True if idx is None else i == idx

from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

BASE = "/home/user/project"
P = Presentation(os.path.join(BASE, "reports", "VOIS_Major_Project_PPT_Submission_Template.pptx"))
FIG = os.path.join(BASE, "figures")

DARK = RGBColor(0x1F, 0x33, 0x46)
ACC = RGBColor(0x11, 0x63, 0xA8)


def clear(shape):
    tf = shape.text_frame
    tf.clear()
    for p in list(tf.paragraphs)[1:]:
        p._p.getparent().remove(p._p)
    return tf


def settext(shape, lines, size=16, bold_first=False, color=DARK):
    """lines: list of str, or (text, dict) tuples for per-line control."""
    tf = clear(shape)
    first = True
    for item in lines:
        txt, opts = (item, {}) if isinstance(item, str) else item
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.text = txt
        p.font.size = Pt(opts.get("size", size))
        p.font.bold = opts.get("bold", bold_first and len(lines) == 1)
        p.font.color.rgb = opts.get("color", color)
        if opts.get("bullet", True):
            pass
        p.alignment = opts.get("align", PP_ALIGN.LEFT)
        if opts.get("space"):
            p.space_after = Pt(opts["space"])
    return tf


def body_ph(slide):
    """return the non-title text placeholder"""
    out = []
    for sh in slide.placeholders:
        if sh.placeholder_format.idx != 0 and sh.has_text_frame:
            out.append(sh)
    return out


def add_bullets(slide, lines, size=15, left=None, top=None, width=None, height=None):
    left = left or Inches(0.9)
    top = top or Inches(1.75)
    width = width or Inches(10.6)
    height = height or Inches(4.6)
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    first = True
    for item in lines:
        txt, opts = (item, {}) if isinstance(item, str) else item
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.text = txt
        p.font.size = Pt(opts.get("size", size))
        p.font.bold = opts.get("bold", False)
        p.font.color.rgb = opts.get("color", DARK)
        p.level = opts.get("level", 0)
        p.space_after = Pt(opts.get("space", 9))
    return tb


def add_pic(slide, name, left, top, width=None, height=None):
    path = os.path.join(FIG, name)
    kw = {}
    if width: kw["width"] = width
    if height: kw["height"] = height
    return slide.shapes.add_picture(path, left, top, **kw)


def add_pic_fit(slide, name, box_left, box_top, box_w, box_h):
    """Insert image scaled to FIT inside the box, centred both ways."""
    from PIL import Image
    path = os.path.join(FIG, name)
    iw, ih = Image.open(path).size
    scale = min(box_w / iw, box_h / ih)
    w, h = int(iw * scale), int(ih * scale)
    left = int(box_left + (box_w - w) / 2)
    top = int(box_top + (box_h - h) / 2)
    return slide.shapes.add_picture(path, left, top, width=w, height=h)


def add_note_bar(slide, text, top=Inches(6.35)):
    tb = slide.shapes.add_textbox(Inches(0.9), top, Inches(11.0), Inches(0.45))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.text = text
    tf.paragraphs[0].font.size = Pt(10)
    tf.paragraphs[0].font.italic = True
    tf.paragraphs[0].font.color.rgb = RGBColor(0x70, 0x70, 0x70)
    return tb


S = list(P.slides)

# ---------------------------------------------------------------- SLIDE 1: title
s1 = S[0]
for sh in s1.shapes:
    if sh.has_text_frame:
        t = sh.text_frame.text
        if "Project Title" in t:
            sh.left, sh.top = Inches(0.55), Inches(2.35)
            sh.width, sh.height = Inches(6.60), Inches(1.45)
            settext(sh, ["Project Title – Water Quality Prediction and Analysis"],
                    size=26, bold_first=True, color=DARK)
        elif t.strip().startswith("Name:"):
            sh.left, sh.top = Inches(0.55), Inches(3.90)
            sh.width, sh.height = Inches(6.40), Inches(1.90)
            settext(sh, [
                "Name: Mohammad Ramish Ansari",
                "College Name: University of Lucknow, Lucknow – 226 021",
                "Programme: B.Tech. Computer Science Engineering",
                "VOIS AICTE Batch 2 (2026–2027)",
            ], size=13)
        elif "AICTE STU ID" in t:
            sh.left, sh.top = Inches(0.55), Inches(5.95)
            sh.width, sh.height = Inches(6.40), Inches(0.75)
            settext(sh, ["AICTE Student ID: STU6a37b4f88b1a31782035704",
                         "Registered Email: ansariramish35@gmail.com"], size=11,
                    color=RGBColor(0x44, 0x44, 0x44))

# ---------------------------------------------------------------- SLIDE 2: problem
s2 = S[1]
for sh in s2.shapes:
    if sh.has_text_frame and is_ph(sh) and sh.placeholder_format.idx != 0:
        clear(sh)
add_bullets(s2, [
    ("PROBLEM STATEMENT", {"bold": True, "size": 15, "color": ACC}),
    "Water potability depends on nine interacting chemical and physical measurements "
    "(pH, hardness, solids, chloramines, sulfate, conductivity, organic carbon, "
    "trihalomethanes, turbidity) that no human can weigh up reliably from a raw table.",
    ("", {"size": 6}),
    ("The Challenge", {"bold": True, "size": 14, "color": ACC}),
    "Given these nine measurements, can a machine-learning model predict whether a water "
    "sample is potable (1) or not potable (0) — and how reliably?",
    ("", {"size": 6}),
    ("Why it is hard", {"bold": True, "size": 14, "color": ACC}),
    "• 3 missing-value columns (Sulfate 24%, pH 15%, Trihalomethanes 5%)",
    "• Imbalanced target: 61% not potable vs 39% potable",
    "• Almost no linear correlation between any single parameter and potability",
])

# ---------------------------------------------------------------- SLIDE 3: description
s3 = S[2]
for sh in s3.shapes:
    if sh.has_text_frame and is_ph(sh, 0):
        settext(sh, ["Project Description"], size=24, bold_first=True, color=DARK)
    elif sh.has_text_frame:
        clear(sh)
add_bullets(s3, [
    "An end-to-end supervised machine-learning study that classifies water samples as "
    "potable or not potable from nine physicochemical parameters, using the official "
    "project dataset (3,276 samples).",
    ("", {"size": 4}),
    "1. Explore & Clean — inspected shape, dtypes, missing values, duplicates and class balance; "
    "handled gaps with median imputation and removed duplicates defensively.",
    "2. Visualise — class balance, missing-value chart, feature distributions by class, "
    "correlation heat-map and per-class boxplots.",
    "3. Prepare & Train — 80/20 stratified split; leakage-safe Pipeline "
    "(SimpleImputer → StandardScaler → classifier) fitted on training data only; trained "
    "Logistic Regression, Decision Tree, Random Forest and Gradient Boosting.",
    "4. Evaluate & Test — accuracy, precision, recall, F1, ROC-AUC, confusion matrices, "
    "5-fold stratified cross-validation, feature importance and a live sample prediction.",
    "5. Persist — every fitted pipeline saved with joblib for reproducible inference.",
], size=13)

# ---------------------------------------------------------------- SLIDE 4: end users
s4 = S[3]
for sh in s4.shapes:
    if sh.has_text_frame and is_ph(sh) and sh.placeholder_format.idx != 0:
        clear(sh)
add_bullets(s4, [
    ("WHO ARE THE END USERS?", {"bold": True, "size": 15, "color": ACC, "space": 12}),
    ("Water utility & municipal engineers", {"bold": True, "size": 14}),
    "Quick first-pass screening of large numbers of sensor readings so that suspicious "
    "samples are sent to the laboratory first.",
    ("Public-health / pollution-control officers", {"bold": True, "size": 14}),
    "Triage field data and prioritise inspections in areas flagged as high risk.",
    ("NGOs & rural water programmes", {"bold": True, "size": 14}),
    "Low-cost pre-screening where full lab testing is expensive or slow.",
    ("Students & researchers", {"bold": True, "size": 14}),
    "A reproducible teaching example of a real ML workflow with honest limitations.",
    ("⚠ Not a replacement for laboratories", {"bold": True, "size": 14, "color": RGBColor(0xB0,0x2A,0x2A)}),
    "A prediction is an indicator, never a safety certificate — final decisions must always "
    "come from certified laboratory testing (IS 10500 / WHO).",
], size=12)

# ---------------------------------------------------------------- SLIDE 5: technology
s5 = S[4]
for sh in s5.shapes:
    if sh.has_text_frame and is_ph(sh) and sh.placeholder_format.idx != 0:
        clear(sh)
add_bullets(s5, [
    ("Technology Used", {"bold": True, "size": 15, "color": ACC, "space": 12}),
    "Language: Python 3",
    "Data handling: pandas, NumPy",
    "Visualisation: Matplotlib, Seaborn",
    "ML library: scikit-learn",
    "   • Pipeline, SimpleImputer (median), StandardScaler",
    "   • LogisticRegression, DecisionTreeClassifier,",
    "     RandomForestClassifier, GradientBoostingClassifier",
    "   • StratifiedKFold, cross_val_score, GridSearchCV-style tuning",
    "Evaluation: accuracy, precision, recall, F1, ROC-AUC, confusion matrix",
    "Persistence: joblib",
    "Environment: Jupyter Notebook",
    "Version control: Git + GitHub",
], size=12)

# ---------------------------------------------------------------- SLIDES 6-10: results
res = [
    # (title, bullets, image, caption)
    ("Results 1 — Data Quality & Class Balance",
     ["3,276 rows × 10 columns, all numeric",
      "Missing values: Sulfate 781 (23.8%), pH 491 (15.0%), Trihalomethanes 162 (4.9%)",
      "Duplicates: 0  •  Impossible values: 0",
      "Target: 1,998 not potable (61%) vs 1,278 potable (39%) → mildly imbalanced",
      "Handling: median imputation inside the Pipeline (train-only) + class_weight='balanced'"],
     "01_class_balance.png",
     "Class imbalance is why accuracy alone is misleading: a majority-class model already scores 61%."),

    ("Results 2 — Exploratory Data Analysis",
     ["Potable / non-potable distributions overlap almost completely for every feature",
      "All |correlation| with the target ≤ 0.03 — no single parameter decides potability",
      "Features are mutually uncorrelated → no collinearity to remove",
      "Interpretation: this is a genuinely low-signal dataset; modest scores are expected and honest"],
     "04_correlation_heatmap.png",
     "Correlation heat-map: the Potability row is essentially flat — the core EDA finding."),

    ("Results 3 — Model Comparison",
     ["Random Forest is best: Acc 0.674, Precision 0.619, Recall 0.426, F1 0.505, ROC-AUC 0.670",
      "Logistic Regression: Acc 0.524, F1 0.466, ROC-AUC 0.547 (weak linear signal)",
      "Gradient Boosting: Acc 0.668 but Recall only 0.277 (over-predicts the majority class)",
      "Decision Tree: Acc 0.622, F1 0.347 — overfits despite depth limiting",
      "5-fold stratified CV on train confirms the ranking (RF CV-F1 0.508 ± 0.023)"],
     "07_model_comparison.png",
     "Test-set metrics for all four models; dashed line = random guessing (0.5)."),

    ("Results 4 — Confusion Matrices & ROC",
     ["Random Forest confusion matrix: 333 TN, 67 FP, 147 FN, 109 TP",
      "ROC-AUC 0.670 = only moderate ranking power above chance (0.500)",
      "Class weighting trades precision for recall on the minority class",
      "False negatives (missed potable samples) are the costly error for a screening tool"],
     "06_confusion_matrices.png",
     "Confusion matrices on the 656 held-out test samples."),

    ("Results 5 — Feature Importance & Sample Prediction",
     ["Most important: pH 0.156, Sulfate 0.153, Hardness 0.125, Chloramines 0.118, Solids 0.112",
      "Importances are tightly clustered → no dominant predictor, weak signals everywhere",
      "Sample reading (pH 7.2, Hardness 196, Solids 20500, Chloramines 7.1, Sulfate 340, "
      "Conductivity 430, Organic carbon 14.2, THM 66, Turbidity 3.9)",
      "All four models predict NOT POTABLE, with P(potable) between 0.35 and 0.50 — close to "
      "the threshold, reflecting real uncertainty",
      "Best pipeline saved as models/best_model.joblib (Random Forest)"],
     "09_feature_importance.png",
     "Left: tree-based feature importance. Right: standardised logistic coefficients."),
]

for i, (slide, (title, bullets, img, cap)) in enumerate(zip(S[5:10], res)):
    for sh in slide.shapes:
        if sh.has_text_frame and is_ph(sh, 0):
            sh.left, sh.top = Inches(0.55), Inches(0.42)
            sh.width, sh.height = Inches(12.20), Inches(0.95)
            settext(sh, [title], size=22, bold_first=True, color=DARK)
        elif sh.has_text_frame:
            clear(sh)
    add_bullets(slide, bullets, size=11.5,
                left=Inches(0.55), top=Inches(1.5),
                width=Inches(5.9), height=Inches(4.8))
    add_pic_fit(slide, img, Inches(6.55), Inches(1.75), Inches(6.60), Inches(4.45))
    add_note_bar(slide, cap)

# ---------------------------------------------------------------- SLIDE 11: future
s11 = S[10]
for sh in s11.shapes:
    if sh.has_text_frame and is_ph(sh, 0):
        sh.left, sh.top = Inches(0.55), Inches(0.42)
        sh.width, sh.height = Inches(12.20), Inches(0.95)
        settext(sh, ["Future Scope"], size=22, bold_first=True, color=DARK)
    elif sh.has_text_frame and is_ph(sh):
        clear(sh)
left_col = [
    ("Richer data", {"bold": True, "size": 13, "color": ACC}),
    "Add microbial indicators (E. coli, coliforms), heavy metals (arsenic, lead), residual "
    "chlorine and pesticides — the current nine parameters set a hard ceiling on accuracy.",
    ("Better modelling", {"bold": True, "size": 13, "color": ACC}),
    "Hyper-parameter search (GridSearchCV / Optuna), model stacking, probability calibration "
    "and threshold tuning for a recall-first screening mode.",
    ("Imbalance handling", {"bold": True, "size": 13, "color": ACC}),
    "Compare SMOTE / Tomek-link resampling against the current class weighting.",
]
right_col = [
    ("Deployment", {"bold": True, "size": 13, "color": ACC}),
    "A Streamlit or FastAPI web app so a field technician can enter readings and get an "
    "instant screening result with a confidence band.",
    ("Regional validation", {"bold": True, "size": 13, "color": ACC}),
    "Test on region-specific water (e.g. Uttar Pradesh groundwater) with spatial/temporal "
    "cross-validation instead of a random split.",
    ("Explainability", {"bold": True, "size": 13, "color": ACC}),
    "SHAP values per prediction so an engineer can see which measurement drove the verdict.",
]
add_bullets(s11, left_col, size=12, left=Inches(0.75), top=Inches(1.70),
            width=Inches(5.90), height=Inches(4.65))
add_bullets(s11, right_col, size=12, left=Inches(6.85), top=Inches(1.70),
            width=Inches(5.90), height=Inches(4.65))

# ---------------------------------------------------------------- SLIDE 12: github
s12 = S[11]
for sh in s12.shapes:
    if sh.has_text_frame and is_ph(sh, 0):
        sh.left, sh.top = Inches(0.55), Inches(0.42)
        sh.width, sh.height = Inches(12.20), Inches(0.95)
        settext(sh, ["GitHub Repository Link"], size=22, bold_first=True, color=DARK)
    elif sh.has_text_frame and is_ph(sh):
        clear(sh)
add_bullets(s12, [
    ("GitHub Repository", {"bold": True, "size": 16, "color": ACC, "space": 14}),
    ("https://github.com/ansariramish35-arch/aloo123",
     {"bold": True, "size": 15, "color": ACC, "space": 14}),
    ("Contents of the repository:", {"bold": True, "size": 13}),
    "Water_Quality_Prediction.ipynb — fully executed notebook (all outputs & charts)",
    "scripts/run_analysis.py — reproducible end-to-end pipeline in one command",
    "scripts/build_notebook.py — notebook generator",
    "data/water_potability.csv — the prescribed project dataset",
    "models/*.joblib — four trained pipelines + best_model.joblib",
    "figures/*.png — all 9 exported charts",
    "reports/ — metrics.json, model_comparison.csv, analysis_log.txt, PPT",
    "README.md — documentation, results table and how-to-run guide",
    "requirements.txt — pinned dependencies",
], size=12)

# ---------------------------------------------------------------- SLIDE 13: certificate
s13 = S[12]
for sh in s13.shapes:
    if sh.has_text_frame and is_ph(sh) and sh.placeholder_format.idx != 0:
        clear(sh)
add_bullets(s13, [
    ("VOIS Course Completion Certificate", {"bold": True, "size": 15, "color": ACC, "space": 12}),
    ("Course name: Introduction to Machine Learning", {"bold": True, "size": 14}),
    "",
    "[ Paste the screenshot of your VOIS course completion certificate here ]",
    "",
    ("How to add it:", {"bold": True, "size": 12}),
    "Insert ▸ Pictures ▸ This Device ▸ select your certificate image, then place it below "
    "this box. The file is intentionally left blank so that only the genuine certificate "
    "issued to the student is used.",
], size=12)

# ---------------------------------------------------------------- SLIDE 14: thanks
s14 = S[13]
for sh in s14.shapes:
    if sh.has_text_frame and is_ph(sh) and sh.placeholder_format.idx != 0 and "Thank" not in sh.text_frame.text:
        clear(sh)
        if sh.placeholder_format.idx in (1, 10, 11):
            pass
for sh in s14.shapes:
    if sh.has_text_frame and is_ph(sh) and sh.placeholder_format.idx != 0:
        pass
# put a contact block in the first large empty text placeholder
for sh in s14.shapes:
    if sh.has_text_frame and is_ph(sh) and sh.placeholder_format.idx != 0 and not sh.text_frame.text.strip():
        sh.left, sh.top = Inches(3.55), Inches(4.95)
        sh.width, sh.height = Inches(6.20), Inches(1.85)
        settext(sh, [
            "Mohammad Ramish Ansari",
            "B.Tech. Computer Science Engineering — University of Lucknow",
            "AICTE Student ID: STU6a37b4f88b1a31782035704",
            "ansariramish35@gmail.com  •  +91-7007043871",
            "VOIS AICTE Batch 2 (2026–2027)",
        ], size=11.5)
        for p in sh.text_frame.paragraphs:
            p.alignment = PP_ALIGN.CENTER
        break

out = os.path.join(BASE, "reports", "Water_Quality_Prediction_Presentation.pptx")
P.save(out)
print("saved", out, len(P.slides), "slides")
