"""
predict.py - score a new water reading with the saved pipelines.

Usage
-----
python scripts/predict.py --ph 7.2 --hardness 196 --solids 20500 --chloramines 7.1 \
    --sulfate 340 --conductivity 430 --organic_carbon 14.2 --trihalomethanes 66 --turbidity 3.9

Any argument left out is treated as a missing value and imputed with the training median,
exactly as during model fitting.
"""
import argparse
import os

import joblib
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE, "models", "best_model.joblib")
META_PATH = os.path.join(BASE, "models", "metadata.joblib")


def main():
    ap = argparse.ArgumentParser(description="Predict water potability from nine measurements.")
    ap.add_argument("--ph", type=float)
    ap.add_argument("--hardness", type=float)
    ap.add_argument("--solids", type=float)
    ap.add_argument("--chloramines", type=float)
    ap.add_argument("--sulfate", type=float)
    ap.add_argument("--conductivity", type=float)
    ap.add_argument("--organic_carbon", type=float)
    ap.add_argument("--trihalomethanes", type=float)
    ap.add_argument("--turbidity", type=float)
    ap.add_argument("--model", default="best_model",
                    help="best_model | random_forest | logistic_regression | decision_tree | gradient_boosting")
    args = ap.parse_args()

    meta = joblib.load(META_PATH)
    features = meta["features"]
    path = os.path.join(BASE, "models", f"{args.model}.joblib")
    pipe = joblib.load(path)

    values = {
        "ph": args.ph, "Hardness": args.hardness, "Solids": args.solids,
        "Chloramines": args.chloramines, "Sulfate": args.sulfate,
        "Conductivity": args.conductivity, "Organic_carbon": args.organic_carbon,
        "Trihalomethanes": args.trihalomethanes, "Turbidity": args.turbidity,
    }
    row = pd.DataFrame([[values[f] for f in features]], columns=features)
    if row.isna().all(axis=1).iloc[0]:
        ap.error("provide at least one measurement")

    cls = int(pipe.predict(row)[0])
    prob = float(pipe.predict_proba(row)[0][1])

    print("\nInput reading (blank = imputed with training median):")
    for f in features:
        v = values[f]
        print(f"  {f:<18} {v if v is not None else '- (imputed)'}")
    print(f"\nModel     : {args.model}")
    print(f"Verdict   : {'POTABLE (1)' if cls == 1 else 'NOT POTABLE (0)'}")
    print(f"P(potable): {prob:.3f}   |   P(not potable): {1 - prob:.3f}")
    print("\nNOTE: educational screening aid only - not a substitute for laboratory testing.\n")


if __name__ == "__main__":
    main()
