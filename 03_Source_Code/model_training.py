"""Feature building, model definitions and evaluation helpers for the Telangana PDS mini project.

Run end-to-end check:  python model_training.py      (from inside 03_Source_Code)
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from data_preprocessing import add_composition_features

RANDOM_STATE = 42
TRAIN_LAST_MONTH_A = 8     # Experiment A: pairs (t -> t+1); t <= 8 train, t >= 9 test
TRAIN_LAST_MONTH_B = 9     # Experiment B: months 1-9 train, 10-12 test
HIGH_LOAD_QUANTILE = 0.75  # "high-load" = top 25% of shops by registered ration cards

COUNT_FEATURES = ["totalRcs", "totalUnits", "rcNfsaAay", "rcNfsaPhh", "rcStatePhh", "rcStateAap", "rcStateAay"]
COMPOSITION_FEATURES = ["aay_share", "phh_share", "state_share", "units_per_card",
                        "units_per_phh_card", "units_per_state_card", "units_per_aay_card",
                        "has_state_aap", "has_state_aay"]
FEATURES_A = COUNT_FEATURES + COMPOSITION_FEATURES + ["month", "distCode"]
FEATURES_B = COMPOSITION_FEATURES + ["month", "distCode"]


def build_next_month_pairs(df):
    """Join each shop-month (t) with the same shop's total ration cards in month t+1."""
    d = add_composition_features(df)
    nxt = df[["shopNo", "month", "totalRcs"]].copy()
    nxt["month"] -= 1
    nxt = nxt.rename(columns={"totalRcs": "next_totalRcs"})
    return d.merge(nxt, on=["shopNo", "month"], how="inner")


def make_model(name, features):
    """Pipeline = one-hot encode district (+ scale numeric for Logistic Regression) -> classifier."""
    numeric = [f for f in features if f != "distCode"]
    scale = StandardScaler() if name == "Logistic Regression" else "passthrough"
    pre = ColumnTransformer([("district", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["distCode"]),
                             ("numeric", scale, numeric)])
    clf = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=14, min_samples_leaf=5,
                                                n_jobs=-1, random_state=RANDOM_STATE),
        "Gradient Boosting": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
    }[name]
    return Pipeline([("prep", pre), ("clf", clf)])


MODEL_NAMES = ["Logistic Regression", "Random Forest", "Gradient Boosting"]


def score(y_true, y_pred, y_prob=None):
    out = {"Accuracy": accuracy_score(y_true, y_pred),
           "Precision": precision_score(y_true, y_pred, zero_division=0),
           "Recall": recall_score(y_true, y_pred, zero_division=0),
           "F1": f1_score(y_true, y_pred, zero_division=0)}
    out["ROC_AUC"] = roc_auc_score(y_true, y_prob) if y_prob is not None else np.nan
    return out


if __name__ == "__main__":
    data = pd.read_csv("../01_Dataset/cleaned_dataset.csv")
    pairs = build_next_month_pairs(data)
    train, test = pairs[pairs.month <= TRAIN_LAST_MONTH_A], pairs[pairs.month > TRAIN_LAST_MONTH_A]
    thr = train.next_totalRcs.quantile(HIGH_LOAD_QUANTILE)
    ytr, yte = (train.next_totalRcs > thr).astype(int), (test.next_totalRcs > thr).astype(int)
    rows = []
    for name in MODEL_NAMES:
        m = make_model(name, FEATURES_A).fit(train[FEATURES_A], ytr)
        rows.append({"Model": name, **score(yte, m.predict(test[FEATURES_A]), m.predict_proba(test[FEATURES_A])[:, 1])})
    rows.append({"Model": "Baseline (same as this month)", **score(yte, (test.totalRcs > thr).astype(int))})
    print("Experiment A - next-month high-load prediction (threshold = %.0f cards)" % thr)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
