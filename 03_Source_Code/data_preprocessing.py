"""Reusable data-preparation helpers for the Telangana PDS mini project."""
import numpy as np
import pandas as pd

EMPTY_OR_CONSTANT = ["cardTypeId", "mroAsoApprDate", "cardPoolType", "units", "gasCylinders", "year"]


def load_raw(path="../01_Dataset/raw_dataset.csv"):
    return pd.read_csv(path)


def clean(df):
    """Return a cleaned copy: drop empty/constant columns, tidy text, remove duplicates."""
    df = df.copy()
    df = df.drop(columns=[c for c in EMPTY_OR_CONSTANT if c in df.columns])
    for c in ["distName", "officeName"]:
        df[c] = df[c].astype(str).str.strip().str.replace(r"\s+", " ", regex=True).str.title()
    df = df.drop_duplicates()
    df = df.drop_duplicates(subset=["shopNo", "month"])
    return df.sort_values(["shopNo", "month"]).reset_index(drop=True)


def add_composition_features(df):
    """Create ratio features that describe the beneficiary mix of each shop-month."""
    d = df.copy()
    d["units_per_card"] = d.totalUnits / d.totalRcs
    d["aay_share"] = (d.rcNfsaAay + d.rcStateAay) / d.totalRcs
    d["phh_share"] = d.rcNfsaPhh / d.totalRcs
    d["state_share"] = d.totalRcState / d.totalRcs
    d["units_per_phh_card"] = (d.unitsNfsaPhh / d.rcNfsaPhh.replace(0, np.nan)).fillna(0)
    d["units_per_state_card"] = (d.totalUnitsState / d.totalRcState.replace(0, np.nan)).fillna(0)
    d["units_per_aay_card"] = (d.unitsNfsaAay / d.rcNfsaAay.replace(0, np.nan)).fillna(0)
    d["has_state_aap"] = (d.rcStateAap > 0).astype(int)
    d["has_state_aay"] = (d.rcStateAay > 0).astype(int)
    return d


if __name__ == "__main__":
    raw = load_raw()
    out = clean(raw)
    out.to_csv("../01_Dataset/cleaned_dataset.csv", index=False)
    print("raw", raw.shape, "-> cleaned", out.shape)
