"""Train the final model and save it to model.bin.

Usage:
    uv run python train.py

The data preparation, the features and the parameters were chosen in notebook.ipynb.
"""

import pickle
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

DATA_PATH = Path("data/online_shoppers_intention.csv")
MODEL_PATH = Path("model.bin")
SEED = 1

# Numeric codes that stand for categories, not quantities
CODES = ["operatingsystems", "browser", "region", "traffictype"]

# BounceRates, ExitRates and PageValues are left out: the store doesn't know them
# while the visitor is still browsing (notebook, section 4.5)
FEATURES = [
    "administrative", "administrative_duration",
    "informational", "informational_duration",
    "productrelated", "productrelated_duration",
    "specialday", "month", "visitortype", "weekend",
] + CODES


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.lower()
    df[CODES] = df[CODES].astype(str)
    df["weekend"] = df["weekend"].astype(int)
    df["revenue"] = df["revenue"].astype(int)
    return df


def main() -> None:
    df = load_data()
    df_train, df_test = train_test_split(
        df, test_size=0.2, random_state=SEED, stratify=df["revenue"]
    )

    model = make_pipeline(
        DictVectorizer(sparse=False),
        RandomForestClassifier(
            n_estimators=200, max_depth=15, min_samples_leaf=5, random_state=SEED
        ),
    )
    model.fit(df_train[FEATURES].to_dict(orient="records"), df_train["revenue"])
    print(f"Trained on {len(df_train):,} sessions")

    probability = model.predict_proba(df_test[FEATURES].to_dict(orient="records"))[:, 1]
    score = roc_auc_score(df_test["revenue"], probability)
    print(f"ROC AUC on {len(df_test):,} test sessions: {score:.3f}")

    with MODEL_PATH.open("wb") as file:
        pickle.dump(model, file)
    print(f"Saved {MODEL_PATH}")


if __name__ == "__main__":
    main()
