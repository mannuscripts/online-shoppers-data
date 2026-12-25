"""The model that train.py saves."""

import pickle

import pytest
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

import train


@pytest.fixture(scope="module")
def model(model_folder):
    return pickle.loads((model_folder / "model.bin").read_bytes())


def test_model_scores_as_in_the_notebook(model):
    df = train.load_data()
    _, df_test = train_test_split(df, test_size=0.2, random_state=1, stratify=df["revenue"])
    probability = model.predict_proba(df_test[train.FEATURES].to_dict(orient="records"))[:, 1]

    assert roc_auc_score(df_test["revenue"], probability) == pytest.approx(0.765, abs=0.005)


def test_model_only_uses_what_the_store_knows_during_the_visit(model):
    columns = model.named_steps["dictvectorizer"].get_feature_names_out()
    features = {column.split("=")[0] for column in columns}

    assert features.isdisjoint({"pagevalues", "bouncerates", "exitrates", "revenue"})
