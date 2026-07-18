import pandas as pd
import pytest

from src.preprocessing.imbalance import (
    apply_smote, apply_random_undersampling, get_class_weights, get_scale_pos_weight
)


@pytest.fixture
def imbalanced_dummy_data():
    """Small synthetic imbalanced dataset for fast, isolated unit tests."""
    X = pd.DataFrame({
        "feature_1": list(range(100)),
        "feature_2": [x * 0.5 for x in range(100)],
    })
    y = pd.Series([0] * 95 + [1] * 5)  # 95% legit, 5% fraud
    return X, y


def test_smote_balances_classes(imbalanced_dummy_data):
    X, y = imbalanced_dummy_data
    X_res, y_res = apply_smote(X, y)

    counts = y_res.value_counts()
    assert counts[0] == counts[1], "SMOTE should produce equal class counts"
    assert len(X_res) == len(y_res)


def test_undersampling_balances_classes(imbalanced_dummy_data):
    X, y = imbalanced_dummy_data
    X_res, y_res = apply_random_undersampling(X, y)

    counts = y_res.value_counts()
    assert counts[0] == counts[1], "Undersampling should produce equal class counts"
    assert len(X_res) < len(X), "Undersampling should reduce total row count"


def test_class_weights_favor_minority_class(imbalanced_dummy_data):
    _, y = imbalanced_dummy_data
    weights = get_class_weights(y)

    assert weights[1] > weights[0], "Minority class (fraud=1) must receive higher weight"


def test_scale_pos_weight_is_positive(imbalanced_dummy_data):
    _, y = imbalanced_dummy_data
    spw = get_scale_pos_weight(y)

    assert spw > 1, "scale_pos_weight should be > 1 when class 0 outnumbers class 1"