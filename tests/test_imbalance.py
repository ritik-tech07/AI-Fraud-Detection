import pandas as pd
from src.preprocessing.imbalance import (
    apply_smote, apply_random_undersampling, apply_smote_tomek,
    get_class_weights, get_scale_pos_weight
)


def test_imbalance_strategies():
    X_train = pd.read_csv("data/processed/X_train.csv")
    y_train = pd.read_csv("data/processed/y_train.csv").squeeze()

    print("\n--- Original ---")
    print(y_train.value_counts())

    X_smote, y_smote = apply_smote(X_train, y_train)
    print("\n--- SMOTE ---")
    print(y_smote.value_counts())

    X_under, y_under = apply_random_undersampling(X_train, y_train)
    print("\n--- Undersampling ---")
    print(y_under.value_counts())

    weights = get_class_weights(y_train)
    print("\n--- Class Weights ---")
    print(weights)

    spw = get_scale_pos_weight(y_train)
    print("\n--- Scale Pos Weight (for XGBoost) ---")
    print(spw)


if __name__ == "__main__":
    test_imbalance_strategies()