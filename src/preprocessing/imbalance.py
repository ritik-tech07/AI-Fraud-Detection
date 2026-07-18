import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTETomek
from collections import Counter

from src.utils.logger import get_logger

logger = get_logger(__name__)


def apply_smote(X_train: pd.DataFrame, y_train: pd.Series, random_state: int = 42):
    """
    Oversamples the minority (fraud) class using SMOTE so both
    classes are balanced 50/50 in training data only.
    """
    logger.info(f"Before SMOTE: {Counter(y_train)}")
    smote = SMOTE(random_state=random_state)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    logger.info(f"After SMOTE: {Counter(y_res)}")
    return X_res, y_res


def apply_random_undersampling(X_train: pd.DataFrame, y_train: pd.Series, random_state: int = 42):
    """
    Undersamples the majority (legit) class to match minority class count.
    """
    logger.info(f"Before Undersampling: {Counter(y_train)}")
    rus = RandomUnderSampler(random_state=random_state)
    X_res, y_res = rus.fit_resample(X_train, y_train)
    logger.info(f"After Undersampling: {Counter(y_res)}")
    return X_res, y_res


def apply_smote_tomek(X_train: pd.DataFrame, y_train: pd.Series, random_state: int = 42):
    """
    Combines SMOTE oversampling with Tomek Links cleaning to remove
    ambiguous borderline samples after oversampling.
    """
    logger.info(f"Before SMOTE-Tomek: {Counter(y_train)}")
    smt = SMOTETomek(random_state=random_state)
    X_res, y_res = smt.fit_resample(X_train, y_train)
    logger.info(f"After SMOTE-Tomek: {Counter(y_res)}")
    return X_res, y_res


def get_class_weights(y_train: pd.Series) -> dict:
    """
    Computes class weights inversely proportional to class frequency.
    Used for models like LogisticRegression, RandomForest, XGBoost
    (via scale_pos_weight) that support built-in class weighting
    instead of resampling.
    """
    counts = Counter(y_train)
    total = len(y_train)
    weight_for_0 = total / (2 * counts[0])
    weight_for_1 = total / (2 * counts[1])
    weights = {0: weight_for_0, 1: weight_for_1}
    logger.info(f"Computed class weights: {weights}")
    return weights


def get_scale_pos_weight(y_train: pd.Series) -> float:
    """
    Computes scale_pos_weight for XGBoost/LightGBM:
    ratio of negative to positive class count.
    """
    counts = Counter(y_train)
    spw = counts[0] / counts[1]
    logger.info(f"Computed scale_pos_weight: {spw:.2f}")
    return spw


RESAMPLING_STRATEGIES = {
    "smote": apply_smote,
    "undersample": apply_random_undersampling,
    "smote_tomek": apply_smote_tomek,
}


def apply_resampling(strategy: str, X_train: pd.DataFrame, y_train: pd.Series, random_state: int = 42):
    """
    Dispatcher function — applies the chosen resampling strategy.
    strategy: one of 'smote', 'undersample', 'smote_tomek', or 'none'
    """
    if strategy == "none":
        logger.info("No resampling applied — using class_weight strategy instead.")
        return X_train, y_train

    if strategy not in RESAMPLING_STRATEGIES:
        raise ValueError(f"Unknown strategy '{strategy}'. Choose from {list(RESAMPLING_STRATEGIES.keys())} or 'none'.")

    return RESAMPLING_STRATEGIES[strategy](X_train, y_train, random_state)