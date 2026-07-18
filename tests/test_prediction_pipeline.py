import pytest


def test_predictor_loads_successfully(production_model_available):
    if not production_model_available:
        pytest.skip("Run Step 9 promote_model.py first: python -m src.training.promote_model")

    from src.prediction.predict import get_predictor
    predictor = get_predictor()

    assert predictor.model is not None
    assert predictor.scaler is not None
    assert len(predictor.feature_columns) > 0


def test_single_prediction_returns_expected_schema(sample_raw_transaction, production_model_available):
    if not production_model_available:
        pytest.skip("Run Step 9 promote_model.py first: python -m src.training.promote_model")

    from src.prediction.predict import get_predictor
    predictor = get_predictor()

    result = predictor.predict_single(sample_raw_transaction, threshold=0.5, explain=True)

    assert "fraud_probability" in result
    assert "fraud_prediction" in result
    assert "risk_level" in result
    assert 0.0 <= result["fraud_probability"] <= 1.0
    assert result["fraud_prediction"] in [0, 1]
    assert result["risk_level"] in ["Low", "Medium", "High"]
    assert "explanation" in result
    assert "top_contributing_features" in result["explanation"]


def test_known_fraud_case_flagged_with_high_probability(production_model_available):
    """
    Sanity/regression test: a known historical fraud row (with label
    removed) should be scored with a meaningfully elevated probability.
    This guards against silent pipeline breakage in future changes.
    """
    if not production_model_available:
        pytest.skip("Run Step 9 promote_model.py first: python -m src.training.promote_model")

    import pandas as pd
    import os

    if not os.path.exists("data/creditcard.csv"):
        pytest.skip("Raw dataset not available for this regression test")

    from src.prediction.predict import get_predictor
    predictor = get_predictor()

    raw_df = pd.read_csv("data/creditcard.csv")
    fraud_row = raw_df[raw_df["Class"] == 1].iloc[0].to_dict()
    fraud_row.pop("Class", None)

    result = predictor.predict_single(fraud_row, threshold=0.5, explain=False)

    assert result["fraud_probability"] > 0.5, (
        "Model failed to flag a known historical fraud case — possible pipeline regression"
    )


def test_batch_prediction_returns_correct_row_count(sample_raw_dataframe, production_model_available):
    if not production_model_available:
        pytest.skip("Run Step 9 promote_model.py first: python -m src.training.promote_model")

    from src.prediction.predict import get_predictor
    predictor = get_predictor()

    result_df = predictor.predict_batch(sample_raw_dataframe, threshold=0.5)

    assert len(result_df) == len(sample_raw_dataframe)
    assert "fraud_probability" in result_df.columns
    assert "fraud_prediction" in result_df.columns
    assert "risk_level" in result_df.columns


def test_missing_column_raises_value_error(sample_raw_transaction, production_model_available):
    if not production_model_available:
        pytest.skip("Run Step 9 promote_model.py first: python -m src.training.promote_model")

    from src.prediction.predict import get_predictor
    predictor = get_predictor()

    broken_transaction = sample_raw_transaction.copy()
    broken_transaction.pop("V14")  # remove a required field

    with pytest.raises(ValueError):
        predictor.predict_single(broken_transaction)