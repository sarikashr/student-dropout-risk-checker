import pandas as pd
from src.features import StudentFeatureEngineer


def test_future_columns_are_removed():
    data = pd.DataFrame({
        "Curricular units 1st sem (enrolled)": [5],
        "Curricular units 1st sem (approved)": [3],
        "Curricular units 2nd sem (grade)": [15]
    })

    transformer = StudentFeatureEngineer()
    result = transformer.transform(data)

    assert "Curricular units 2nd sem (grade)" not in result.columns


def test_approval_rate_is_calculated():
    data = pd.DataFrame({
        "Curricular units 1st sem (enrolled)": [5],
        "Curricular units 1st sem (approved)": [3]
    })

    transformer = StudentFeatureEngineer()
    result = transformer.transform(data)

    assert result["first_semester_approval_rate"].iloc[0] == 0.6


def test_zero_approved_units_is_identified():
    data = pd.DataFrame({
        "Curricular units 1st sem (enrolled)": [5],
        "Curricular units 1st sem (approved)": [0]
    })

    transformer = StudentFeatureEngineer()
    result = transformer.transform(data)

    assert result["zero_approved_units"].iloc[0] == 1
