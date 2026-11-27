
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


# Second-semester information is excluded because an early-warning
# system should make predictions using information available earlier.
FUTURE_COLUMNS = [
    "Curricular units 2nd sem (credited)",
    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (evaluations)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Curricular units 2nd sem (without evaluations)",
]


class StudentFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Clean column names, remove future information,
    and create useful first-semester features.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        # Clean column names.
        X.columns = (
            X.columns
            .str.replace("\ufeff", "", regex=False)
            .str.strip()
        )

        # Remove second-semester columns.
        X = X.drop(
            columns=FUTURE_COLUMNS,
            errors="ignore"
        )

        enrolled = "Curricular units 1st sem (enrolled)"
        approved = "Curricular units 1st sem (approved)"

        if enrolled in X.columns and approved in X.columns:

            # Calculate the percentage of enrolled units approved.
            X["first_semester_approval_rate"] = (
                X[approved] / X[enrolled].replace(0, float("nan"))
            ).fillna(0)

            # Identify students who passed no enrolled units.
            X["zero_approved_units"] = (
                (X[enrolled] > 0) & (X[approved] == 0)
            ).astype(int)

        return X
