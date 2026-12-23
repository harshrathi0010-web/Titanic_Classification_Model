"""Feature preparation shared by model training and the Streamlit app."""

from __future__ import annotations

import pandas as pd


TARGET_COLUMN = "Survived"
DROP_COLUMNS = ("PassengerId", "Name", "Ticket", "Cabin")


def prepare_features(data: pd.DataFrame) -> pd.DataFrame:
    """Return model features from Titanic passenger rows.

    The function accepts both labeled training data and unlabeled app input.
    Missing values are left for the sklearn pipeline to impute.
    """
    frame = data.copy()

    if "SibSp" in frame.columns and "Parch" in frame.columns:
        frame["FamilySize"] = frame["SibSp"].fillna(0) + frame["Parch"].fillna(0) + 1
        frame["IsAlone"] = (frame["FamilySize"] == 1).astype("int64")

    frame = frame.drop(columns=[c for c in (*DROP_COLUMNS, TARGET_COLUMN) if c in frame.columns])

    # Normalize known category columns to strings, including Pclass from the app.
    for column in ("Pclass", "Sex", "Embarked"):
        if column in frame.columns:
            frame[column] = frame[column].astype("string").fillna("Unknown").astype(str)

    return frame
