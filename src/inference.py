"""Turn user input into a raw passenger row for the final pipeline."""
from typing import Optional

import numpy as np
import pandas as pd

from src.features import RAW_FEATURE_COLS

# Label shown in the UI -> title used inside the synthetic passenger name.
TITLES = {
    "Mr": "Mr",
    "Mrs": "Mrs",
    "Miss": "Miss",
    "Master": "Master",
    "Other (Dr, Rev, ...)": "Dr",
}


def build_passenger_frame(
    pclass: int, sex: str, title: str, age: Optional[float], sibsp: int,
    parch: int, fare: float, embarked: str, has_cabin: bool,
) -> pd.DataFrame:
    """One-row DataFrame with the raw columns the pipeline was trained on."""
    if title not in TITLES:
        raise ValueError(f"Unknown title: {title}")
    row = {
        "Pclass": int(pclass),
        "Name": f"Doe, {TITLES[title]}. Person",
        "Sex": sex,
        "Age": np.nan if age is None else float(age),
        "SibSp": int(sibsp),
        "Parch": int(parch),
        "Fare": float(fare),
        "Cabin": "C85" if has_cabin else np.nan,
        "Embarked": embarked,
    }
    frame = pd.DataFrame([row])[RAW_FEATURE_COLS]
    frame["Cabin"] = frame["Cabin"].astype(object)
    return frame


def title_sex_warning(sex: str, title: str) -> Optional[str]:
    """Warn about title/sex combinations that almost never occur in the data."""
    if sex == "male" and title in ("Mrs", "Miss"):
        return f"Title '{title}' is unusual for a male passenger."
    if sex == "female" and title in ("Mr", "Master"):
        return f"Title '{title}' is unusual for a female passenger."
    return None