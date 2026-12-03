import numpy as np
import pandas as pd
import pytest

from src.ingest import REQUIRED_COLUMNS

PROGRAMS = ["Law", "Business", "Education"]


def make_students(n: int = 1200, seed: int = 0, with_nans: bool = False) -> pd.DataFrame:
    """Dataset sintetico con el mismo esquema que el real (para tests rapidos y sin red)."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "student_id": [f"S{i:05d}" for i in range(n)],
        "age_at_enrollment": rng.integers(18, 38, n),
        "gender": rng.choice(["Female", "Male", "Non-binary"], n),
        "international": rng.integers(0, 2, n),
        "first_generation": rng.integers(0, 2, n),
        "scholarship": rng.integers(0, 2, n),
        "program": rng.choice(PROGRAMS, n),
        "high_school_gpa": rng.uniform(1.5, 4.0, n).round(2),
        "admission_score": rng.integers(30, 100, n),
        "attendance_pct": rng.uniform(45, 100, n).round(1),
        "study_hours_week": rng.uniform(1, 30, n).round(1),
        "part_time_job_hours": rng.integers(0, 40, n),
        "lms_logins_week": rng.lognormal(1.5, 0.6, n).round(1),
        "ai_tool_hours_week": rng.lognormal(0.3, 0.9, n).round(1),
        "stress_index": rng.uniform(1, 10, n).round(1),
        "commute_km": rng.lognormal(2.3, 0.8, n).round(1),
        "financial_aid_usd_k": rng.uniform(0, 15, n).round(1),
        "tuition_debt": rng.integers(0, 2, n),
        "sem1_gpa": rng.uniform(0, 4, n).round(2),
        "sem1_credits_passed_pct": rng.uniform(30, 100, n).round(1),
        "sem2_gpa": rng.uniform(0, 4, n).round(2),
        "final_gpa": rng.uniform(0, 4, n).round(2),
        "dropout": rng.integers(0, 2, n),
    })
    assert set(df.columns) == REQUIRED_COLUMNS
    if with_nans:
        for col in ["attendance_pct", "study_hours_week", "gender"]:
            df.loc[rng.choice(n, size=n // 10, replace=False), col] = np.nan
    return df


@pytest.fixture
def students():
    return make_students()
