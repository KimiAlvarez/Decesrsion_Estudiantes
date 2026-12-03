import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from src.transformers import AcademicTrajectoryFeatures, EffortAndLoadFeatures, SkewedLogTransformer


@pytest.fixture
def small():
    return pd.DataFrame({
        "sem1_gpa": [2.0, 3.0, 4.0], "sem2_gpa": [1.0, 3.5, 4.0], "high_school_gpa": [3.0, 3.0, 3.5],
        "sem1_credits_passed_pct": [50.0, 80.0, 100.0],
        "part_time_job_hours": [10, 0, 20], "study_hours_week": [4.0, 9.0, 9.0],
        "stress_index": [5.0, 2.0, 0.5], "attendance_pct": [80.0, 90.0, 100.0],
    })


def test_academic_features_values(small):
    out = AcademicTrajectoryFeatures().fit_transform(small)
    assert out["gpa_momentum"].tolist() == [-1.0, 0.5, 0.0]
    assert out["gpa_vs_entry"].tolist() == [-1.0, 0.0, 0.5]
    np.testing.assert_allclose(out["credit_weighted_gpa"], [1.0, 2.4, 4.0])


def test_effort_features_values(small):
    out = EffortAndLoadFeatures().fit_transform(small)
    np.testing.assert_allclose(out["work_study_ratio"], [10 / 5, 0.0, 20 / 10])
    np.testing.assert_allclose(out["study_per_stress"], [4 / 5, 9 / 2, 9 / 1])  # stress 0.5 se recorta a 1
    np.testing.assert_allclose(out["engagement_score"], [0.8 * 4, 0.9 * 9, 1.0 * 9])


def test_features_skipped_when_inputs_missing(small):
    t = AcademicTrajectoryFeatures().fit(small.drop(columns=["sem2_gpa"]))
    assert "gpa_momentum" not in t.features_
    assert "gpa_vs_entry" in t.features_


def test_transform_does_not_mutate_input(small):
    before = small.copy()
    EffortAndLoadFeatures().fit_transform(small)
    pd.testing.assert_frame_equal(small, before)


def test_feature_names_out(small):
    t = EffortAndLoadFeatures().fit(small)
    names = list(t.get_feature_names_out())
    assert names[: small.shape[1]] == list(small.columns)
    assert names[small.shape[1]:] == ["work_study_ratio", "study_per_stress", "engagement_score"]
    assert list(t.transform(small).columns) == names


def test_skewed_log_selects_columns_on_fit_only():
    rng = np.random.default_rng(0)
    train = pd.DataFrame({
        "heavy": rng.lognormal(0, 1.5, 500),
        "sym": rng.normal(10, 1, 500),
        "binary": rng.integers(0, 2, 500).astype(float),
        "neg": rng.exponential(1, 500) - 0.5,
    })
    t = SkewedLogTransformer().fit(train)
    # simetrica, binaria y con negativos quedan fuera
    assert t.skewed_cols_ == ["heavy"]
    test = pd.DataFrame({"heavy": [1.0, 100.0], "sym": [10.0, 11.0], "binary": [0.0, 1.0], "neg": [-1.0, 2.0]})
    out = t.transform(test)
    np.testing.assert_allclose(out["heavy"], np.log1p([1.0, 100.0]))
    pd.testing.assert_series_equal(out["sym"], test["sym"])


def test_skewed_log_clips_unseen_negative_values():
    rng = np.random.default_rng(1)
    train = pd.DataFrame({"heavy": rng.lognormal(0, 1.5, 300)})
    out = SkewedLogTransformer().fit(train).transform(pd.DataFrame({"heavy": [-5.0, 3.0]}))
    assert out["heavy"].notna().all() and out["heavy"].iloc[0] == 0.0


@pytest.mark.parametrize("cls", [AcademicTrajectoryFeatures, EffortAndLoadFeatures, SkewedLogTransformer])
def test_requires_dataframe(cls):
    with pytest.raises(TypeError):
        cls().fit(np.zeros((4, 3)))


def test_sklearn_contract_clone_and_params():
    t = clone(SkewedLogTransformer(threshold=2.0, min_unique=5))
    assert t.get_params() == {"threshold": 2.0, "min_unique": 5}
