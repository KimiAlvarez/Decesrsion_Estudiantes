import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

from src.pipelines import ALL_CUSTOM, build_preprocessor, with_model
from tests.conftest import make_students

DROP = ["student_id", "dropout", "final_gpa"]


def features(df):
    return df.drop(columns=DROP)


def test_preprocessor_output_is_finite_even_with_missing_values():
    X = features(make_students(with_nans=True))
    out = build_preprocessor(X, scale=True).fit_transform(X)
    assert isinstance(out, np.ndarray) and np.isfinite(out).all()


def test_feature_names_match_output_width_and_include_custom_features():
    X = features(make_students())
    pre = build_preprocessor(X, scale=True).fit(X)
    names = pre.get_feature_names_out()
    assert len(names) == pre.transform(X).shape[1]
    for new in ["gpa_momentum", "gpa_vs_entry", "credit_weighted_gpa",
                "work_study_ratio", "study_per_stress", "engagement_score"]:
        assert new in names


def test_baseline_has_no_custom_features():
    X = features(make_students())
    n_base = len(build_preprocessor(X, scale=True, use_custom=False).fit(X).get_feature_names_out())
    n_full = len(build_preprocessor(X, scale=True, use_custom=True).fit(X).get_feature_names_out())
    assert n_full == n_base + 6


def test_no_leakage_statistics_come_from_train_only():
    df = make_students(n=1600)
    X = features(df)
    train, test = X.iloc[:1200].copy(), X.iloc[1200:].copy()
    test["attendance_pct"] = test["attendance_pct"] + 50  # test claramente desplazado
    pre = build_preprocessor(train, scale=True).fit(train)
    names = list(pre.get_feature_names_out())
    j = names.index("attendance_pct")
    assert abs(pre.transform(train)[:, j].mean()) < 1e-6      # train queda centrado
    assert pre.transform(test)[:, j].mean() > 2.0              # test NO se re-centra con sus propios datos


def test_unseen_category_does_not_break_transform():
    X = features(make_students())
    pre = build_preprocessor(X, scale=True).fit(X)
    new = X.head(5).copy()
    new["program"] = "Astronomy"
    assert np.isfinite(pre.transform(new)).all()


def test_early_warning_scenario_skips_momentum_without_sem2():
    X = features(make_students()).drop(columns=["sem2_gpa"])
    names = build_preprocessor(X, scale=False).fit(X).get_feature_names_out()
    assert "gpa_momentum" not in names and "gpa_vs_entry" in names


def test_preprocessor_inside_pipeline_works_with_cross_validation():
    df = make_students()
    X, y = features(df), df["dropout"]
    pipe = with_model(build_preprocessor(X, scale=True), LogisticRegression(max_iter=500))
    scores = cross_val_score(pipe, X, y, cv=3, scoring="roc_auc")
    assert len(scores) == 3 and np.isfinite(scores).all()


def test_invalid_custom_group_raises():
    X = features(make_students())
    with pytest.raises(ValueError):
        build_preprocessor(X, use_custom=("academic", "inexistente"))
    assert set(ALL_CUSTOM) == {"academic", "effort", "log"}
