"""Tests for the project dataset loaders and the train/validation/test split."""

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes

from dsm_project.contracts import ProjectDataset, TaskKind
from dsm_project.data.project_datasets import (
    BREAST_CANCER_DOCUMENTATION,
    BREAST_CANCER_IDENTIFIER,
    BREAST_CANCER_LABEL,
    BREAST_CANCER_TARGET,
    DEFAULT_RANDOM_STATE,
    DIABETES_DOCUMENTATION,
    DIABETES_FEATURES,
    DIABETES_IDENTIFIER,
    DIABETES_TARGET,
    DataSplit,
    load_breast_cancer_diagnosis,
    load_diabetes_progression,
    split_train_validation_test,
)

# ---------------------------------------------------------------- diabetes


@pytest.fixture(scope="module")
def diabetes() -> ProjectDataset:
    return load_diabetes_progression()


@pytest.fixture(scope="module")
def breast_cancer() -> ProjectDataset:
    return load_breast_cancer_diagnosis()


def test_diabetes_has_documented_shape_and_columns(diabetes: ProjectDataset) -> None:
    frame = diabetes.observations
    assert frame.shape == (442, 12)
    assert list(frame.columns) == [
        DIABETES_IDENTIFIER,
        *DIABETES_FEATURES,
        DIABETES_TARGET,
    ]
    assert frame[DIABETES_IDENTIFIER].tolist() == list(range(1, 443))


def test_diabetes_has_no_missing_values_or_duplicate_rows(
    diabetes: ProjectDataset,
) -> None:
    frame = diabetes.observations
    assert not frame.isna().any().any()
    assert not frame.drop(columns=DIABETES_IDENTIFIER).duplicated().any()


def test_diabetes_is_in_original_units_not_prescaled(
    diabetes: ProjectDataset,
) -> None:
    frame = diabetes.observations
    # Raw ages are whole years; the pre-scaled copy has values near zero.
    assert frame["age"].between(18, 80).all()
    assert frame["bmi"].between(15, 50).all()
    assert set(frame["sex"].unique()) == {1.0, 2.0}
    assert frame[DIABETES_TARGET].min() == 25
    assert frame[DIABETES_TARGET].max() == 346


def test_diabetes_matches_trusted_scikit_learn_copy(diabetes: ProjectDataset) -> None:
    trusted = load_diabetes(as_frame=True, scaled=False).frame
    ours = diabetes.observations
    np.testing.assert_array_equal(
        ours[list(DIABETES_FEATURES)].to_numpy(),
        trusted.drop(columns="target").to_numpy(),
    )
    np.testing.assert_array_equal(
        ours[DIABETES_TARGET].to_numpy(), trusted["target"].to_numpy()
    )


def test_diabetes_declares_one_regression_task(diabetes: ProjectDataset) -> None:
    task = diabetes.tasks["regression"]
    assert task.kind is TaskKind.REGRESSION
    assert task.target_column == DIABETES_TARGET
    assert task.feature_columns == DIABETES_FEATURES
    assert DIABETES_IDENTIFIER not in task.feature_columns
    diabetes.validate()


# ----------------------------------------------------------- breast cancer


def test_breast_cancer_has_documented_shape_and_class_counts(
    breast_cancer: ProjectDataset,
) -> None:
    frame = breast_cancer.observations
    assert frame.shape == (569, 33)
    assert frame[BREAST_CANCER_TARGET].sum() == 212
    assert (frame[BREAST_CANCER_TARGET] == 0).sum() == 357
    assert frame[BREAST_CANCER_IDENTIFIER].is_unique


def test_breast_cancer_positive_class_is_malignant(
    breast_cancer: ProjectDataset,
) -> None:
    frame = breast_cancer.observations
    trusted = load_breast_cancer()
    # scikit-learn codes malignant as 0, so our target must be the reverse.
    assert trusted.target_names[0] == "malignant"
    np.testing.assert_array_equal(
        frame[BREAST_CANCER_TARGET].to_numpy(), (trusted.target == 0).astype(int)
    )
    malignant_rows = frame[BREAST_CANCER_TARGET] == 1
    assert (frame.loc[malignant_rows, BREAST_CANCER_LABEL] == "malignant").all()
    assert (frame.loc[~malignant_rows, BREAST_CANCER_LABEL] == "benign").all()


def test_breast_cancer_features_are_snake_case_and_match_source(
    breast_cancer: ProjectDataset,
) -> None:
    features = breast_cancer.tasks["classification"].feature_columns
    assert len(features) == 30
    assert all(name == name.lower() and " " not in name for name in features)
    assert features[0] == "mean_radius"
    assert features[-1] == "worst_fractal_dimension"
    np.testing.assert_array_equal(
        breast_cancer.observations[list(features)].to_numpy(),
        load_breast_cancer().data,
    )


def test_breast_cancer_tasks_keep_labels_out_of_features(
    breast_cancer: ProjectDataset,
) -> None:
    classification = breast_cancer.tasks["classification"]
    unsupervised = breast_cancer.tasks["unsupervised"]
    assert classification.kind is TaskKind.CLASSIFICATION
    assert unsupervised.kind is TaskKind.UNSUPERVISED
    assert unsupervised.target_column is None
    for task in (classification, unsupervised):
        assert BREAST_CANCER_TARGET not in task.feature_columns
        assert BREAST_CANCER_LABEL not in task.feature_columns
        assert BREAST_CANCER_IDENTIFIER not in task.feature_columns


def test_loaders_return_independent_copies() -> None:
    first = load_breast_cancer_diagnosis().observations
    first.loc[:, "mean_radius"] = -1.0
    second = load_breast_cancer_diagnosis().observations
    assert (second["mean_radius"] > 0).all()


# ----------------------------------------------------------- documentation


@pytest.mark.parametrize(
    ("dataset_loader", "documentation"),
    [
        (load_diabetes_progression, DIABETES_DOCUMENTATION),
        (load_breast_cancer_diagnosis, BREAST_CANCER_DOCUMENTATION),
    ],
)
def test_every_column_is_documented(dataset_loader, documentation) -> None:
    columns = set(dataset_loader().observations.columns)
    assert columns == set(documentation.column_descriptions)
    assert all(text.strip() for text in documentation.column_descriptions.values())
    assert documentation.citation
    assert documentation.source_url.startswith("https://")
    assert documentation.cautions


def test_licenses_are_reported_as_found() -> None:
    assert "CC BY 4.0" in BREAST_CANCER_DOCUMENTATION.license
    assert DIABETES_DOCUMENTATION.license.startswith("Not stated")
    assert load_breast_cancer_diagnosis().provenance.license.startswith("CC BY 4.0")


# ------------------------------------------------------------------- split


def _table(n_rows: int = 100) -> pd.DataFrame:
    labels = np.array([1] * (n_rows // 4) + [0] * (n_rows - n_rows // 4))
    return pd.DataFrame({"x": np.arange(n_rows, dtype=float), "y": labels})


def test_split_sizes_follow_60_20_20_by_default() -> None:
    parts = split_train_validation_test(_table(100))
    assert isinstance(parts, DataSplit)
    assert (len(parts.train), len(parts.validation), len(parts.test)) == (60, 20, 20)


def test_split_parts_are_disjoint_and_cover_every_row() -> None:
    table = _table(97)
    parts = split_train_validation_test(table)
    train, validation, test = (
        set(parts.train.index),
        set(parts.validation.index),
        set(parts.test.index),
    )
    assert not train & validation
    assert not train & test
    assert not validation & test
    assert train | validation | test == set(table.index)


def test_split_is_deterministic_and_seed_dependent() -> None:
    table = _table(100)
    first = split_train_validation_test(table, random_state=DEFAULT_RANDOM_STATE)
    again = split_train_validation_test(table, random_state=DEFAULT_RANDOM_STATE)
    other = split_train_validation_test(table, random_state=1)
    assert first.test.index.equals(again.test.index)
    assert first.validation.index.equals(again.validation.index)
    assert not first.test.index.equals(other.test.index)


def test_stratified_split_keeps_class_balance(breast_cancer: ProjectDataset) -> None:
    frame = breast_cancer.observations
    overall = frame[BREAST_CANCER_TARGET].mean()
    parts = split_train_validation_test(
        frame, target=BREAST_CANCER_TARGET, stratify=True
    )
    for part in (parts.train, parts.validation, parts.test):
        assert part[BREAST_CANCER_TARGET].mean() == pytest.approx(overall, abs=0.01)


def test_split_returns_copies_and_leaves_input_unchanged() -> None:
    table = _table(50)
    before = table.copy()
    parts = split_train_validation_test(table)
    parts.train.loc[:, "x"] = -1.0
    pd.testing.assert_frame_equal(table, before)


@pytest.mark.parametrize(
    ("keyword", "value"),
    [
        ("test_size", 0.0),
        ("test_size", 1.0),
        ("test_size", "0.2"),
        ("test_size", True),
        ("validation_size", -0.1),
        ("random_state", -1),
        ("random_state", 1.5),
        ("random_state", True),
    ],
)
def test_split_rejects_invalid_settings(keyword: str, value: object) -> None:
    with pytest.raises(ValueError):
        split_train_validation_test(_table(), **{keyword: value})


def test_split_rejects_sizes_that_leave_no_training_rows() -> None:
    with pytest.raises(ValueError, match="below 1"):
        split_train_validation_test(_table(), test_size=0.5, validation_size=0.5)


def test_split_rejects_bad_tables_and_targets() -> None:
    with pytest.raises(ValueError, match="DataFrame"):
        split_train_validation_test(np.zeros((10, 2)))
    with pytest.raises(ValueError, match="at least one row"):
        split_train_validation_test(pd.DataFrame({"x": []}))
    with pytest.raises(ValueError, match="three rows"):
        split_train_validation_test(_table(2))
    with pytest.raises(ValueError, match="not in observations"):
        split_train_validation_test(_table(), target="missing")
    with pytest.raises(ValueError, match="requires a target"):
        split_train_validation_test(_table(), stratify=True)
