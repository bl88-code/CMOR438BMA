"""Mathematical, comparison, and failure tests for PCA."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms import create_student_algorithm
from dsm_project.algorithms.student.pca import PCA


def _pca_problem() -> np.ndarray:
    """Generate reproducible data with unequal feature variances."""

    rng = np.random.default_rng(438)
    features = rng.normal(size=(200, 4))
    features[:, 0] *= 4.0
    features[:, 1] *= 2.0
    features[:, 2] += 0.5 * features[:, 0]
    return features + np.array([5.0, -2.0, 3.0, 1.0])


def test_hand_computed_principal_component() -> None:
    features = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]])

    model = PCA(n_components=1).fit(features)

    np.testing.assert_allclose(model.mean_, [2.5, 2.5])
    np.testing.assert_allclose(
        model.components_, [[1.0 / np.sqrt(2), 1.0 / np.sqrt(2)]]
    )
    np.testing.assert_allclose(model.explained_variance_, [10.0 / 3.0])
    np.testing.assert_allclose(model.explained_variance_ratio_, [1.0])


def test_transformed_dimensions_and_fitted_attributes() -> None:
    features = _pca_problem()
    model = PCA(n_components=2)
    transformed = model.fit_transform(features)

    assert transformed.shape == (200, 2)
    assert model.components_.shape == (2, 4)
    assert model.mean_.shape == (4,)
    assert model.singular_values_.shape == (2,)
    assert model.explained_variance_.shape == (2,)
    assert model.explained_variance_ratio_.shape == (2,)
    assert model.n_components_ == 2
    assert model.n_features_in_ == 4
    assert model.n_samples_ == 200


def test_components_are_orthonormal() -> None:
    model = PCA().fit(_pca_problem())

    np.testing.assert_allclose(
        model.components_ @ model.components_.T,
        np.eye(model.n_components_),
        atol=1e-12,
    )


def test_explained_variance_is_nonnegative_and_descending() -> None:
    model = PCA().fit(_pca_problem())

    assert np.all(model.explained_variance_ >= 0.0)
    assert np.all(np.diff(model.explained_variance_) <= 0.0)
    assert np.all(model.explained_variance_ratio_ >= 0.0)


def test_full_components_explain_all_variance() -> None:
    features = _pca_problem()
    model = PCA().fit(features)

    assert model.explained_variance_ratio_.sum() == pytest.approx(1.0)
    assert model.explained_variance_.sum() == pytest.approx(
        np.var(features, axis=0, ddof=1).sum()
    )


def test_truncated_variance_uses_total_original_variance() -> None:
    features = _pca_problem()
    full = PCA().fit(features)
    reduced = PCA(n_components=2).fit(features)

    np.testing.assert_allclose(
        reduced.explained_variance_ratio_,
        full.explained_variance_ratio_[:2],
    )

    assert 0.0 < reduced.explained_variance_ratio_.sum() < 1.0


def test_full_reconstruction_recovers_original_features() -> None:
    features = _pca_problem()
    model = PCA()

    transformed = model.fit_transform(features)
    reconstructed = model.inverse_transform(transformed)

    np.testing.assert_allclose(reconstructed, features, atol=1e-12)


def test_reconstruction_error_decreases_with_more_components() -> None:
    features = _pca_problem()
    errors = []

    for n_components in range(1, 5):
        model = PCA(n_components=n_components)
        transformed = model.fit_transform(features)
        reconstructed = model.inverse_transform(transformed)
        errors.append(np.mean((features - reconstructed) ** 2))

    assert np.all(np.diff(errors) <= 1e-12)
    assert errors[-1] == pytest.approx(0.0, abs=1e-12)


def test_transformed_training_data_is_centered_and_uncorrelated() -> None:
    model = PCA(n_components=3)
    transformed = model.fit_transform(_pca_problem())

    np.testing.assert_allclose(transformed.mean(axis=0), np.zeros(3), atol=1e-12)
    np.testing.assert_allclose(
        np.cov(transformed, rowvar=False),
        np.diag(model.explained_variance_),
        atol=1e-12,
    )


def test_fit_is_repeatable_and_component_signs_are_deterministic() -> None:
    features = _pca_problem()

    first = PCA().fit(features)
    second = PCA().fit(features)

    np.testing.assert_array_equal(first.components_, second.components_)

    max_indices = np.argmax(np.abs(first.components_), axis=1)
    largest_loadings = first.components_[np.arange(first.n_components_), max_indices]

    assert np.all(largest_loadings >= 0.0)


@pytest.mark.parametrize("n_components", [1, 2, 4, None])
def test_agrees_with_trusted_pca(
    n_components: int | None,
) -> None:
    features = _pca_problem()

    model = PCA(n_components=n_components).fit(features)
    trusted = SklearnPCA(n_components=n_components, svd_solver="full").fit(features)

    np.testing.assert_allclose(model.mean_, trusted.mean_)
    np.testing.assert_allclose(
        model.explained_variance_,
        trusted.explained_variance_,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        model.explained_variance_ratio_,
        trusted.explained_variance_ratio_,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        model.singular_values_,
        trusted.singular_values_,
        atol=1e-10,
    )

    # Principal component directions are equivalent up to sign.
    signs = np.sign(np.sum(model.components_ * trusted.components_, axis=1))

    np.testing.assert_allclose(
        model.components_,
        trusted.components_ * signs[:, np.newaxis],
        atol=1e-10,
    )

    np.testing.assert_allclose(
        model.transform(features),
        trusted.transform(features) * signs,
        atol=1e-10,
    )

    np.testing.assert_allclose(
        model.inverse_transform(model.transform(features)),
        trusted.inverse_transform(trusted.transform(features)),
        atol=1e-10,
    )


def test_transform_uses_training_mean_for_new_observations() -> None:
    features = _pca_problem()
    model = PCA(n_components=2).fit(features)

    new_features = np.array([[10.0, 2.0, 5.0, 3.0]])
    expected = (new_features - model.mean_) @ model.components_.T

    np.testing.assert_allclose(model.transform(new_features), expected)


def test_fit_does_not_modify_input() -> None:
    features = _pca_problem()
    original = features.copy()

    PCA(n_components=2).fit_transform(features)

    np.testing.assert_array_equal(features, original)


def test_constant_features_have_zero_explained_variance() -> None:
    features = np.ones((10, 3))

    with np.errstate(divide="raise", invalid="raise"):
        model = PCA().fit(features)
        transformed = model.transform(features)

    np.testing.assert_allclose(model.explained_variance_, 0.0)
    np.testing.assert_allclose(model.explained_variance_ratio_, 0.0)
    np.testing.assert_allclose(transformed, 0.0)
    np.testing.assert_allclose(model.inverse_transform(transformed), features)


def test_more_features_than_samples() -> None:
    rng = np.random.default_rng(7)
    features = rng.normal(size=(3, 8))

    model = PCA()
    transformed = model.fit_transform(features)

    assert model.n_components_ == 3
    assert transformed.shape == (3, 3)

    np.testing.assert_allclose(
        model.inverse_transform(transformed),
        features,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    ("n_components", "message"),
    [
        (0, "n_components must be at least 1"),
        (-1, "n_components must be at least 1"),
        (1.5, "n_components must be an integer"),
        (True, "n_components must be an integer"),
    ],
)
def test_rejects_invalid_hyperparameters(n_components: int, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        PCA(n_components=n_components)


def test_rejects_too_many_components() -> None:
    with pytest.raises(ValueError, match="n_components"):
        PCA(n_components=5).fit(_pca_problem())


def test_revalidates_parameters_changed_by_set_params() -> None:
    model = PCA(n_components=2)
    model.set_params(n_components=0)

    with pytest.raises(ValueError, match="n_components"):
        model.fit(_pca_problem())


@pytest.mark.parametrize(
    ("features", "message"),
    [
        ([1.0, 2.0], "two-dimensional"),
        ([[1.0, 2.0]], "at least 2"),
        ([[1.0], [np.nan]], "finite"),
        ([[1.0], [np.inf]], "finite"),
        ([["a"], ["b"]], "numeric"),
        ([[], []], "at least one feature column"),
    ],
)
def test_rejects_invalid_features(features: list, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        PCA().fit(features)


def test_rejects_use_before_fit() -> None:
    model = PCA()

    with pytest.raises(RuntimeError, match="fit must be called"):
        model.transform([[1.0, 2.0]])

    with pytest.raises(RuntimeError, match="fit must be called"):
        model.inverse_transform([[1.0]])


def test_rejects_incorrect_feature_dimensions() -> None:
    model = PCA(n_components=2).fit(_pca_problem())

    with pytest.raises(ValueError, match="must have 4 feature column"):
        model.transform([[1.0, 2.0]])

    with pytest.raises(ValueError, match="must have 2 feature column"):
        model.inverse_transform([[1.0]])


def test_targets_do_not_affect_pca() -> None:
    features = _pca_problem()
    targets = np.arange(features.shape[0])

    first = PCA(n_components=2).fit(features)
    second = PCA(n_components=2).fit(features, targets)

    np.testing.assert_allclose(first.components_, second.components_)
    np.testing.assert_allclose(first.explained_variance_, second.explained_variance_)


def test_works_with_sklearn_pipelines_and_cloning() -> None:
    features = _pca_problem()
    model = PCA(n_components=2)

    pipeline = make_pipeline(StandardScaler(), model)
    transformed = pipeline.fit_transform(features)

    assert clone(model).get_params() == model.get_params()
    assert transformed.shape == (200, 2)


def test_registry_creates_this_estimator() -> None:
    model = create_student_algorithm("pca", n_components=2)

    assert isinstance(model, PCA)
    assert model.n_components == 2
