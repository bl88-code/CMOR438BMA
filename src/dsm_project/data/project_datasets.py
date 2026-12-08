"""Load, document and split the team's two public datasets.

Every project notebook loads its data through this module, so the source,
license, column meanings and split rules live in one tested place instead of
being repeated in each notebook.

Datasets
--------
Diabetes progression (regression, notebook 01)
    442 patients, ten baseline measurements, and a quantitative measure of
    disease progression one year later. Loaded in its original, unscaled
    units. scikit-learn's default copy is centered and scaled using all 442
    rows, which would let test rows influence training-time preprocessing.
Breast Cancer Wisconsin (Diagnostic) (classification and clustering,
notebooks 02 and 03)
    569 tumors described by 30 measurements of cell nuclei. 212 are malignant
    and 357 benign. Here ``malignant == 1`` is the positive class. scikit-learn
    codes malignant as 0, so this module reverses that coding.

Both datasets ship inside scikit-learn, so nothing is downloaded and no data
file is stored in the repository.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real

import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.model_selection import train_test_split

from dsm_project.contracts import (
    DatasetProvenance,
    ProjectDataset,
    TaskDefinition,
    TaskKind,
)

DEFAULT_RANDOM_STATE = 438
"""Seed used by every notebook split so results can be reproduced."""

DIABETES_IDENTIFIER = "patient_id"
DIABETES_TARGET = "progression"
DIABETES_FEATURES = (
    "age",
    "sex",
    "bmi",
    "blood_pressure",
    "total_cholesterol",
    "ldl",
    "hdl",
    "cholesterol_hdl_ratio",
    "log_triglycerides",
    "glucose",
)
# scikit-learn's short names, in the same order as DIABETES_FEATURES.
_DIABETES_SOURCE_NAMES = ("age", "sex", "bmi", "bp", "s1", "s2", "s3", "s4", "s5", "s6")

BREAST_CANCER_IDENTIFIER = "tumor_id"
BREAST_CANCER_TARGET = "malignant"
BREAST_CANCER_LABEL = "diagnosis"


def _snake_case(name: str) -> str:
    """Turn a scikit-learn feature name such as ``mean radius`` into ``mean_radius``."""

    return name.strip().lower().replace(" ", "_")


def _describe_nucleus_feature(name: str) -> str:
    """Explain one of the 30 breast cancer features in plain words."""

    if name.startswith("mean "):
        return f"Mean {name.removeprefix('mean ')} of the cell nuclei in the image"
    if name.startswith("worst "):
        measure = name.removeprefix("worst ")
        return f"Worst {measure}: mean of the three largest values among the nuclei"
    measure = name.removesuffix(" error")
    return f"Standard error of {measure} across the cell nuclei in the image"


@dataclass(frozen=True)
class DatasetDocumentation:
    """Human-readable facts a notebook and the dataset card must report.

    Attributes
    ----------
    title : str
        Full dataset name.
    citation : str
        Citation the source asks users to give.
    source_url : str
        Page that describes the original data.
    license : str
        License as stated by the source, or an explicit statement that none
        is stated.
    observation_unit : str
        What one row represents.
    column_descriptions : dict of str to str
        Meaning and units of every column the loader returns.
    cautions : tuple of str
        Known limitations a notebook should discuss.
    """

    title: str
    citation: str
    source_url: str
    license: str
    observation_unit: str
    column_descriptions: dict[str, str]
    cautions: tuple[str, ...]


@dataclass(frozen=True)
class DataSplit:
    """Disjoint train, validation and test partitions of one table.

    Attributes
    ----------
    train : pandas.DataFrame
        Rows used to fit models and preprocessing.
    validation : pandas.DataFrame
        Rows used to compare models and choose hyperparameters.
    test : pandas.DataFrame
        Rows used once, at the end, to report final performance.
    """

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


DIABETES_DOCUMENTATION = DatasetDocumentation(
    title="Diabetes progression (Efron, Hastie, Johnstone and Tibshirani, 2004)",
    citation=(
        "Efron, B., Hastie, T., Johnstone, I. and Tibshirani, R. (2004). "
        "Least Angle Regression. Annals of Statistics, 32(2), 407-499. "
        "Data distributed with scikit-learn (sklearn.datasets.load_diabetes)."
    ),
    source_url="https://www4.stat.ncsu.edu/~boos/var.select/diabetes.html",
    license=(
        "Not stated. Neither the source page, the scikit-learn documentation "
        "nor the original paper states a license or terms of use. Used here "
        "for non-commercial coursework only, with citation."
    ),
    observation_unit="One diabetes patient at baseline",
    column_descriptions={
        DIABETES_IDENTIFIER: "Row number assigned by this loader (1 to 442)",
        "age": "Age in years",
        "sex": "Sex coded 1 or 2; the source does not say which code is which",
        "bmi": "Body mass index (kg/m^2)",
        "blood_pressure": "Average blood pressure (source gives no units)",
        "total_cholesterol": "Total serum cholesterol (source column s1, tc)",
        "ldl": "Low-density lipoproteins (source column s2)",
        "hdl": "High-density lipoproteins (source column s3)",
        "cholesterol_hdl_ratio": "Total cholesterol / HDL (source column s4, tch)",
        "log_triglycerides": (
            "Source column s5 (ltg), described as 'possibly log of serum "
            "triglycerides level'"
        ),
        "glucose": "Blood sugar level (source column s6, glu)",
        DIABETES_TARGET: (
            "Quantitative measure of disease progression one year after "
            "baseline (unitless score, 25 to 346)"
        ),
    },
    cautions=(
        "Only 442 patients from one study; results may not transfer to "
        "other populations.",
        "Units are not documented for several serum measurements.",
        "The meaning of the sex codes is not documented.",
        "The progression score is not defined in clinical units.",
    ),
)

BREAST_CANCER_DOCUMENTATION = DatasetDocumentation(
    title="Breast Cancer Wisconsin (Diagnostic)",
    citation=(
        "Wolberg, W., Mangasarian, O., Street, N. and Street, W. (1993). "
        "Breast Cancer Wisconsin (Diagnostic) [Dataset]. UCI Machine Learning "
        "Repository. https://doi.org/10.24432/C5DW2B"
    ),
    source_url="https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic",
    license="CC BY 4.0 (Creative Commons Attribution 4.0 International)",
    observation_unit=(
        "One breast mass, described from a digitized image of a fine-needle aspirate"
    ),
    column_descriptions={
        BREAST_CANCER_IDENTIFIER: "Row number assigned by this loader (1 to 569)",
        BREAST_CANCER_TARGET: "1 if the mass was diagnosed malignant, 0 if benign",
        BREAST_CANCER_LABEL: "Text label: 'malignant' or 'benign'",
        **{
            _snake_case(name): _describe_nucleus_feature(name)
            for name in load_breast_cancer().feature_names
        },
    },
    cautions=(
        "Collected at one institution (University of Wisconsin) in the early "
        "1990s; not evidence about other clinics, imaging equipment or "
        "patient populations.",
        "Classes are imbalanced: 212 malignant versus 357 benign.",
        "No demographic information, so subgroup fairness cannot be checked.",
        "Coursework only; must not be used to make medical decisions.",
    ),
)


def load_diabetes_progression() -> ProjectDataset:
    """Load the diabetes progression data in original, unscaled units.

    Returns
    -------
    ProjectDataset
        Observations with a ``patient_id`` identifier, the ten features in
        ``DIABETES_FEATURES`` and the ``progression`` target. The dataset has
        one regression task named ``"diabetes_progression"``.

    Notes
    -----
    Scale features inside a pipeline fitted on training rows only. The
    pre-scaled scikit-learn copy is avoided on purpose, because its scaling
    used every row, including future test rows.

    Examples
    --------
    >>> dataset = load_diabetes_progression()
    >>> dataset.observations.shape
    (442, 12)
    """

    bunch = load_diabetes(as_frame=True, scaled=False)
    observations = bunch.frame.rename(
        columns=dict(zip(_DIABETES_SOURCE_NAMES, DIABETES_FEATURES, strict=True))
        | {"target": DIABETES_TARGET}
    ).copy()
    observations.insert(0, DIABETES_IDENTIFIER, range(1, len(observations) + 1))

    dataset = ProjectDataset(
        observations=observations,
        identifier=DIABETES_IDENTIFIER,
        tasks={
            "regression": TaskDefinition(
                name="diabetes_progression",
                kind=TaskKind.REGRESSION,
                feature_columns=DIABETES_FEATURES,
                target_column=DIABETES_TARGET,
                metric="rmse",
            )
        },
        provenance=DatasetProvenance(
            name=DIABETES_DOCUMENTATION.title,
            source=DIABETES_DOCUMENTATION.source_url,
            license=DIABETES_DOCUMENTATION.license,
            observation_unit=DIABETES_DOCUMENTATION.observation_unit,
        ),
    )
    dataset.validate()
    return dataset


def load_breast_cancer_diagnosis() -> ProjectDataset:
    """Load the Breast Cancer Wisconsin (Diagnostic) data.

    Returns
    -------
    ProjectDataset
        Observations with a ``tumor_id`` identifier, 30 snake_case features,
        a ``malignant`` target (1 = malignant, 0 = benign) and a text
        ``diagnosis`` label. It has two tasks:

        - ``"classification"``: predict ``malignant``. Recall on the
          malignant class is the headline metric, because a missed cancer
          costs more than a false alarm.
        - ``"unsupervised"``: the same 30 features with no target. Use
          ``malignant`` only to evaluate clusters, never to fit them.

    Examples
    --------
    >>> dataset = load_breast_cancer_diagnosis()
    >>> int(dataset.observations["malignant"].sum())
    212
    """

    bunch = load_breast_cancer(as_frame=True)
    features = tuple(_snake_case(name) for name in bunch.feature_names)
    observations = bunch.data.copy()
    observations.columns = list(features)
    # scikit-learn codes malignant as 0; reverse it so the positive class is 1.
    observations[BREAST_CANCER_TARGET] = (bunch.target == 0).astype(int)
    observations[BREAST_CANCER_LABEL] = observations[BREAST_CANCER_TARGET].map(
        {1: "malignant", 0: "benign"}
    )
    observations.insert(0, BREAST_CANCER_IDENTIFIER, range(1, len(observations) + 1))

    dataset = ProjectDataset(
        observations=observations,
        identifier=BREAST_CANCER_IDENTIFIER,
        tasks={
            "classification": TaskDefinition(
                name="breast_cancer_diagnosis",
                kind=TaskKind.CLASSIFICATION,
                feature_columns=features,
                target_column=BREAST_CANCER_TARGET,
                metric="recall",
            ),
            "unsupervised": TaskDefinition(
                name="tumor_measurement_structure",
                kind=TaskKind.UNSUPERVISED,
                feature_columns=features,
                target_column=None,
                metric="silhouette",
            ),
        },
        provenance=DatasetProvenance(
            name=BREAST_CANCER_DOCUMENTATION.title,
            source=BREAST_CANCER_DOCUMENTATION.source_url,
            license=BREAST_CANCER_DOCUMENTATION.license,
            observation_unit=BREAST_CANCER_DOCUMENTATION.observation_unit,
        ),
    )
    dataset.validate()
    return dataset


def _check_fraction(value: object, name: str) -> float:
    """Return ``value`` as a float strictly between 0 and 1, or raise."""

    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a number between 0 and 1, got {value!r}")
    fraction = float(value)
    if not 0.0 < fraction < 1.0:
        raise ValueError(f"{name} must be strictly between 0 and 1, got {fraction}")
    return fraction


def split_train_validation_test(
    observations: pd.DataFrame,
    *,
    target: str | None = None,
    test_size: float = 0.2,
    validation_size: float = 0.2,
    stratify: bool = False,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> DataSplit:
    """Split rows once into disjoint train, validation and test tables.

    The test rows are set aside first. The validation rows are then taken
    from what remains. Both sizes are fractions of the whole table, so the
    defaults give a 60/20/20 split.

    Parameters
    ----------
    observations : pandas.DataFrame
        Table to split. It is not modified.
    target : str, optional
        Target column. Required when ``stratify`` is True.
    test_size : float, default=0.2
        Fraction of all rows placed in the test set, strictly between 0 and 1.
    validation_size : float, default=0.2
        Fraction of all rows placed in the validation set, strictly between
        0 and 1. ``test_size + validation_size`` must be below 1.
    stratify : bool, default=False
        Keep class proportions the same in all three parts. Use this for
        classification.
    random_state : int, default=438
        Non-negative seed, so the split is identical every run.

    Returns
    -------
    DataSplit
        Copies of the three partitions, with original row labels kept.

    Raises
    ------
    ValueError
        If the table is empty or too small, a size is out of range,
        ``random_state`` is not a non-negative integer, or ``target`` is
        missing or not in the table when it is needed.
    """

    if not isinstance(observations, pd.DataFrame):
        raise ValueError("observations must be a pandas DataFrame")
    if observations.empty:
        raise ValueError("observations must contain at least one row")
    test_fraction = _check_fraction(test_size, "test_size")
    validation_fraction = _check_fraction(validation_size, "validation_size")
    if test_fraction + validation_fraction >= 1.0:
        raise ValueError(
            "test_size + validation_size must be below 1 so rows remain for training"
        )
    if (
        isinstance(random_state, bool)
        or not isinstance(random_state, Integral)
        or random_state < 0
    ):
        raise ValueError(
            f"random_state must be a non-negative integer, got {random_state!r}"
        )
    if target is not None and target not in observations.columns:
        raise ValueError(f"target column {target!r} is not in observations")
    if stratify and target is None:
        raise ValueError("stratify=True requires a target column")
    if len(observations) < 3:
        raise ValueError("at least three rows are needed for three partitions")

    labels = observations[target] if stratify else None
    remaining, test = train_test_split(
        observations,
        test_size=test_fraction,
        stratify=labels,
        random_state=int(random_state),
    )
    # Validation is a fraction of the whole table, so rescale it to the rows left.
    validation_share = validation_fraction / (1.0 - test_fraction)
    train, validation = train_test_split(
        remaining,
        test_size=validation_share,
        stratify=remaining[target] if stratify else None,
        random_state=int(random_state),
    )
    return DataSplit(train=train.copy(), validation=validation.copy(), test=test.copy())
