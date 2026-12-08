# Dataset card

This project uses two public datasets. Both ship inside scikit-learn and load
through `dsm_project.data.project_datasets`, so no file is downloaded and no
data is stored in this repository. Column-by-column descriptions are in that
module's `DIABETES_DOCUMENTATION` and `BREAST_CANCER_DOCUMENTATION`.

| | Diabetes progression | Breast Cancer Wisconsin (Diagnostic) |
| --- | --- | --- |
| Used in | `notebooks/01-regression-diabetes-progression.ipynb` | `notebooks/02-classification-breast-cancer-diagnosis.ipynb`, `notebooks/03-unsupervised-structure-in-tumor-measurements.ipynb` |
| Loader | `load_diabetes_progression()` | `load_breast_cancer_diagnosis()` |
| Rows x features | 442 x 10 | 569 x 30 |
| Target | `progression` (regression) | `malignant` (1 = malignant, 0 = benign) |

## Identity and provenance

### Diabetes progression

- **Dataset name:** Diabetes data from Efron, Hastie, Johnstone and Tibshirani (2004).
- **Source owner:** the authors of the paper below. The page cited by scikit-learn, <https://www4.stat.ncsu.edu/~boos/var.select/diabetes.html>, says the data came from Trevor Hastie's LARS software page and the R package `lars`.
- **Citation:** Efron, B., Hastie, T., Johnstone, I. and Tibshirani, R. (2004). Least Angle Regression. *Annals of Statistics*, 32(2), 407-499.
- **Retrieval method and date:** `sklearn.datasets.load_diabetes(as_frame=True, scaled=False)` from the copy bundled with scikit-learn (version 1.9.1 in `uv.lock` at the time of writing). The source pages were checked on 2026-12-03.
- **License or access agreement:** **not stated.** We checked three places on 2026-12-03 and none of them states a license or terms of use:
  - the source page
  - scikit-learn's dataset documentation (its BSD license covers the software, not this data)
  - the paper

  We use the data only for non-commercial coursework, with citation, and we don't redistribute it.
- **Immutable version:** pinned by the locked scikit-learn version in `uv.lock`. Tests check that our loader matches scikit-learn's copy exactly, with 442 rows and a target ranging from 25 to 346.

### Breast Cancer Wisconsin (Diagnostic)

- **Dataset name:** Breast Cancer Wisconsin (Diagnostic).
- **Source owner:** UCI Machine Learning Repository. Creators: W. H. Wolberg, W. N. Street and O. L. Mangasarian, University of Wisconsin. Donated to UCI on 1995-10-31.
- **Citation:** Wolberg, W., Mangasarian, O., Street, N. and Street, W. (1993). Breast Cancer Wisconsin (Diagnostic) [Dataset]. UCI Machine Learning Repository. <https://doi.org/10.24432/C5DW2B>
- **Retrieval method and date:** `sklearn.datasets.load_breast_cancer(as_frame=True)`, which scikit-learn describes as a copy of the UCI dataset. Source page checked on 2026-12-03: <https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic>
- **License or access agreement:** Creative Commons Attribution 4.0 International (CC BY 4.0), as stated on the UCI page. It allows sharing and adaptation with credit, and we give that credit here and in the notebooks.
- **Immutable version:** UCI DOI 10.24432/C5DW2B, plus the locked scikit-learn version. Tests check 569 rows, 212 malignant and 357 benign, with features identical to scikit-learn's copy.

## Observation and sampling

### Diabetes progression

- **One row:** one diabetes patient. It holds measurements taken at baseline and a disease-progression score one year later.
- **Population:** 442 patients from one published study. The recruitment method, location and dates are not described in the sources we checked.
- **Dependence:** each patient appears once. No time, site or batch information is given, so we treat rows as independent and split them at random.
- **Boundaries:** the target is measured one year after the features, so every feature is available at prediction time.

### Breast Cancer Wisconsin (Diagnostic)

- **One row:** one breast mass. Its features come from a digitized image of a fine-needle aspirate (FNA) and describe the cell nuclei in that image.
- **Population:** patients seen at the University of Wisconsin Hospitals in the early 1990s.
- **Dependence:** the sources do not say whether any patient has more than one mass, so we assume rows are independent. That is a limitation, not a verified fact.
- **Boundaries:** none are recorded (no dates or sites). We split at random, stratified by diagnosis.

## Schema and measurement

### Diabetes progression

| Column | Meaning and units |
| --- | --- |
| `patient_id` | Row number added by our loader (1-442) |
| `age` | Age in years |
| `sex` | Coded 1 or 2. **The source does not say which code is which.** |
| `bmi` | Body mass index (kg/m²) |
| `blood_pressure` | Average blood pressure. Units are not given. |
| `total_cholesterol` | Total serum cholesterol (`s1`, tc) |
| `ldl` | Low-density lipoproteins (`s2`) |
| `hdl` | High-density lipoproteins (`s3`) |
| `cholesterol_hdl_ratio` | Total cholesterol / HDL (`s4`, tch) |
| `log_triglycerides` | `s5` (ltg). The source says "possibly" the log of serum triglycerides. |
| `glucose` | Blood sugar level (`s6`, glu) |
| `progression` | **Target:** a unitless disease-progression score one year after baseline |

- **Missing values:** none.
- **Leakage risk:** scikit-learn's default copy (`scaled=True`) is centered and scaled using all 442 rows, which would let test rows shape the preprocessing. We load the raw values and fit any scaling inside a pipeline on training rows only.

### Breast Cancer Wisconsin (Diagnostic)

Ten nucleus measurements, each summarized three ways, give 30 features:

- **Measurements:** radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry and fractal dimension.
- **Summaries:** `mean_*`, `*_error` (standard error) and `worst_*` (mean of the three largest values).

Other columns:

| Column | Meaning |
| --- | --- |
| `tumor_id` | Row number added by our loader (1-569) |
| `malignant` | **Target:** 1 = malignant, 0 = benign. scikit-learn's coding is reversed (0 = malignant). We reverse it so the class we most need to find is the positive class. |
| `diagnosis` | The same label as text, for plots and tables only. Never used as a feature. |

- **Units:** not stated for the image measurements. They come from the image analysis, not from physical lengths we can verify.
- **Missing values:** none.
- **Leakage risk:** `malignant` and `diagnosis` are excluded from every task's feature list, and a test checks this. In clustering (notebook 03), the diagnosis is used only to evaluate clusters after fitting.

## Data access and privacy

- **Nothing to download or commit:** both datasets load from the installed scikit-learn package. No credentials are needed. CI uses the same offline copies, so no fixture file is needed.
- **Privacy:** both datasets are public and contain no names or direct identifiers. Our `patient_id` and `tumor_id` columns are just row numbers. Even so, they are medical records, and we don't try to link them to any other data.
- **Storage:** `data/local/` stays empty and ignored by Git.

## Representativeness and limitations

- **Small, single-source samples.** These are one study (diabetes) and one hospital in the early 1990s (breast cancer). Results are not evidence about other populations, clinics, imaging equipment or time periods.
- **Class imbalance.** The breast cancer data is 37% malignant and 63% benign. Notebook 02 reports recall for the malignant class and a majority-class baseline instead of relying on accuracy alone.
- **Subgroups.** The diabetes data includes sex, coded without documentation. Notebook 01 checks errors by sex code but cannot interpret which group is which. The breast cancer data has no demographic columns, so fairness across groups cannot be checked.
- **Label limitations.** The diabetes progression score is not defined in clinical units. The breast cancer labels come from the original study's diagnosis process, which we cannot audit.
- **Not for clinical use.** These models are teaching examples. They must not be used to diagnose, screen or treat anyone.
