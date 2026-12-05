"""Dataset registry and transparent dataset-specific loaders.

Every loader returns a feature DataFrame and a target Series. The registry
records decisions that cannot be inferred safely from column names, so they
remain visible to a student and to the reproduction report.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.io import arff

from .config import RAW_DIR


@dataclass(frozen=True)
class DatasetSpec:
    """The few facts needed to load and label one dataset."""

    name: str
    relative_path: str
    target: str
    positive: str | int
    binary: bool = True
    status: str = "included"
    notes: str = ""


# The dictionary key is the dataset ID; each entry describes that dataset.
SPECS = {
    "D1": DatasetSpec(
        name="Heart comprehensive",
        relative_path="Heart Disease Dataset (Comprehensive)/heart_statlog_cleveland_hungary_final.csv",
        target="target",
        positive=1,
        notes="272 duplicate rows reported in supplied file.",
    ),
    "D2": DatasetSpec(
        name="UCI Cleveland heart",
        relative_path="Health care Heart attack possibility/processed.cleveland.data",
        target="num",
        positive=1,
        notes="Target 0 means no disease; target values 1-4 are collapsed to positive. The supplied file has 303 records.",
    ),
    "D3": DatasetSpec(
        name="Heart disease",
        relative_path="Heart Disease Dataset/heart.csv",
        target="target",
        positive=1,
        notes="Large duplicate count; duplicates are removed in the corrected run.",
    ),
    "D4": DatasetSpec(
        name="Heart failure",
        relative_path="Heart Failure Prediction/heart_failure_clinical_records_dataset.csv",
        target="DEATH_EVENT",
        positive=1,
        notes="Death-event prediction is a clinical outcome, not diagnosis.",
    ),
    "D5": DatasetSpec(
        name="Liver disorders",
        relative_path="Liver Disorders/bupa.data",
        target="selector",
        positive=1,
        notes="The UCI selector field is used because no other target exists; it is not a confirmed disease diagnosis. Four exact duplicate rows are retained in the current corrected run.",
    ),
    "D6": DatasetSpec(
        name="Indian liver patient",
        relative_path="Indian liver patient dataset/Indian Liver Patient Dataset (ILPD).csv",
        target="target",
        positive=1,
        notes="The supplied file has 583 records. Thirteen exact duplicate rows are retained in the current corrected run.",
    ),
    "D7": DatasetSpec(
        name="COVID liver cancer",
        relative_path="COVID-19 Effect on Liver Cancer Prediction/covid-liver.csv",
        target="Alive_Dead",
        positive="Dead",
        status="review",
        notes="Target is survival status; post-diagnosis treatment/follow-up features are potential leakage. Excluded from default comparison.",
    ),
    "D8": DatasetSpec(
        name="Early-stage diabetes",
        relative_path="Early-stage diabetes risk prediction dataset/diabetes_data_upload.csv",
        target="class",
        positive="Positive",
        notes="269 duplicate rows in supplied file.",
    ),
    "D9": DatasetSpec(
        name="Pima diabetes",
        relative_path="Diabetes prediction with the KNN algorithm/diabetes.csv",
        target="Outcome",
        positive=1,
        notes="Zero values in clinical measurements may encode missingness; handled as documented numeric values in baseline loader.",
    ),
    "D10": DatasetSpec(
        name="Diabetes 2019",
        relative_path="Diabetes Dataset 2019/diabetes_dataset__2019.csv",
        target="Diabetic",
        positive="yes",
        notes="Whitespace is stripped. After normalization, 624 exact duplicate rows are removed in the corrected run.",
    ),
    "D11": DatasetSpec(
        name="Diabetic retinopathy",
        relative_path="Diabetic Retinopathy Debrecen Data Set/messidor_features.arff",
        target="Class",
        positive=1,
        notes="ARFF source; 5 duplicate rows.",
    ),
    "D12": DatasetSpec(
        name="Chronic kidney",
        relative_path="Chronic Kidney Dataset/kidney_disease.csv",
        target="classification",
        positive="ckd",
        notes="String target has trailing tabs; id is excluded; many missing values.",
    ),
    "D13": DatasetSpec(
        name="Chronic kidney numeric",
        relative_path="Chronic Kidney Disease2/new_model.csv",
        target="Class",
        positive=1,
        notes="Supplied file is already numeric and has no missing values.",
    ),
    "D14": DatasetSpec(
        name="Kidney stone",
        relative_path="Kidney Stone Dataset/kidney-stone-dataset.csv",
        target="target",
        positive=1,
        notes="Unnamed index column is excluded.",
    ),
    "D15": DatasetSpec(
        name="HAM10000 skin lesions",
        relative_path="Skin Cancer MNIST HAM10000/hmnist_8_8_L.csv",
        target="label",
        positive=1,
        binary=False,
        status="multiclass",
        notes="Seven lesion classes; retained for separate multiclass work, not binary comparison.",
    ),
    "D16": DatasetSpec(
        name="Dermatology",
        relative_path="Dermatology/dermatology.data",
        target="class",
        positive=1,
        binary=False,
        status="multiclass",
        notes="Six disease classes; the supplied file has no header and contains 366 records.",
    ),
}

DUPLICATE_DATASETS = {"D1", "D3", "D8", "D10", "D11", "D15"}


def _clean_names(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _read(dataset_id: str, spec: DatasetSpec) -> pd.DataFrame:
    path = RAW_DIR / spec.relative_path
    if dataset_id == "D2":
        cols = [
            "age",
            "sex",
            "cp",
            "trestbps",
            "chol",
            "fbs",
            "restecg",
            "thalach",
            "exang",
            "oldpeak",
            "slope",
            "ca",
            "thal",
            "num",
        ]
        return pd.read_csv(path, header=None, names=cols, na_values=["?", "-9", "-9."])
    if dataset_id == "D5":
        return pd.read_csv(
            path,
            header=None,
            names=["mcv", "alkphos", "sgpt", "sgot", "gammagt", "drinks", "selector"],
        )
    if dataset_id == "D6":
        return pd.read_csv(
            path,
            header=None,
            names=[
                "age",
                "gender",
                "tb",
                "db",
                "alkphos",
                "sgpt",
                "sgot",
                "tp",
                "alb",
                "ag_ratio",
                "target",
            ],
            na_values=["?"],
        )
    if dataset_id == "D16":
        names = [f"feature_{i}" for i in range(34)] + ["class"]
        return pd.read_csv(path, header=None, names=names, na_values=["?"])
    if path.suffix.lower() == ".arff":
        raw, _ = arff.loadarff(path)
        return pd.DataFrame(raw)
    encoding = "cp1252" if dataset_id == "D7" else "utf-8"
    return pd.read_csv(path, encoding=encoding, na_values=["?", "-9", "-9."])


def load_dataset(
    dataset_id: str, *, corrected: bool = True
) -> tuple[pd.DataFrame, pd.Series, DatasetSpec]:
    """Load, normalize labels, and optionally remove duplicate rows.

    Duplicate removal is enabled for the corrected protocol only. It is done
    before splitting to prevent identical records crossing train and test.
    """
    spec = SPECS[dataset_id]
    df = _clean_names(_read(dataset_id, spec))
    if dataset_id == "D12":
        df["classification"] = df["classification"].astype(str).str.strip().str.lower()
        df = df.drop(columns=["id"])
    if dataset_id == "D14":
        df = df.drop(columns="Unnamed: 0", errors="ignore")
    if dataset_id == "D10":
        for c in df.select_dtypes(include="object"):
            df[c] = df[c].astype(str).str.strip().replace({"nan": np.nan})
    if corrected and dataset_id in DUPLICATE_DATASETS:
        df = df.drop_duplicates().reset_index(drop=True)
    if dataset_id == "D2":
        d2_target = pd.Series(pd.to_numeric(df["num"], errors="coerce"), index=df.index)
        df["num"] = d2_target.where(d2_target.isna(), d2_target.gt(0).astype(float))
    if dataset_id == "D16":
        df["class"] = pd.to_numeric(df["class"], errors="coerce")
    # A missing target cannot be used for supervised learning.
    df = df.dropna(subset=[spec.target]).reset_index(drop=True)
    target = pd.Series(df[spec.target], index=df.index)
    y: pd.Series
    if not spec.binary:
        # Preserve all disease classes for the separate multiclass protocol.
        y = pd.Series(pd.to_numeric(target, errors="coerce"), index=df.index)
    elif dataset_id == "D2":
        y = target.astype("Int64")
    else:
        y = (
            target.astype(str).str.strip().str.lower() == str(spec.positive).lower()
        ).astype(int)
    keep = y.notna()
    X = df.drop(columns=[spec.target]).loc[keep].reset_index(drop=True)
    y = y.loc[keep].astype(int).reset_index(drop=True)
    y.name = dataset_id
    # Convert byte-valued ARFF categories and mixed numeric columns safely.
    for c in X.columns:
        if X[c].dtype == object:
            X[c] = X[c].map(lambda v: v.decode() if isinstance(v, bytes) else v)
    return X, y, spec


def dataset_inventory() -> pd.DataFrame:
    """Return a compact quality inventory without fitting any models."""
    rows = []
    for dataset_id, spec in SPECS.items():
        try:
            X, y, _ = load_dataset(dataset_id, corrected=False)
            rows.append(
                {
                    "dataset": dataset_id,
                    "name": spec.name,
                    "rows": len(X),
                    "features": X.shape[1],
                    "missing": int(X.isna().sum().sum()),
                    "duplicates": int(
                        pd.concat([X, y.rename(spec.target)], axis=1).duplicated().sum()
                    ),
                    "classes": int(y.nunique()),
                    "status": spec.status,
                }
            )
        except Exception as exc:
            # Report this dataset's load problem but continue checking the rest.
            rows.append(
                {
                    "dataset": dataset_id,
                    "name": spec.name,
                    "status": "error",
                    "error": str(exc),
                }
            )
    return pd.DataFrame(rows)
