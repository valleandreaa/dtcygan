"""Build the MIMIC-III pickle inputs expected by T4's semi-synthetic DGP.

The upstream T4 repository publishes the data contract but not the raw
MIMIC-III preprocessing code.  This module constructs that contract from the
official MIMIC-III CSV files.  It keeps the first adult ICU stay with enough
observed time, averages measurements inside fixed-width bins, and carries the
last measurement forward.  Leading missing values are filled with the cohort
mean for that feature. Temporal covariates are then standardized feature-wise;
ordered demographic groups are encoded on [-1, 1]. Keeping the DGP inputs on
a comparable scale prevents T4's logistic treatment mechanism from saturating.

For comparison with the eight-period sarcoma dataset, the default is eight
six-hour bins over the first 48 hours.  T4's paper used three-hour bins; use
``--timesteps 16 --hours-per-timestep 3`` to reproduce that resolution.
"""


import pickle
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


config_path = Path.cwd().joinpath("config", "semisynthetic.yaml")


@cache
def load_mimic_settings() -> dict:
    return yaml.safe_load(config_path.read_text(encoding="utf-8"))


def temporal_feature_names(settings: dict) -> tuple[str, ...]:
    features = settings["features"]
    return tuple(
        feature for feature in features["clinical"] if feature not in features["static"]
    )


def table_path(input_dir: Path, filename: str) -> Path:
    """Return an uncompressed or gzip-compressed MIMIC-III table path."""

    candidates = (input_dir.joinpath(filename), input_dir.joinpath(f"{filename}.gz"))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Missing required MIMIC-III table in {input_dir}: "
        f"{filename} or {filename}.gz"
    )


def require_files(input_dir: Path) -> None:
    required_files = tuple(load_mimic_settings()["mimic_data"]["required_files"])
    missing = []
    for filename in required_files:
        try:
            table_path(input_dir, filename)
        except FileNotFoundError:
            missing.append(f"{filename}[.gz]")
    if missing:
        raise FileNotFoundError(
            f"Missing required MIMIC-III files in {input_dir}: {', '.join(missing)}"
        )


def normalize_columns(frame: pd.DataFrame, usecols: list[str], path: Path) -> pd.DataFrame:
    frame.columns = [str(column).casefold() for column in frame.columns]
    expected = {column.casefold() for column in usecols}
    missing = expected.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing columns in {path}: {', '.join(sorted(missing))}")
    return frame


def read_table(input_dir: Path, filename: str, usecols: list[str]) -> pd.DataFrame:
    """Read selected columns regardless of PhysioNet header capitalization."""

    path = table_path(input_dir, filename)
    requested = tuple(usecols)
    wanted = {column.casefold() for column in requested}
    frame = pd.read_csv(
        path,
        usecols=lambda column: str(column).casefold() in wanted,
    )
    return normalize_columns(frame, requested, path)


def load_cohort(
    input_dir: Path,
    timesteps: int,
    hours_per_timestep: float,
) -> pd.DataFrame:
    patients = read_table(
        input_dir,
        "PATIENTS.csv",
        ("subject_id", "gender", "dob"),
    )
    admissions = read_table(
        input_dir,
        "ADMISSIONS.csv",
        ("subject_id", "hadm_id", "hospital_expire_flag"),
    )
    stays = read_table(
        input_dir,
        "ICUSTAYS.csv",
        ("subject_id", "hadm_id", "icustay_id", "intime", "outtime"),
    )
    patients["dob"] = pd.to_datetime(patients["dob"], errors="coerce")
    stays["intime"] = pd.to_datetime(stays["intime"], errors="coerce")
    stays["outtime"] = pd.to_datetime(stays["outtime"], errors="coerce")

    stays = stays.sort_values(["subject_id", "intime", "icustay_id"])
    stays = stays.drop_duplicates("subject_id", keep="first")
    stays = stays.merge(patients, on="subject_id", how="inner", validate="one_to_one")
    stays = stays.merge(
        admissions,
        on=["subject_id", "hadm_id"],
        how="inner",
        validate="many_to_one",
    )
    stays["age"] = (stays["intime"] - stays["dob"]).dt.total_seconds() / (
        365.2425 * 24 * 3600
    )
    # MIMIC-III shifts dates for patients older than 89, producing ages near
    # 300. Conventionally these records are represented as age 90.
    stays.loc[stays["age"] > 89.0, "age"] = 90.0
    required_hours = float(timesteps) * float(hours_per_timestep)
    duration_hours = (stays["outtime"] - stays["intime"]).dt.total_seconds() / 3600
    stays = stays[(stays["age"] >= 18.0) & (duration_hours >= required_hours)].copy()
    stays = stays.sort_values(["subject_id", "intime"]).reset_index(drop=True)
    if stays.empty:
        raise ValueError(
            "No adult first ICU stays are long enough for "
            f"{timesteps} x {hours_per_timestep:g}-hour bins"
        )
    stays["patient_index"] = np.arange(len(stays), dtype=int)
    return stays


def chunks(path: Path, usecols: list[str], chunksize: int):
    requested = tuple(usecols)
    wanted = {column.casefold() for column in requested}
    reader = pd.read_csv(
        path,
        usecols=lambda column: str(column).casefold() in wanted,
        chunksize=chunksize,
    )
    for frame in reader:
        yield normalize_columns(frame, requested, path)


def accumulate_temporal(
    frame: pd.DataFrame,
    id_column: str,
    id_to_patient: dict[int, int],
    intime_by_patient: np.ndarray,
    item_to_feature: dict[int, str],
    sums: np.ndarray,
    counts: np.ndarray,
    timesteps: int,
    hours_per_timestep: float,
    convert_temperatures: bool = False,
) -> None:
    settings = load_mimic_settings()
    mimic_data = settings["mimic_data"]
    temporal_features = temporal_feature_names(settings)
    temperature_f_item_ids = frozenset(mimic_data["temperature_f_item_ids"])
    valid_ranges = {name: tuple(bounds) for name, bounds in mimic_data["valid_ranges"].items()}
    frame["patient_index"] = frame[id_column].map(id_to_patient)
    frame["feature"] = frame["itemid"].map(item_to_feature)
    frame["valuenum"] = pd.to_numeric(frame["valuenum"], errors="coerce")
    frame["charttime"] = pd.to_datetime(frame["charttime"], errors="coerce")
    frame = frame.dropna(
        subset=["patient_index", "feature", "valuenum", "charttime"]
    ).copy()
    if frame.empty:
        return

    if convert_temperatures:
        fahrenheit = frame["itemid"].isin(temperature_f_item_ids)
        frame.loc[fahrenheit, "valuenum"] = (
            frame.loc[fahrenheit, "valuenum"] - 32.0
        ) * (5.0 / 9.0)

    patient_indices = frame["patient_index"].astype(int).to_numpy()
    intimes = pd.to_datetime(intime_by_patient[patient_indices])
    elapsed_hours = (
        frame["charttime"].reset_index(drop=True) - pd.Series(intimes)
    ).dt.total_seconds().to_numpy() / 3600.0
    frame = frame.reset_index(drop=True)
    frame["bin"] = np.floor(elapsed_hours / hours_per_timestep)
    feature_indices = frame["feature"].map(
        {name: index for index, name in enumerate(temporal_features)}
    )
    frame["feature_index"] = feature_indices

    valid_time = frame["bin"].between(0, timesteps - 1)
    valid_range = np.zeros(len(frame), dtype=bool)
    for feature, (lower, upper) in valid_ranges.items():
        feature_rows = frame["feature"].eq(feature)
        valid_range |= feature_rows & frame["valuenum"].between(lower, upper)
    frame = frame[valid_time & valid_range]
    if frame.empty:
        return

    coordinates = (
        frame["patient_index"].astype(int).to_numpy(),
        frame["bin"].astype(int).to_numpy(),
        frame["feature_index"].astype(int).to_numpy(),
    )
    np.add.at(sums, coordinates, frame["valuenum"].to_numpy(dtype=float))
    np.add.at(counts, coordinates, 1)


def accumulate_static(
    frame: pd.DataFrame,
    stay_to_patient: dict[int, int],
    intime_by_patient: np.ndarray,
    static_sums: np.ndarray,
    static_counts: np.ndarray,
    observation_hours: float,
) -> None:
    mimic_data = load_mimic_settings()["mimic_data"]
    weight_kg_item_ids = frozenset(mimic_data["weight_kg_item_ids"])
    weight_lb_item_ids = frozenset(mimic_data["weight_lb_item_ids"])
    weight_oz_item_ids = frozenset(mimic_data["weight_oz_item_ids"])
    height_in_item_ids = frozenset(mimic_data["height_in_item_ids"])
    height_cm_item_ids = frozenset(mimic_data["height_cm_item_ids"])
    static_ids = (
        weight_kg_item_ids
        | weight_lb_item_ids
        | weight_oz_item_ids
        | height_in_item_ids
        | height_cm_item_ids
    )
    frame = frame[frame["itemid"].isin(static_ids)].copy()
    if frame.empty:
        return
    frame["patient_index"] = frame["icustay_id"].map(stay_to_patient)
    frame["valuenum"] = pd.to_numeric(frame["valuenum"], errors="coerce")
    frame["charttime"] = pd.to_datetime(frame["charttime"], errors="coerce")
    frame = frame.dropna(subset=["patient_index", "valuenum", "charttime"]).copy()
    if frame.empty:
        return

    patient_indices = frame["patient_index"].astype(int).to_numpy()
    intimes = pd.to_datetime(intime_by_patient[patient_indices])
    elapsed_hours = (
        frame["charttime"].reset_index(drop=True) - pd.Series(intimes)
    ).dt.total_seconds().to_numpy() / 3600.0
    frame = frame.reset_index(drop=True)
    frame["elapsed_hours"] = elapsed_hours
    frame = frame[frame["elapsed_hours"].between(0, observation_hours, inclusive="left")]
    if frame.empty:
        return

    values = frame["valuenum"].astype(float).copy()
    values.loc[frame["itemid"].isin(weight_lb_item_ids)] /= 2.2046226218
    values.loc[frame["itemid"].isin(weight_oz_item_ids)] /= 35.27396195
    values.loc[frame["itemid"].isin(height_in_item_ids)] *= 2.54
    is_weight = frame["itemid"].isin(
        weight_kg_item_ids | weight_lb_item_ids | weight_oz_item_ids
    )
    is_height = frame["itemid"].isin(height_in_item_ids | height_cm_item_ids)
    valid = (is_weight & values.between(20.0, 400.0)) | (
        is_height & values.between(100.0, 230.0)
    )
    frame = frame[valid]
    values = values[valid]
    if frame.empty:
        return

    static_kind = np.where(is_weight[valid], 0, 1)
    coordinates = (frame["patient_index"].astype(int).to_numpy(), static_kind)
    np.add.at(static_sums, coordinates, values.to_numpy(dtype=float))
    np.add.at(static_counts, coordinates, 1)


def forward_fill_then_mean(matrix: np.ndarray) -> np.ndarray:
    temporal_features = temporal_feature_names(load_mimic_settings())
    result = matrix.copy()
    for patient in range(result.shape[0]):
        for feature in range(result.shape[2]):
            last = np.nan
            for timestamp in range(result.shape[1]):
                if np.isfinite(result[patient, timestamp, feature]):
                    last = result[patient, timestamp, feature]
                elif np.isfinite(last):
                    result[patient, timestamp, feature] = last

    finite = np.isfinite(result)
    feature_counts = finite.sum(axis=(0, 1))
    feature_means = np.full(result.shape[2], np.nan, dtype=float)
    np.divide(
        np.nansum(result, axis=(0, 1)),
        feature_counts,
        out=feature_means,
        where=feature_counts > 0,
    )
    missing_features = [
        temporal_features[index]
        for index, value in enumerate(feature_means)
        if not np.isfinite(value)
    ]
    if missing_features:
        raise ValueError(
            "No valid observations were found for required features: "
            + ", ".join(missing_features)
        )
    missing = np.where(~np.isfinite(result))
    result[missing] = feature_means[missing[2]]
    return result


def standardize_temporal(matrix: np.ndarray) -> np.ndarray:
    means = matrix.mean(axis=(0, 1))
    standard_deviations = matrix.std(axis=(0, 1))
    standard_deviations[standard_deviations < 1.0e-8] = 1.0
    return (matrix - means) / standard_deviations


def representative_group(value: float, boundaries: list[float], values: list[float]) -> float:
    return float(values[int(np.digitize(value, boundaries, right=False))])


def build_mimic3_data(
    input_dir: Path,
    timesteps: int = 8,
    hours_per_timestep: float = 6.0,
    chunksize: int = 250_000,
) -> tuple:
    """Return the raw-MIMIC data in the pickle contract consumed by T4."""

    settings = load_mimic_settings()
    mimic_data = settings["mimic_data"]
    temporal_features = temporal_feature_names(settings)
    lab_item_to_feature = dict(mimic_data["lab_item_to_feature"])
    chart_item_to_feature = dict(mimic_data["chart_item_to_feature"])
    weight_kg_item_ids = frozenset(mimic_data["weight_kg_item_ids"])
    weight_lb_item_ids = frozenset(mimic_data["weight_lb_item_ids"])
    weight_oz_item_ids = frozenset(mimic_data["weight_oz_item_ids"])
    height_in_item_ids = frozenset(mimic_data["height_in_item_ids"])
    height_cm_item_ids = frozenset(mimic_data["height_cm_item_ids"])
    if timesteps <= 0:
        raise ValueError("timesteps must be positive")
    if hours_per_timestep <= 0:
        raise ValueError("hours_per_timestep must be positive")
    input_path = Path(input_dir)
    require_files(input_path)
    cohort = load_cohort(
        input_path,
        timesteps=timesteps,
        hours_per_timestep=hours_per_timestep,
    )
    n_patients = len(cohort)
    n_features = len(temporal_features)
    sums = np.zeros((n_patients, timesteps, n_features), dtype=float)
    counts = np.zeros((n_patients, timesteps, n_features), dtype=np.int64)
    static_sums = np.zeros((n_patients, 2), dtype=float)  # weight, height
    static_counts = np.zeros((n_patients, 2), dtype=np.int64)
    intime_by_patient = cohort["intime"].to_numpy()
    admission_to_patient = dict(
        zip(cohort["hadm_id"].astype(int), cohort["patient_index"].astype(int))
    )
    stay_to_patient = dict(
        zip(cohort["icustay_id"].astype(int), cohort["patient_index"].astype(int))
    )

    lab_ids = frozenset(lab_item_to_feature)
    for chunk in chunks(
        table_path(input_path, "LABEVENTS.csv"),
        ("hadm_id", "itemid", "charttime", "valuenum"),
        chunksize,
    ):
        chunk = chunk[chunk["itemid"].isin(lab_ids)]
        accumulate_temporal(
            chunk,
            id_column="hadm_id",
            id_to_patient=admission_to_patient,
            intime_by_patient=intime_by_patient,
            item_to_feature=lab_item_to_feature,
            sums=sums,
            counts=counts,
            timesteps=timesteps,
            hours_per_timestep=hours_per_timestep,
        )

    chart_ids = frozenset(chart_item_to_feature) | (
        weight_kg_item_ids
        | weight_lb_item_ids
        | weight_oz_item_ids
        | height_in_item_ids
        | height_cm_item_ids
    )
    for chunk in chunks(
        table_path(input_path, "CHARTEVENTS.csv"),
        ("icustay_id", "itemid", "charttime", "valuenum"),
        chunksize,
    ):
        chunk = chunk[chunk["itemid"].isin(chart_ids)]
        accumulate_temporal(
            chunk[chunk["itemid"].isin(chart_item_to_feature)],
            id_column="icustay_id",
            id_to_patient=stay_to_patient,
            intime_by_patient=intime_by_patient,
            item_to_feature=chart_item_to_feature,
            sums=sums,
            counts=counts,
            timesteps=timesteps,
            hours_per_timestep=hours_per_timestep,
            convert_temperatures=True,
        )
        accumulate_static(
            chunk,
            stay_to_patient=stay_to_patient,
            intime_by_patient=intime_by_patient,
            static_sums=static_sums,
            static_counts=static_counts,
            observation_hours=timesteps * hours_per_timestep,
        )

    temporal = np.full_like(sums, np.nan)
    np.divide(sums, counts, out=temporal, where=counts > 0)
    temporal = forward_fill_then_mean(temporal)
    temporal = standardize_temporal(temporal)

    static = np.full_like(static_sums, np.nan)
    np.divide(static_sums, static_counts, out=static, where=static_counts > 0)
    for column in range(static.shape[1]):
        observed = static[np.isfinite(static[:, column]), column]
        if observed.size:
            median = float(np.median(observed))
        else:
            # T4 requires both fields. These population values are used only
            # when the selected demo cohort has no valid anthropometry.
            median = 80.0 if column == 0 else 170.0
        static[~np.isfinite(static[:, column]), column] = median

    result: dict = {}
    for row in cohort.itertuples(index=False):
        patient_index = int(row.patient_index)
        weight, height = static[patient_index]
        datum: dict[str, object] = {
            feature: temporal[patient_index, :, feature_index].tolist()
            for feature_index, feature in enumerate(temporal_features)
        }
        # Ordered groups follow the public AmsterdamUMCdb categories used
        # alongside MIMIC-III by T4, encoded evenly on [-1, 1].
        datum.update(
            {
                "agegroup": representative_group(
                    float(row.age),
                    [40, 50, 60, 70, 80],
                    [-1.0, -0.6, -0.2, 0.2, 0.6, 1.0],
                ),
                "heightgroup": representative_group(
                    float(height),
                    [160, 170, 180, 190],
                    [-1.0, -0.5, 0.0, 0.5, 1.0],
                ),
                "weightgroup": representative_group(
                    float(weight),
                    [60, 70, 80, 90, 100, 110],
                    [-1.0, -2.0 / 3.0, -1.0 / 3.0, 0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0],
                ),
                "gender": float(str(row.gender).upper() == "M"),
                "death": int(row.hospital_expire_flag),
            }
        )
        result[int(row.subject_id)] = datum
    return result, list(temporal_features)


def write_pickles(
    input_dir: Path,
    output_dir: Path,
    timesteps: int = 8,
    hours_per_timestep: float = 6.0,
    chunksize: int = 250_000,
) -> tuple[Path, Path]:
    data, header = build_mimic3_data(
        input_dir,
        timesteps=timesteps,
        hours_per_timestep=hours_per_timestep,
        chunksize=chunksize,
    )
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    data_path = output_path.joinpath("mimic3.pkl")
    header_path = output_path.joinpath("header.pkl")
    with data_path.open("wb") as handle:
        pickle.dump(data, handle, protocol=pickle.HIGHEST_PROTOCOL)
    with header_path.open("wb") as handle:
        pickle.dump(header, handle, protocol=pickle.HIGHEST_PROTOCOL)
    print(
        f"Wrote {len(data)} patients with {len(header)} temporal features "
        f"and {timesteps} timestamps to {data_path}"
    )
    return data_path, header_path


