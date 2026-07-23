from __future__ import annotations

import argparse
import json
import logging
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    classification_report,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, RandomizedSearchCV
from xgboost import XGBClassifier


LOGGER = logging.getLogger(__name__)

CHRONIC_COLS = [
    "SP_ALZHDMTA",
    "SP_CHF",
    "SP_CHRNKIDN",
    "SP_CNCR",
    "SP_COPD",
    "SP_DEPRESSN",
    "SP_DIABETES",
    "SP_ISCHMCHT",
    "SP_OSTEOPRS",
    "SP_RA_OA",
    "SP_STRKETIA",
]

FEATURE_COLS = [
    "age",
    "BENE_SEX_IDENT_CD",
    "BENE_RACE_CD",
    "BENE_ESRD_IND",
    "SP_STATE_CODE",
    *CHRONIC_COLS,
    "chron_sum",
    "total_inpatient_spend",
    "number_of_admissions",
    "total_inpatient_days",
    "total_outpatient_spend",
    "total_outpatient_visits",
    "total_carrier_spend",
    "number_of_carrier_claims",
    "total_spend",
    "high_cost",
]

CATEGORICAL_COLS = [
    "BENE_SEX_IDENT_CD",
    "BENE_RACE_CD",
    "SP_STATE_CODE",
]


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def resolve_path(base: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base / path


def read_first_csv_from_zip(zip_path: Path) -> pd.DataFrame:
    if not zip_path.exists():
        raise FileNotFoundError(f"Missing ZIP file: {zip_path}")

    with zipfile.ZipFile(zip_path, "r") as archive:
        csv_names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if not csv_names:
            raise ValueError(f"No CSV file found inside {zip_path}")
        with archive.open(csv_names[0]) as handle:
            return pd.read_csv(handle, low_memory=False)


def read_named_csv_from_zip(zip_path: Path, csv_name: str) -> pd.DataFrame:
    if not zip_path.exists():
        raise FileNotFoundError(f"Missing ZIP file: {zip_path}")

    with zipfile.ZipFile(zip_path, "r") as archive:
        if csv_name not in archive.namelist():
            raise FileNotFoundError(
                f"{csv_name!r} was not found inside {zip_path.name}. "
                f"Available files: {archive.namelist()}"
            )
        with archive.open(csv_name) as handle:
            return pd.read_csv(handle, low_memory=False)


def validate_columns(df: pd.DataFrame, required: list[str], source_name: str) -> None:
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise KeyError(f"{source_name} is missing required columns: {missing}")


def load_beneficiary_panel(
    data_dir: Path,
    beneficiary_files: dict[str, str],
) -> pd.DataFrame:
    yearly_frames: list[pd.DataFrame] = []

    for year_text, filename in sorted(beneficiary_files.items()):
        year = int(year_text)
        df = read_first_csv_from_zip(data_dir / filename)

        required = [
            "DESYNPUF_ID",
            "BENE_BIRTH_DT",
            "BENE_DEATH_DT",
            "BENE_ESRD_IND",
            "BENE_SEX_IDENT_CD",
            "BENE_RACE_CD",
            "SP_STATE_CODE",
            *CHRONIC_COLS,
        ]
        validate_columns(df, required, f"Beneficiary summary {year}")

        for column in CHRONIC_COLS:
            df[column] = pd.to_numeric(df[column], errors="coerce").map({1: 1, 2: 0})

        df["YEAR"] = year
        df["BENE_ESRD_IND"] = (
            df["BENE_ESRD_IND"].astype("string").str.upper().eq("Y").astype(int)
        )
        df["BENE_BIRTH_DT"] = pd.to_datetime(
            df["BENE_BIRTH_DT"].astype("Int64").astype(str),
            format="%Y%m%d",
            errors="coerce",
        )
        df["BENE_DEATH_DT"] = pd.to_datetime(
            df["BENE_DEATH_DT"].astype("Int64").astype(str),
            format="%Y%m%d",
            errors="coerce",
        )

        reference_date = pd.to_datetime(df["YEAR"].astype(str) + "-01-01")
        df["age"] = (
            reference_date.dt.year
            - df["BENE_BIRTH_DT"].dt.year
            - (
                (reference_date.dt.month < df["BENE_BIRTH_DT"].dt.month)
                | (
                    (reference_date.dt.month == df["BENE_BIRTH_DT"].dt.month)
                    & (reference_date.dt.day < df["BENE_BIRTH_DT"].dt.day)
                )
            ).astype(int)
        )
        df["chron_sum"] = df[CHRONIC_COLS].sum(axis=1, min_count=1)

        yearly_frames.append(df)
        LOGGER.info("Loaded beneficiary summary for %s: %s rows", year, len(df))

    panel = pd.concat(yearly_frames, ignore_index=True)
    panel = panel.sort_values(["DESYNPUF_ID", "YEAR"]).reset_index(drop=True)
    return panel


def aggregate_inpatient(data_dir: Path, zip_name: str, csv_name: str) -> pd.DataFrame:
    df = read_named_csv_from_zip(data_dir / zip_name, csv_name)
    required = [
        "DESYNPUF_ID",
        "CLM_ID",
        "CLM_ADMSN_DT",
        "CLM_PMT_AMT",
        "CLM_UTLZTN_DAY_CNT",
    ]
    validate_columns(df, required, "Inpatient claims")

    df["CLM_ADMSN_DT"] = pd.to_datetime(
        df["CLM_ADMSN_DT"].astype("Int64").astype(str),
        format="%Y%m%d",
        errors="coerce",
    )
    df["YEAR"] = df["CLM_ADMSN_DT"].dt.year
    df["CLM_PMT_AMT"] = pd.to_numeric(df["CLM_PMT_AMT"], errors="coerce")
    df["CLM_UTLZTN_DAY_CNT"] = pd.to_numeric(
        df["CLM_UTLZTN_DAY_CNT"], errors="coerce"
    )

    df = df.loc[df["CLM_PMT_AMT"].ge(0) & df["YEAR"].notna()].copy()

    return (
        df.groupby(["DESYNPUF_ID", "YEAR"], as_index=False)
        .agg(
            total_inpatient_spend=("CLM_PMT_AMT", "sum"),
            number_of_admissions=("CLM_ID", "nunique"),
            total_inpatient_days=("CLM_UTLZTN_DAY_CNT", "sum"),
        )
        .assign(YEAR=lambda frame: frame["YEAR"].astype(int))
    )


def aggregate_outpatient(data_dir: Path, zip_name: str) -> pd.DataFrame:
    df = read_first_csv_from_zip(data_dir / zip_name)
    required = ["DESYNPUF_ID", "CLM_ID", "CLM_FROM_DT", "CLM_PMT_AMT"]
    validate_columns(df, required, "Outpatient claims")

    df["CLM_FROM_DT"] = pd.to_datetime(
        df["CLM_FROM_DT"].astype("Int64").astype(str),
        format="%Y%m%d",
        errors="coerce",
    )
    df["YEAR"] = df["CLM_FROM_DT"].dt.year
    df["CLM_PMT_AMT"] = pd.to_numeric(df["CLM_PMT_AMT"], errors="coerce")

    df = df.loc[df["CLM_PMT_AMT"].ge(0) & df["YEAR"].notna()].copy()

    return (
        df.groupby(["DESYNPUF_ID", "YEAR"], as_index=False)
        .agg(
            total_outpatient_spend=("CLM_PMT_AMT", "sum"),
            total_outpatient_visits=("CLM_ID", "nunique"),
        )
        .assign(YEAR=lambda frame: frame["YEAR"].astype(int))
    )


def prepare_carrier_claims(df: pd.DataFrame, source_name: str) -> pd.DataFrame:
    payment_cols = [f"LINE_NCH_PMT_AMT_{i}" for i in range(1, 14)]
    required = ["DESYNPUF_ID", "CLM_ID", "CLM_FROM_DT", *payment_cols]
    validate_columns(df, required, source_name)

    df["CLM_FROM_DT"] = pd.to_datetime(
        df["CLM_FROM_DT"].astype("Int64").astype(str),
        format="%Y%m%d",
        errors="coerce",
    )
    df["YEAR"] = df["CLM_FROM_DT"].dt.year

    df[payment_cols] = df[payment_cols].apply(pd.to_numeric, errors="coerce")
    df["total_amount"] = df[payment_cols].sum(axis=1, min_count=1)

    return df.loc[df["YEAR"].notna()].copy()


def aggregate_carrier(data_dir: Path, zip_a: str, zip_b: str) -> pd.DataFrame:
    df_a = prepare_carrier_claims(
        read_first_csv_from_zip(data_dir / zip_a),
        "Carrier claims A",
    )
    df_b = prepare_carrier_claims(
        read_first_csv_from_zip(data_dir / zip_b),
        "Carrier claims B",
    )

    combined = pd.concat([df_a, df_b], ignore_index=True)

    return (
        combined.groupby(["DESYNPUF_ID", "YEAR"], as_index=False)
        .agg(
            total_carrier_spend=("total_amount", "sum"),
            number_of_carrier_claims=("CLM_ID", "nunique"),
        )
        .assign(YEAR=lambda frame: frame["YEAR"].astype(int))
    )


def build_master_panel(
    beneficiary_panel: pd.DataFrame,
    inpatient: pd.DataFrame,
    outpatient: pd.DataFrame,
    carrier: pd.DataFrame,
    high_cost_quantile: float,
) -> pd.DataFrame:
    master = beneficiary_panel.merge(
        inpatient, on=["DESYNPUF_ID", "YEAR"], how="left"
    )
    master = master.merge(
        outpatient, on=["DESYNPUF_ID", "YEAR"], how="left"
    )
    master = master.merge(
        carrier, on=["DESYNPUF_ID", "YEAR"], how="left"
    )

    utilization_cols = [
        "total_inpatient_spend",
        "number_of_admissions",
        "total_inpatient_days",
        "total_outpatient_spend",
        "total_outpatient_visits",
        "total_carrier_spend",
        "number_of_carrier_claims",
    ]
    master[utilization_cols] = master[utilization_cols].fillna(0)

    spend_cols = [
        "total_inpatient_spend",
        "total_outpatient_spend",
        "total_carrier_spend",
    ]
    master["total_spend"] = master[spend_cols].sum(axis=1)

    master["year_threshold"] = master.groupby("YEAR")["total_spend"].transform(
        lambda series: series.quantile(high_cost_quantile)
    )
    master["high_cost"] = (
        master["total_spend"] > master["year_threshold"]
    ).astype(int)

    master = master.sort_values(["DESYNPUF_ID", "YEAR"]).reset_index(drop=True)

    next_year = master.groupby("DESYNPUF_ID")["YEAR"].shift(-1)
    master["next_year_total_spend"] = (
        master.groupby("DESYNPUF_ID")["total_spend"].shift(-1)
    )
    master["next_year_high_cost"] = (
        master.groupby("DESYNPUF_ID")["high_cost"].shift(-1)
    )

    # Keep only truly consecutive beneficiary-years.
    is_consecutive = next_year.eq(master["YEAR"] + 1)
    master.loc[
        ~is_consecutive,
        ["next_year_total_spend", "next_year_high_cost"],
    ] = np.nan

    return master


def split_and_encode(
    model_data: pd.DataFrame,
    test_size: float,
    random_state: int,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.Series,
    pd.Series,
    pd.Series,
    pd.Series,
]:
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state,
    )
    train_idx, test_idx = next(
        splitter.split(model_data, groups=model_data["DESYNPUF_ID"])
    )

    train = model_data.iloc[train_idx].copy()
    test = model_data.iloc[test_idx].copy()

    overlap = set(train["DESYNPUF_ID"]) & set(test["DESYNPUF_ID"])
    if overlap:
        raise RuntimeError("Beneficiary overlap detected between training and test sets.")

    X_train = train[FEATURE_COLS].copy()
    X_test = test[FEATURE_COLS].copy()

    X_train = pd.get_dummies(
        X_train,
        columns=CATEGORICAL_COLS,
        drop_first=True,
        dtype=float,
    )
    X_test = pd.get_dummies(
        X_test,
        columns=CATEGORICAL_COLS,
        drop_first=True,
        dtype=float,
    )
    X_train, X_test = X_train.align(
        X_test,
        join="left",
        axis=1,
        fill_value=0,
    )

    medians = X_train.median(numeric_only=True)
    X_train = X_train.fillna(medians).fillna(0)
    X_test = X_test.fillna(medians).fillna(0)

    return (
        X_train,
        X_test,
        train["next_year_total_spend"],
        test["next_year_total_spend"],
        train["next_year_high_cost"].astype(int),
        test["next_year_high_cost"].astype(int),
        train["DESYNPUF_ID"].reset_index(drop=True),
    )


def fit_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train_reg: pd.Series,
    y_test_reg: pd.Series,
    y_train_clf: pd.Series,
    y_test_clf: pd.Series,
    groups: pd.Series,
    random_state: int,
    skip_tuning: bool,
) -> dict[str, Any]:
    metrics: dict[str, Any] = {}

    linear = LinearRegression()
    linear.fit(X_train, y_train_reg)
    pred_reg = linear.predict(X_test)

    metrics["linear_regression"] = {
        "rmse": float(np.sqrt(mean_squared_error(y_test_reg, pred_reg))),
        "r2": float(r2_score(y_test_reg, pred_reg)),
    }

    logistic = LogisticRegression(max_iter=2000, class_weight="balanced")
    logistic.fit(X_train, y_train_clf)
    logistic_prob = logistic.predict_proba(X_test)[:, 1]
    logistic_pred = logistic.predict(X_test)

    metrics["logistic_regression"] = {
        "roc_auc": float(roc_auc_score(y_test_clf, logistic_prob)),
        "classification_report": classification_report(
            y_test_clf,
            logistic_pred,
            output_dict=True,
            zero_division=0,
        ),
    }

    neg = int((y_train_clf == 0).sum())
    pos = int((y_train_clf == 1).sum())
    if pos == 0:
        raise ValueError("Training data contain no positive high-cost cases.")
    scale_pos_weight = neg / pos

    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=random_state,
        eval_metric="logloss",
        n_jobs=-1,
    )
    xgb.fit(X_train, y_train_clf)
    xgb_prob = xgb.predict_proba(X_test)[:, 1]
    xgb_pred = xgb.predict(X_test)

    metrics["xgboost"] = {
        "roc_auc": float(roc_auc_score(y_test_clf, xgb_prob)),
        "classification_report": classification_report(
            y_test_clf,
            xgb_pred,
            output_dict=True,
            zero_division=0,
        ),
    }

    if not skip_tuning:
        param_dist = {
            "n_estimators": randint(100, 500),
            "max_depth": randint(3, 8),
            "learning_rate": uniform(0.01, 0.19),
            "subsample": uniform(0.6, 0.4),
            "colsample_bytree": uniform(0.6, 0.4),
            "min_child_weight": randint(1, 10),
        }

        group_kfold = GroupKFold(n_splits=5)
        base = XGBClassifier(
            scale_pos_weight=scale_pos_weight,
            random_state=random_state,
            eval_metric="logloss",
            n_jobs=-1,
        )

        search = RandomizedSearchCV(
            estimator=base,
            param_distributions=param_dist,
            n_iter=30,
            scoring="roc_auc",
            cv=group_kfold,
            random_state=random_state,
            n_jobs=-1,
            verbose=1,
        )
        search.fit(X_train, y_train_clf, groups=groups)

        tuned = search.best_estimator_
        tuned_prob = tuned.predict_proba(X_test)[:, 1]
        tuned_pred = tuned.predict(X_test)

        metrics["xgboost_tuned"] = {
            "best_params": search.best_params_,
            "best_cv_auc": float(search.best_score_),
            "test_roc_auc": float(roc_auc_score(y_test_clf, tuned_prob)),
            "classification_report": classification_report(
                y_test_clf,
                tuned_pred,
                output_dict=True,
                zero_division=0,
            ),
        }

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a CMS DE-SynPUF panel and predict next-year high-cost status."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.json"),
        help="Path to the JSON configuration file.",
    )
    parser.add_argument(
        "--skip-tuning",
        action="store_true",
        help="Skip randomized XGBoost hyperparameter tuning.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    config_path = args.config.resolve()
    config = load_config(config_path)
    project_root = config_path.parent

    data_dir = resolve_path(project_root, config["data_dir"])
    processed_dir = resolve_path(project_root, config["processed_dir"])
    output_dir = resolve_path(project_root, config["output_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    panel = load_beneficiary_panel(
        data_dir,
        config["beneficiary_files"],
    )
    inpatient = aggregate_inpatient(
        data_dir,
        config["inpatient_file"],
        config["inpatient_csv"],
    )
    outpatient = aggregate_outpatient(
        data_dir,
        config["outpatient_file"],
    )
    carrier = aggregate_carrier(
        data_dir,
        config["carrier_file_a"],
        config["carrier_file_b"],
    )

    master = build_master_panel(
        panel,
        inpatient,
        outpatient,
        carrier,
        float(config.get("high_cost_quantile", 0.90)),
    )
    master.to_csv(
        processed_dir / "beneficiary_year_panel.csv",
        index=False,
    )

    model_data = master.dropna(
        subset=["next_year_total_spend", "next_year_high_cost"]
    ).copy()
    if model_data.empty:
        raise ValueError("No usable consecutive beneficiary-year records were created.")

    model_data.to_csv(processed_dir / "model_data.csv", index=False)

    (
        X_train,
        X_test,
        y_train_reg,
        y_test_reg,
        y_train_clf,
        y_test_clf,
        train_groups,
    ) = split_and_encode(
        model_data,
        float(config.get("test_size", 0.2)),
        int(config.get("random_state", 42)),
    )

    metrics = fit_models(
        X_train,
        X_test,
        y_train_reg,
        y_test_reg,
        y_train_clf,
        y_test_clf,
        train_groups,
        int(config.get("random_state", 42)),
        args.skip_tuning,
    )

    with (output_dir / "model_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    LOGGER.info("Pipeline completed successfully.")
    LOGGER.info("Processed data saved to %s", processed_dir)
    LOGGER.info("Metrics saved to %s", output_dir / "model_metrics.json")


if __name__ == "__main__":
    main()
