"""Étape DVC ``validate`` : contrôles du CSV brut (schéma, bornes, pas de 15 min).

python -m steelwatt.data.validate
"""

import argparse
import json
from pathlib import Path

import pandas as pd

DEFAULT_INPUT = Path("data/raw/steel_industry_data.csv")
DEFAULT_REPORT = Path("reports/validation.json")

EXPECTED_ROWS = 35_040
DATE_FORMAT = "%d/%m/%Y %H:%M"
STEP = pd.Timedelta(minutes=15)
SECONDS_PER_DAY = 86_400

EXPECTED_SCHEMA = {
    "date": "datetime",
    "Usage_kWh": "float",
    "Lagging_Current_Reactive.Power_kVarh": "float",
    "Leading_Current_Reactive_Power_kVarh": "float",
    "CO2(tCO2)": "float",
    "Lagging_Current_Power_Factor": "float",
    "Leading_Current_Power_Factor": "float",
    "NSM": "int",
    "WeekStatus": "category",
    "Day_of_week": "category",
    "Load_Type": "category",
}
NON_NEGATIVE_COLUMNS = [
    "Usage_kWh",
    "Lagging_Current_Reactive.Power_kVarh",
    "Leading_Current_Reactive_Power_kVarh",
    "CO2(tCO2)",
]
POWER_FACTOR_COLUMNS = ["Lagging_Current_Power_Factor", "Leading_Current_Power_Factor"]
ALLOWED_CATEGORIES = {
    "WeekStatus": {"Weekday", "Weekend"},
    "Day_of_week": {
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    },
    "Load_Type": {"Light_Load", "Medium_Load", "Maximum_Load"},
}


class DataValidationError(Exception):
    """Au moins un contrôle a échoué."""


def result(passed: bool, **details) -> dict:
    return {"passed": bool(passed), "details": details}


def has_expected_type(series: pd.Series, kind: str) -> bool:
    if kind == "float":
        return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(
            series
        )
    if kind == "int":
        return pd.api.types.is_integer_dtype(series)
    if kind == "category":
        return pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(
            series
        )
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    parsed = pd.to_datetime(series, format=DATE_FORMAT, errors="coerce")
    return bool(parsed.notna().all())


def check_columns(df: pd.DataFrame) -> dict:
    missing = [c for c in EXPECTED_SCHEMA if c not in df.columns]
    unexpected = [c for c in df.columns if c not in EXPECTED_SCHEMA]
    return result(
        not missing and not unexpected,
        n_columns=int(df.shape[1]),
        missing=missing,
        unexpected=unexpected,
    )


def check_dtypes(df: pd.DataFrame) -> dict:
    wrong = {}
    for col, kind in EXPECTED_SCHEMA.items():
        if col in df.columns and not has_expected_type(df[col], kind):
            wrong[col] = str(df[col].dtype)
    return result(not wrong, wrong_dtypes=wrong)


def check_row_count(df: pd.DataFrame, expected_rows) -> dict:
    passed = expected_rows is None or len(df) == expected_rows
    return result(passed, n_rows=int(len(df)), expected=expected_rows)


def check_missing_values(df: pd.DataFrame) -> dict:
    missing = {}
    for col, n in df.isna().sum().items():
        if n > 0:
            missing[col] = int(n)
    return result(not missing, missing=missing)


def check_bounds(df: pd.DataFrame) -> dict:
    out_of_bounds = {}
    for col in NON_NEGATIVE_COLUMNS + POWER_FACTOR_COLUMNS + ["NSM"]:
        if col not in df.columns or not pd.api.types.is_numeric_dtype(df[col]):
            continue
        values = df[col]
        bad = values < 0
        if col in POWER_FACTOR_COLUMNS:
            bad = bad | (values > 100)
        if col == "NSM":
            bad = bad | (values >= SECONDS_PER_DAY)
        if bad.sum() > 0:
            out_of_bounds[col] = int(bad.sum())
    return result(not out_of_bounds, out_of_bounds=out_of_bounds)


def check_categories(df: pd.DataFrame) -> dict:
    unknown = {}
    for col, allowed in ALLOWED_CATEGORIES.items():
        if col in df.columns:
            extra = sorted(set(df[col].dropna().astype(str)) - allowed)
            if extra:
                unknown[col] = extra
    return result(not unknown, unknown=unknown)


def parse_timestamps(dates: pd.Series) -> pd.Series:
    """Convertit la colonne ``date`` en horodatages de fin d'intervalle.

    Dans le CSV UCI, l'intervalle 23:45-24:00 du jour J est daté « J 00:00 » :
    on décale ces lignes d'un jour pour obtenir une série croissante.
    """
    parsed = pd.to_datetime(dates, format=DATE_FORMAT, errors="coerce")
    is_midnight = (parsed.dt.hour == 0) & (parsed.dt.minute == 0)
    return parsed + pd.to_timedelta(is_midnight.astype(int), unit="D")


def check_time_step(df: pd.DataFrame) -> dict:
    if "date" not in df.columns:
        return result(False, error="colonne date absente")
    dates = parse_timestamps(df["date"])
    if dates.isna().any():
        return result(False, unparseable_dates=int(dates.isna().sum()))
    diffs = dates.diff().dropna()
    irregular = diffs[diffs != STEP]
    details = {
        "start": str(dates.iloc[0]),
        "end": str(dates.iloc[-1]),
        "n_irregular_steps": int(len(irregular)),
        "n_duplicates": int(dates.duplicated().sum()),
        "n_midnight_rollovers": int(
            ((dates.dt.hour == 0) & (dates.dt.minute == 0)).sum()
        ),
        "examples": [str(dates.iloc[i]) for i in irregular.index[:5]],
    }
    passed = details["n_irregular_steps"] == 0 and details["n_duplicates"] == 0
    if "NSM" in df.columns and pd.api.types.is_numeric_dtype(df["NSM"]):
        nsm_from_date = (dates - dates.dt.normalize()).dt.total_seconds()
        details["n_nsm_mismatch"] = int((nsm_from_date != df["NSM"]).sum())
        passed = passed and details["n_nsm_mismatch"] == 0
    return result(passed, **details)


def validate_dataframe(df: pd.DataFrame, expected_rows=EXPECTED_ROWS) -> dict:
    checks = {
        "columns": check_columns(df),
        "dtypes": check_dtypes(df),
        "row_count": check_row_count(df, expected_rows),
        "missing_values": check_missing_values(df),
        "bounds": check_bounds(df),
        "categories": check_categories(df),
        "time_step": check_time_step(df),
    }
    n_failed = sum(1 for c in checks.values() if not c["passed"])
    return {
        "passed": n_failed == 0,
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "n_checks": len(checks),
        "n_checks_failed": n_failed,
        "checks": checks,
    }


def validate_file(
    input_path=DEFAULT_INPUT, report_path=DEFAULT_REPORT, expected_rows=EXPECTED_ROWS
):
    """Valide le CSV, écrit le rapport JSON, lève une erreur si un contrôle échoue."""
    report = validate_dataframe(pd.read_csv(input_path), expected_rows)
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    failed = [name for name, c in report["checks"].items() if not c["passed"]]
    for name, c in report["checks"].items():
        print(f"{name:15s} {'OK' if c['passed'] else 'ECHEC'} {c['details']}")
    if failed:
        raise DataValidationError(f"Contrôles en échec : {', '.join(failed)}")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Valide le CSV brut.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args(argv)
    validate_file(args.input, args.report)


if __name__ == "__main__":
    main()
