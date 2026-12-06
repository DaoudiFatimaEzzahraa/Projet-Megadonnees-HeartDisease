"""Check report result tables against the project's saved CSV outputs.

Run from any directory with: python scripts/check_report_tables.py
The descriptive variable table is checked against the Cleveland source CSV;
the three result tables are compared field by field with resultats/*.csv.
"""

from __future__ import annotations

import csv
import math
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT / "rapport" / "rapport_groupe3.tex"
RESULTS = ROOT / "resultats"
SOURCE = ROOT / "data" / "heart_cleveland_upload.csv"
NUMBER = re.compile(r"(?<![A-Za-z])[-+]?(?:\d+(?:[.,]\d*)?|[.,]\d+)")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def parse_tables(tex: str) -> list[dict[str, object]]:
    tables = []
    for block in re.findall(r"\\begin\{table\}.*?\\end\{table\}", tex, re.S):
        label = re.search(r"\\label\{([^}]+)\}", block)
        caption = re.search(r"\\caption\{(.*?)\}", block, re.S)
        tabular = re.search(
            r"\\begin\{(?:tabular|tabularx)\}.*?\n(.*?)\\end\{(?:tabular|tabularx)\}",
            block,
            re.S,
        )
        if not tabular:
            raise ValueError("Found a table environment without a tabular body")
        body = tabular.group(1)
        if r"\midrule" in body:
            body = body.split(r"\midrule", 1)[1]
        body = body.split(r"\bottomrule", 1)[0]
        rows = []
        for line in body.splitlines():
            if "&" not in line or r"\\" not in line:
                continue
            row = line.split(r"\\", 1)[0]
            rows.append([cell.strip() for cell in row.split("&")])
        tables.append(
            {
                "label": label.group(1) if label else "(unlabelled)",
                "caption": caption.group(1).strip() if caption else "",
                "rows": rows,
            }
        )
    return tables


def text(cell: str) -> str:
    value = re.sub(r"\\texttt\{([^}]*)\}", r"\1", cell)
    value = value.replace(r"\_", "_").replace("$", "")
    value = re.sub(r"\\(?:alpha|%|,)", "", value)
    value = value.replace("{,}", ".").replace(",", ".")
    return value.strip()


def numbers(cell: str) -> list[float]:
    return [float(token) for token in NUMBER.findall(text(cell))]


def close(actual: float, expected: float) -> bool:
    return math.isfinite(actual) and math.isfinite(expected) and abs(actual - expected) <= 0.00051


def require_equal(actual: float, expected: float, context: str, failures: list[str]) -> None:
    if not close(actual, expected):
        failures.append(f"{context}: report={actual:g}, CSV={expected:g}")


def by_key(rows: list[dict[str, str]], variable: str, model: str) -> dict[str, str] | None:
    return next(
        (row for row in rows if row.get("Variables") == variable and row.get("Modèle") == model),
        None,
    )


def check_schema_table(table: dict[str, object], source_rows: list[dict[str, str]], failures: list[str]) -> None:
    rows = table["rows"]
    variables = []
    for row in rows:
        match = re.search(r"\\texttt\{([^}]+)\}", row[0])
        if match:
            variables.append(match.group(1))
    source_columns = list(source_rows[0])
    if variables != source_columns:
        failures.append(
            f"tab:variables: listed columns {variables!r} differ from Cleveland CSV {source_columns!r}"
        )
    caption_numbers = numbers(str(table["caption"]))
    if len(source_rows) != 297 or len(source_columns) != 14:
        failures.append("Cleveland source CSV is not the documented 297-by-14 dataset")
    if caption_numbers[:2] != [297.0, 14.0]:
        failures.append(f"tab:variables: caption dimensions {caption_numbers[:2]!r} differ from source CSV")
    categorical_values = {
        "sex": {0, 1},
        "cp": {0, 1, 2, 3},
        "fbs": {0, 1},
        "restecg": {0, 1, 2},
        "exang": {0, 1},
        "slope": {0, 1, 2},
        "ca": {0, 1, 2, 3},
        "thal": {0, 1, 2},
        "condition": {0, 1},
    }
    for column, expected in categorical_values.items():
        observed = {int(float(row[column])) for row in source_rows if row[column].strip()}
        if not expected <= observed:
            failures.append(f"tab:variables: {column} coding {sorted(expected)} not present in source CSV")


def check_single_table(table: dict[str, object], csv_rows: list[dict[str, str]], failures: list[str]) -> int:
    columns = ["F1 CV", "Accuracy", "Précision", "Rappel", "F1", "AUC"]
    checked = 0
    for row in table["rows"]:
        if len(row) != 9:
            failures.append(f"tab:single: expected 9 cells, found {len(row)} in {row!r}")
            continue
        variable = text(row[0])
        if variable == "--":
            variable = "-"
        model = "Arbre CART" if text(row[1]) == "CART" else text(row[1])
        expected = by_key(csv_rows, variable, model)
        if expected is None:
            failures.append(f"tab:single: no resultats_seed42.csv row for {variable}/{model}")
            continue
        setting_nums = numbers(row[2])
        csv_setting_nums = numbers(expected.get("Réglage", ""))
        if setting_nums != csv_setting_nums:
            failures.append(f"tab:single {variable}/{model} setting {setting_nums} != CSV {csv_setting_nums}")
        for cell, column in zip(row[3:], columns):
            reported = numbers(cell)
            saved = numbers(expected.get(column, ""))
            if not reported and not saved:
                continue
            if len(reported) != 1 or len(saved) != 1:
                failures.append(f"tab:single {variable}/{model} {column}: report {cell!r}, CSV {expected.get(column)!r}")
            else:
                require_equal(reported[0], saved[0], f"tab:single {variable}/{model} {column}", failures)
                checked += 1
    return checked


def check_multi_table(table: dict[str, object], csv_rows: list[dict[str, str]], failures: list[str]) -> int:
    columns = ["Rappel", "F1", "AUC", "Accuracy"]
    checked = 0
    for row in table["rows"]:
        if len(row) != 6:
            failures.append(f"tab:multi: expected 6 cells, found {len(row)} in {row!r}")
            continue
        variable = text(row[0])
        if variable == "--":
            variable = "-"
        model = "Arbre CART" if text(row[1]) == "CART" else text(row[1])
        expected = by_key(csv_rows, variable, model)
        if expected is None:
            failures.append(f"tab:multi: no resultats_multi_seed.csv row for {variable}/{model}")
            continue
        for cell, column in zip(row[2:], columns):
            reported = numbers(cell)
            saved = numbers(expected.get(column, ""))
            if not reported and not saved:
                continue
            if len(reported) != 2 or len(saved) != 2:
                failures.append(f"tab:multi {variable}/{model} {column}: report {cell!r}, CSV {expected.get(column)!r}")
                continue
            for actual, reference, stat in zip(reported, saved, ("mean", "std")):
                require_equal(actual, reference, f"tab:multi {variable}/{model} {column} {stat}", failures)
                checked += 1
    return checked


def check_external_table(table: dict[str, object], csv_rows: list[dict[str, str]], failures: list[str]) -> int:
    names = {
        "Hongrie": "processed.hungarian.data",
        "Suisse": "processed.switzerland.data",
        "VA Long Beach": "processed.va.data",
    }
    metric_columns = [
        "Accuracy", "Balanced acc.", "Rappel", "Spécificité", "Précision", "F1", "AUC",
        "Baseline SAIN", "Baseline MALADE",
    ]
    checked = 0
    seen = set()
    for row in table["rows"]:
        if len(row) != 14:
            failures.append(f"tab:external: expected 14 cells, found {len(row)} in {row!r}")
            continue
        name = text(row[0])
        dataset = names.get(name)
        expected = next((r for r in csv_rows if r.get("Dataset") == dataset), None)
        if expected is None:
            failures.append(f"tab:external: no resultats_validation_externe.csv row for {name}")
            continue
        seen.add(dataset)
        numeric = [numbers(cell) for cell in row]
        require_equal(numeric[1][0], float(expected["n"]), f"tab:external {name} n", failures); checked += 1
        require_equal(numeric[2][0], round(float(expected["% malades"]) * 100, 1), f"tab:external {name} prevalence (%)", failures); checked += 1
        if numeric[3] != [float(expected["Variables"]), 13.0]:
            failures.append(f"tab:external {name} variables {numeric[3]} != [{expected['Variables']}, 13]")
        else:
            checked += 2
        if text(row[4]).lower() != expected["Politique"].lower():
            failures.append(f"tab:external {name} policy {text(row[4])!r} != {expected['Politique']!r}")
        else:
            checked += 1
        for cell, column in zip(row[5:], metric_columns):
            reported = numbers(cell)
            saved = numbers(expected.get(column, ""))
            if len(reported) != 1 or len(saved) != 1:
                failures.append(f"tab:external {name} {column}: report {cell!r}, CSV {expected.get(column)!r}")
            else:
                require_equal(reported[0], saved[0], f"tab:external {name} {column}", failures)
                checked += 1
    for dataset in names.values():
        if not any(row.get("Dataset") == dataset for row in csv_rows):
            failures.append(f"resultats_validation_externe.csv is missing {dataset}")
        elif dataset not in seen:
            failures.append(f"tab:external is missing the {dataset} row")
    return checked


def main() -> int:
    tex = TEX.read_text(encoding="utf-8")
    tables = parse_tables(tex)
    by_label = {str(table["label"]): table for table in tables}
    required = {"tab:variables", "tab:single", "tab:multi", "tab:external"}
    missing = required - by_label.keys()
    failures = [f"Missing LaTeX table {label}" for label in sorted(missing)]
    source_rows = read_csv(SOURCE)
    single = read_csv(RESULTS / "resultats_seed42.csv")
    multi = read_csv(RESULTS / "resultats_multi_seed.csv")
    external = read_csv(RESULTS / "resultats_validation_externe.csv")
    if not missing:
        check_schema_table(by_label["tab:variables"], source_rows, failures)
        checked = (
            check_single_table(by_label["tab:single"], single, failures)
            + check_multi_table(by_label["tab:multi"], multi, failures)
            + check_external_table(by_label["tab:external"], external, failures)
        )
    else:
        checked = 0
    print(f"Parsed {len(tables)} LaTeX tables; checked {checked} result cells against resultats/*.csv.")
    print("The variable-schema table was checked against the Cleveland source CSV.")
    if failures:
        print(f"Mismatches: {len(failures)}")
        for failure in failures:
            print(f"- {failure}")
        return 1
    print("Mismatches: 0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
