#!/usr/bin/env python3
"""Create a weighted survey cross-tab from CSV or Excel data."""

import argparse
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


class CrossTabError(ValueError):
    """Raised when the input data or cross-tab definition is invalid."""


def _display_value(value):
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)) and math.isfinite(float(value)):
        if float(value).is_integer():
            return str(int(value))
    return str(value).strip()


def _sort_key(value):
    try:
        return (0, float(value))
    except (TypeError, ValueError):
        return (1, str(value).casefold())


def parse_nets(net_specs):
    """Parse repeated `Label=option1,option2` command-line definitions."""
    nets = []
    for spec in net_specs or []:
        if "=" not in spec:
            raise CrossTabError(
                f"Invalid NET '{spec}'. Use the format Label=option1,option2."
            )
        label, raw_options = spec.split("=", 1)
        label = label.strip()
        options = [item.strip() for item in raw_options.split(",") if item.strip()]
        if not label or not options:
            raise CrossTabError(
                f"Invalid NET '{spec}'. Provide a label and at least one option."
            )
        nets.append((label, options))
    return nets


def _question_columns(df, question):
    if question in df.columns:
        return [question]

    prefix = question + "_"
    columns = [
        column
        for column in df.columns
        if isinstance(column, str) and column.startswith(prefix)
    ]
    if not columns:
        raise CrossTabError(
            f"Question '{question}' was not found. Use an exact column name or "
            "a question prefix such as Q505."
        )
    return columns


def _resolve_option(option, options, question, column_by_option):
    if option in options:
        return option
    # Also accept full column names for multi-select options.
    for code, column in column_by_option.items():
        if option == column:
            return code
    raise CrossTabError(
        f"Option '{option}' is not available for question '{question}'. "
        f"Options: {', '.join(options)}"
    )


def build_question(df, question, net_specs=None):
    """Return category masks and a valid-response mask for one question."""
    columns = _question_columns(df, question)
    options = {}
    column_by_option = {}

    if len(columns) == 1:
        series = df[columns[0]]
        for value in series.dropna().unique():
            code = _display_value(value)
            options[code] = series.map(
                lambda cell: False if pd.isna(cell) else _display_value(cell) == code
            )
        valid = series.notna()
    else:
        for column in columns:
            if not isinstance(column, str):
                raise CrossTabError(f"Question '{question}' has a non-text column name.")
            option = column[len(question) + 1 :]
            numeric = pd.to_numeric(df[column], errors="coerce")
            invalid = df[column].notna() & (
                numeric.isna() | ~numeric.isin([0, 1])
            )
            if invalid.any():
                examples = df.loc[invalid, column].astype(str).head(5).tolist()
                raise CrossTabError(
                    f"Question '{question}' has multiple columns but '{column}' "
                    "contains values other than 0/1. It cannot be treated as a "
                    f"multi-select question. Examples: {examples}"
                )
            options[option] = numeric.eq(1)
            column_by_option[option] = column
        valid = df[columns].notna().any(axis=1)

    if not options:
        raise CrossTabError(
            f"Question '{question}' has no observed categories or option columns."
        )

    for label, requested_options in net_specs or []:
        if label in options:
            raise CrossTabError(
                f"NET label '{label}' duplicates an existing option in '{question}'."
            )
        resolved = [
            _resolve_option(code, options, question, column_by_option)
            for code in requested_options
        ]
        options[label] = pd.concat(
            [options[code].astype(bool) for code in resolved], axis=1
        ).any(axis=1)

    ordered = sorted(
        (option for option in options if not any(option == net[0] for net in net_specs or [])),
        key=_sort_key,
    )
    ordered.extend(label for label, _ in net_specs or [])
    return {option: options[option] for option in ordered}, valid


def _weighted_sum(mask, weights):
    return float(weights.loc[mask].sum())


def _binary_selection(df, column, description):
    numeric = pd.to_numeric(df[column], errors="coerce")
    invalid = df[column].notna() & (numeric.isna() | ~numeric.isin([0, 1]))
    if invalid.any():
        examples = df.loc[invalid, column].astype(str).head(5).tolist()
        raise CrossTabError(
            f"{description} '{column}' must contain 0/1 values. Examples: {examples}"
        )
    return numeric.eq(1)


def calculate_crosstab(df, row_question, column_question, weight_column="xf",
                       row_nets=None, column_nets=None):
    """Calculate weighted cells and percentages.

    Row % divides by the weighted base for that row category among valid
    column-question respondents; Column % uses the corresponding column base.
    Total % divides by the weighted base valid on both questions. Multi-select
    options can overlap, so their percentages may add up to more than 100%.
    """
    if weight_column not in df.columns:
        raise CrossTabError(f"Weight column '{weight_column}' was not found.")

    weights = pd.to_numeric(df[weight_column], errors="coerce")
    invalid_weight = df[weight_column].notna() & weights.isna()
    if invalid_weight.any():
        examples = df.loc[invalid_weight, weight_column].astype(str).head(5).tolist()
        raise CrossTabError(
            f"Weight column '{weight_column}' contains non-numeric values: {examples}"
        )
    if (~np.isfinite(weights.dropna())).any() or (weights.dropna() < 0).any():
        raise CrossTabError(
            f"Weight column '{weight_column}' must contain finite, non-negative values."
        )

    row_options, row_valid = build_question(df, row_question, row_nets)
    column_options, column_valid = build_question(df, column_question, column_nets)
    weight_valid = weights.notna()
    row_valid = row_valid & weight_valid
    column_valid = column_valid & weight_valid
    both_valid = row_valid & column_valid

    rows = list(row_options)
    columns = list(column_options)
    weighted = pd.DataFrame(0.0, index=rows, columns=columns)
    row_percent = pd.DataFrame(np.nan, index=rows, columns=columns)
    column_percent = pd.DataFrame(np.nan, index=rows, columns=columns)
    total_percent = pd.DataFrame(np.nan, index=rows, columns=columns)

    row_bases = {}
    for row in rows:
        row_mask = row_options[row] & row_valid
        row_bases[row] = _weighted_sum(row_mask & column_valid, weights)
        for column in columns:
            column_mask = column_options[column] & column_valid
            cell_weight = _weighted_sum(row_mask & column_mask, weights)
            weighted.loc[row, column] = cell_weight
            column_base = _weighted_sum(column_mask & row_valid, weights)
            total_base = _weighted_sum(both_valid, weights)
            if row_bases[row] > 0:
                row_percent.loc[row, column] = cell_weight / row_bases[row]
            if column_base > 0:
                column_percent.loc[row, column] = cell_weight / column_base
            if total_base > 0:
                total_percent.loc[row, column] = cell_weight / total_base

    column_bases = {
        column: _weighted_sum(
            column_options[column] & column_valid & row_valid, weights
        )
        for column in columns
    }
    bases = pd.DataFrame(
        [
            {"Dimension": "Row", "Category": category, "Weighted base": base}
            for category, base in row_bases.items()
        ]
        + [
            {"Dimension": "Column", "Category": category, "Weighted base": base}
            for category, base in column_bases.items()
        ]
        + [
            {
                "Dimension": "Both questions",
                "Category": "Valid-response base",
                "Weighted base": _weighted_sum(both_valid, weights),
            }
        ]
    )

    return {
        "Weighted": weighted,
        "Row %": row_percent,
        "Column %": column_percent,
        "Total %": total_percent,
        "Bases": bases,
    }


def calculate_demographic_crosstab(df, question, demographic_columns,
                                   weight_column="xf"):
    """Cross-tab question categories against every selected demo flag (=1)."""
    if weight_column not in df.columns:
        raise CrossTabError(f"Weight column '{weight_column}' was not found.")
    weights = pd.to_numeric(df[weight_column], errors="coerce")
    invalid_weight = df[weight_column].notna() & weights.isna()
    if invalid_weight.any():
        raise CrossTabError(f"Weight column '{weight_column}' contains non-numeric values.")
    if (~np.isfinite(weights.dropna())).any() or (weights.dropna() < 0).any():
        raise CrossTabError(
            f"Weight column '{weight_column}' must contain finite, non-negative values."
        )

    options, question_valid = build_question(df, question)
    weight_valid = weights.notna()
    question_valid = question_valid & weight_valid
    weighted = pd.DataFrame(0.0, index=list(options), columns=demographic_columns)
    percentages = pd.DataFrame(
        np.nan, index=list(options), columns=demographic_columns
    )
    bases = []

    for demographic in demographic_columns:
        selected = _binary_selection(df, demographic, "Demographic") & question_valid
        base = _weighted_sum(selected, weights)
        bases.append(
            {
                "Dimension": "Socio-demographic",
                "Category": demographic,
                "Weighted base": base,
            }
        )
        for option, option_mask in options.items():
            cell_weight = _weighted_sum(option_mask & selected, weights)
            weighted.loc[option, demographic] = cell_weight
            if base > 0:
                percentages.loc[option, demographic] = cell_weight / base

    bases.append(
        {
            "Dimension": "Question",
            "Category": "Valid-response base",
            "Weighted base": _weighted_sum(question_valid, weights),
        }
    )
    return {
        "Weighted": weighted,
        "Column %": percentages,
        "Bases": pd.DataFrame(bases),
    }


def calculate_all_demographic_crosstabs(df, weight_column="xf"):
    """Create combined demographic cross-tabs for every question before the weight column."""
    questions = find_question_ids(df, weight_column)
    demographics = find_demographic_columns(df, weight_column)

    weighted_rows = []
    percentage_rows = []
    base_rows = []

    for question in questions:
        result = calculate_demographic_crosstab(
            df, question, demographics, weight_column
        )

        options, question_valid = build_question(df, question)
        weights = pd.to_numeric(df[weight_column], errors="coerce")
        weight_valid = weights.notna()
        question_valid = question_valid & weight_valid
        total_base = _weighted_sum(question_valid, weights)

        weighted_base_row = {"Question": "Base", "Option": "", "Total": total_base}
        percentage_base_row = {"Question": "Base", "Option": "", "Total": total_base}
        demo_bases = {
            base["Category"]: base["Weighted base"]
            for base in result["Bases"].to_dict("records")
            if base["Dimension"] == "Socio-demographic"
        }
        for demographic in demographics:
            weighted_base_row[demographic] = demo_bases.get(demographic, 0.0)
            percentage_base_row[demographic] = demo_bases.get(demographic, 0.0)
        weighted_rows.append(weighted_base_row)
        percentage_rows.append(percentage_base_row)

        for option in result["Weighted"].index:
            weighted_row = {
                "Question": question,
                "Option": _display_value(option),
                "Total": 0.0,
            }
            percentage_row = {
                "Question": question,
                "Option": _display_value(option),
                "Total": np.nan,
            }
            option_mask = options[_display_value(option)]
            total_weight = _weighted_sum(option_mask & question_valid, weights)
            weighted_row["Total"] = total_weight
            if total_base > 0:
                percentage_row["Total"] = total_weight / total_base
            for demographic in demographics:
                weighted_row[demographic] = result["Weighted"].loc[option, demographic]
                percentage_row[demographic] = result["Column %"].loc[option, demographic]
            weighted_rows.append(weighted_row)
            percentage_rows.append(percentage_row)

        for base in result["Bases"].to_dict("records"):
            base_rows.append({
                "Question": question,
                "Dimension": base["Dimension"],
                "Category": base["Category"],
                "Weighted base": base["Weighted base"],
            })

        weighted_rows.append({"Question": "", "Option": ""})
        percentage_rows.append({"Question": "", "Option": ""})

    weighted = pd.DataFrame(weighted_rows)
    percentages = pd.DataFrame(percentage_rows)

    if weighted.empty:
        raise CrossTabError("No question cross-tabs were generated.")

    weighted = weighted.fillna("")
    percentages = percentages.fillna(np.nan)
    return {
        "Weighted": weighted,
        "Column %": percentages,
        "Bases": pd.DataFrame(base_rows),
    }


def calculate_net_summary(df, question, weight_column="xf", nets=None,
                          demographic_columns=None):
    """Calculate weighted option and NET totals across all demographic flags."""
    if weight_column not in df.columns:
        raise CrossTabError(f"Weight column '{weight_column}' was not found.")
    if demographic_columns is None:
        demographic_columns = find_demographic_columns(df, weight_column)
    if not demographic_columns:
        raise CrossTabError(
            f"No demographic columns were found after weight column '{weight_column}'."
        )
    weights = pd.to_numeric(df[weight_column], errors="coerce")
    invalid_weight = df[weight_column].notna() & weights.isna()
    if invalid_weight.any():
        raise CrossTabError(f"Weight column '{weight_column}' contains non-numeric values.")
    if (~np.isfinite(weights.dropna())).any() or (weights.dropna() < 0).any():
        raise CrossTabError(
            f"Weight column '{weight_column}' must contain finite, non-negative values."
        )

    options, valid = build_question(df, question, nets)
    valid = valid & weights.notna()
    weighted = pd.DataFrame(
        0.0, index=list(options), columns=demographic_columns
    )
    percentages = pd.DataFrame(
        np.nan, index=list(options), columns=demographic_columns
    )
    bases = []

    for demographic in demographic_columns:
        selected = _binary_selection(df, demographic, "Demographic") & valid
        base = _weighted_sum(selected, weights)
        bases.append(
            {
                "Dimension": "Socio-demographic",
                "Category": demographic,
                "Weighted base": base,
            }
        )
        for option, option_mask in options.items():
            total = _weighted_sum(option_mask & selected, weights)
            weighted.loc[option, demographic] = total
            if base > 0:
                percentages.loc[option, demographic] = total / base

    bases.append(
        {
            "Dimension": "Question",
            "Category": "Valid-response base",
            "Weighted base": _weighted_sum(valid, weights),
        }
    )
    return {
        "Weighted": weighted,
        "Column %": percentages,
        "Bases": pd.DataFrame(bases),
    }


def find_question_ids(df, weight_column="xf"):
    if weight_column not in df.columns:
        raise CrossTabError(f"Weight column '{weight_column}' was not found.")
    columns_before_weight = df.columns[: df.columns.get_loc(weight_column)]
    pattern = re.compile(r"^(Q\d+(?:_[A-Za-z]+)?)(?:_\d+)?$")
    questions = []
    for column in columns_before_weight:
        match = pattern.match(str(column))
        if not match:
            continue

        base = match.group(1)
        suffix_match = re.match(r"^" + re.escape(base) + r"_\d+$", str(column))
        if not suffix_match:
            if str(column) not in questions:
                questions.append(str(column))
            continue

        sibling_columns = [
            candidate
            for candidate in columns_before_weight
            if isinstance(candidate, str)
            and re.match(r"^" + re.escape(base) + r"_\d+$", candidate)
        ]
        is_multiselect = bool(sibling_columns)
        for sibling in sibling_columns:
            numeric = pd.to_numeric(df[sibling], errors="coerce")
            invalid = df[sibling].notna() & (
                numeric.isna() | ~numeric.isin([0, 1])
            )
            if invalid.any():
                is_multiselect = False
                break

        if is_multiselect:
            if base not in questions:
                questions.append(base)
        elif str(column) not in questions:
            questions.append(str(column))
    if not questions:
        raise CrossTabError(
            "No question columns were found before the weight column."
        )
    return questions


def find_demographic_columns(df, weight_column="xf"):
    if weight_column not in df.columns:
        raise CrossTabError(f"Weight column '{weight_column}' was not found.")
    start = df.columns.get_loc(weight_column) + 1
    columns = list(df.columns[start:])
    if not columns:
        raise CrossTabError(
            f"No columns were found after weight column '{weight_column}'."
        )
    return columns


def read_data(input_path, sheet_name, encoding):
    path = Path(input_path)
    if not path.is_file():
        raise CrossTabError(f"Input file not found: {input_path}")
    suffix = path.suffix.casefold()
    if suffix == ".csv":
        return pd.read_csv(path, encoding=encoding)
    if suffix in {".xlsx", ".xlsm", ".xls"}:
        try:
            return pd.read_excel(path, sheet_name=sheet_name)
        except ValueError as exc:
            raise CrossTabError(
                f"Could not read sheet '{sheet_name}' from '{input_path}': {exc}"
            ) from exc
    raise CrossTabError("Input must be a .csv, .xlsx, .xlsm, or .xls file.")


def write_result(result, output_path):
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        for sheet_name, frame in result.items():
            frame.to_excel(writer, sheet_name=sheet_name)

    from openpyxl import load_workbook

    workbook = load_workbook(output_path)
    for sheet_name in ("Row %", "Column %", "Total %"):
        if sheet_name not in workbook.sheetnames:
            continue
        worksheet = workbook[sheet_name]
        worksheet.freeze_panes = "B2"
        question_column = next(
            (
                column
                for column in range(1, worksheet.max_column + 1)
                if worksheet.cell(row=1, column=column).value == "Question"
            ),
            None,
        )
        for row in worksheet.iter_rows(min_row=2, min_col=2):
            for cell in row:
                if (
                    question_column is not None
                    and worksheet.cell(row=cell.row, column=question_column).value == "Base"
                ):
                    cell.number_format = "#,##0"
                else:
                    cell.number_format = "0%"
    for sheet_name in ("Weighted", "Bases"):
        if sheet_name not in workbook.sheetnames:
            continue
        worksheet = workbook[sheet_name]
        question_column = next(
            (
                column
                for column in range(1, worksheet.max_column + 1)
                if worksheet.cell(row=1, column=column).value == "Question"
            ),
            None,
        )
        for row in worksheet.iter_rows():
            for cell in row:
                if isinstance(cell.value, (int, float)):
                    if sheet_name == "Bases":
                        cell.number_format = "#,##0"
                    elif (
                        question_column is not None
                        and worksheet.cell(row=cell.row, column=question_column).value == "Base"
                    ):
                        cell.number_format = "#,##0"
                    else:
                        cell.number_format = "#,##0.00"
    for worksheet in workbook.worksheets:
        percent_columns = [
            cell.column
            for cell in worksheet[1]
            if isinstance(cell.value, str) and "%" in cell.value
        ]
        for column in percent_columns:
            for row in range(2, worksheet.max_row + 1):
                question_column = next(
                    (
                        candidate
                        for candidate in range(1, worksheet.max_column + 1)
                        if worksheet.cell(row=1, column=candidate).value == "Question"
                    ),
                    None,
                )
                if (
                    question_column is not None
                    and worksheet.cell(row=row, column=question_column).value == "Base"
                ):
                    worksheet.cell(row=row, column=column).number_format = "#,##0"
                else:
                    worksheet.cell(row=row, column=column).number_format = "0%"
    workbook.save(output_path)


def run_gui():
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    root = tk.Tk()
    root.title("Weighted Survey Cross-Tab")
    root.geometry("800x570")
    root.minsize(720, 520)

    data = {"frame": None, "questions": [], "demographics": []}
    file_path = tk.StringVar()
    sheet_name = tk.StringVar(value="Sheet1")
    status = tk.StringVar(value="Select a data file, then click Load Data.")

    file_frame = ttk.LabelFrame(root, text="1. Select Survey Data")
    file_frame.pack(fill="x", padx=12, pady=(12, 6))
    ttk.Label(file_frame, text="Data file:").grid(row=0, column=0, padx=8, pady=8)
    ttk.Entry(file_frame, textvariable=file_path).grid(
        row=0, column=1, sticky="ew", padx=4, pady=8
    )
    sheet_combo = ttk.Combobox(
        file_frame, textvariable=sheet_name, width=16, state="readonly"
    )
    sheet_combo.grid(row=0, column=2, padx=6, pady=8)
    ttk.Button(file_frame, text="Browse...", command=lambda: browse_file()).grid(
        row=0, column=3, padx=4, pady=8
    )
    ttk.Button(file_frame, text="Load Data", command=lambda: load_data()).grid(
        row=0, column=4, padx=8, pady=8
    )
    file_frame.columnconfigure(1, weight=1)

    status_label = ttk.Label(root, textvariable=status, wraplength=720)
    status_label.pack(fill="x", padx=16, pady=4)

    notebook = ttk.Notebook(root)
    notebook.pack(fill="both", expand=True, padx=12, pady=8)

    question_tab = ttk.Frame(notebook, padding=16)
    demo_tab = ttk.Frame(notebook, padding=16)
    net_tab = ttk.Frame(notebook, padding=16)
    all_demo_tab = ttk.Frame(notebook, padding=16)
    notebook.add(question_tab, text="Question × Question")
    notebook.add(demo_tab, text="Question × Demographics")
    notebook.add(net_tab, text="NET (Separate)")
    notebook.add(all_demo_tab, text="All Questions × Banners & Demos")

    row_question = tk.StringVar()
    column_question = tk.StringVar()
    demo_question = tk.StringVar()
    net_question = tk.StringVar()
    row_combo = ttk.Combobox(question_tab, textvariable=row_question, state="readonly")
    column_combo = ttk.Combobox(
        question_tab, textvariable=column_question, state="readonly"
    )
    demo_combo = ttk.Combobox(demo_tab, textvariable=demo_question, state="readonly")
    net_combo = ttk.Combobox(net_tab, textvariable=net_question, state="readonly")

    ttk.Label(
        question_tab,
        text=(
            "Choose the row and column questions. For a multi-select question, select "
            "the question ID (for example, Q609); its 0/1 option columns such as "
            "Q609_1 and Q609_2 are detected automatically."
        ),
        wraplength=680,
    ).pack(anchor="w", pady=(0, 14))
    ttk.Label(question_tab, text="Row question:").pack(anchor="w")
    row_combo.pack(fill="x", pady=(2, 10))
    ttk.Label(question_tab, text="Column question:").pack(anchor="w")
    column_combo.pack(fill="x", pady=(2, 14))

    ttk.Label(
        demo_tab,
        text=(
            "Choose one question. Every field after xf is included as a demographic "
            "column. Each column counts respondents whose value is 1, weighted by xf."
        ),
        wraplength=680,
    ).pack(anchor="w", pady=(0, 14))
    ttk.Label(demo_tab, text="Question:").pack(anchor="w")
    demo_combo.pack(fill="x", pady=(2, 14))

    net_spec = tk.StringVar()
    ttk.Label(
        net_tab,
        text=(
            "NET is calculated separately from cross-tabulation. Enter option codes "
            "to combine, for example NET=1,2. Separate multiple NETs with semicolons, "
            "for example NET=1,2;Other=3,4. Each option/NET is a row, and every field "
            "after xf is a demographic column. Weighted counts and column percentages "
            "are included. A multi-select respondent is counted once per NET."
        ),
        wraplength=680,
    ).pack(anchor="w", pady=(0, 14))
    ttk.Label(
        all_demo_tab,
        text=(
            "Creates a single workbook report for every question before xf, "
            "cross-tabulated against every banner/demo column after xf. "
            "Each question includes a horizontal Base row, followed by a blank row."
        ),
        wraplength=680,
    ).pack(anchor="w", pady=(0, 14))
    ttk.Label(net_tab, text="Question:").pack(anchor="w")
    net_combo.pack(fill="x", pady=(2, 10))
    ttk.Label(net_tab, text="NET definitions:").pack(anchor="w")
    ttk.Entry(net_tab, textvariable=net_spec).pack(fill="x", pady=(2, 14))

    def save_result(result, suggested_name):
        destination = filedialog.asksaveasfilename(
            parent=root,
            title="Save cross-tab result",
            defaultextension=".xlsx",
            initialfile=suggested_name,
            filetypes=[("Excel workbook", "*.xlsx")],
        )
        if not destination:
            return
        write_result(result, destination)
        messagebox.showinfo("Completed", f"Results saved to:\n{destination}", parent=root)

    def report_error(exc):
        messagebox.showerror("Operation failed", str(exc), parent=root)

    def run_question_crosstab():
        if data["frame"] is None:
            messagebox.showwarning("Load data first", "Please select and load a data file.", parent=root)
            return
        try:
            result = calculate_crosstab(
                data["frame"], row_question.get(), column_question.get()
            )
            save_result(result, "question_crosstab.xlsx")
        except (CrossTabError, OSError, ValueError, ImportError) as exc:
            report_error(exc)

    def run_demographic_crosstab():
        if data["frame"] is None:
            messagebox.showwarning("Load data first", "Please select and load a data file.", parent=root)
            return
        try:
            result = calculate_demographic_crosstab(
                data["frame"], demo_question.get(), data["demographics"]
            )
            save_result(result, "question_by_demographics.xlsx")
        except (CrossTabError, OSError, ValueError, ImportError) as exc:
            report_error(exc)

    def run_net():
        if data["frame"] is None:
            messagebox.showwarning("Load data first", "Please select and load a data file.", parent=root)
            return
        try:
            definitions = parse_nets(
                [item.strip() for item in net_spec.get().split(";") if item.strip()]
            )
            result = calculate_net_summary(
                data["frame"],
                net_question.get(),
                nets=definitions,
                demographic_columns=data["demographics"],
            )
            save_result(result, "net_summary.xlsx")
        except (CrossTabError, OSError, ValueError, ImportError) as exc:
            report_error(exc)

    def run_all_demographic_crosstabs():
        if data["frame"] is None:
            messagebox.showwarning("Load data first", "Please select and load a data file.", parent=root)
            return
        try:
            result = calculate_all_demographic_crosstabs(data["frame"])
            save_result(result, "all_questions_by_banners_and_demos.xlsx")
        except (CrossTabError, OSError, ValueError, ImportError) as exc:
            report_error(exc)

    ttk.Button(
        question_tab, text="Create Question Cross-Tab...", command=run_question_crosstab
    ).pack(anchor="w", pady=6)
    ttk.Button(
        demo_tab, text="Create Demographic Cross-Tab...", command=run_demographic_crosstab
    ).pack(anchor="w", pady=6)
    ttk.Button(net_tab, text="Create NET Results...", command=run_net).pack(
        anchor="w", pady=6
    )
    ttk.Button(
        all_demo_tab,
        text="Create All Questions × Banners & Demos...",
        command=run_all_demographic_crosstabs,
    ).pack(anchor="w", pady=6)

    def refresh_questions(questions):
        row_combo["values"] = questions
        column_combo["values"] = questions
        demo_combo["values"] = questions
        net_combo["values"] = questions
        if questions:
            row_question.set(questions[0])
            column_question.set(questions[1] if len(questions) > 1 else questions[0])
            demo_question.set(questions[0])
            net_question.set(questions[0])

    def load_data():
        try:
            frame = read_data(file_path.get(), sheet_name.get(), "utf-8-sig")
            questions = find_question_ids(frame)
            demographics = find_demographic_columns(frame)
            data["frame"] = frame
            data["questions"] = questions
            data["demographics"] = demographics
            refresh_questions(questions)
            status.set(
                f"Loaded {len(frame):,} records, {len(questions)} questions, and "
                f"{len(demographics)} demographic columns after xf."
            )
        except (
            CrossTabError,
            OSError,
            UnicodeError,
            ValueError,
            ImportError,
            pd.errors.ParserError,
        ) as exc:
            data["frame"] = None
            report_error(exc)

    def browse_file():
        chosen = filedialog.askopenfilename(
            parent=root,
            title="Select survey data",
            filetypes=[
                ("Survey data", "*.xlsx *.xlsm *.xls *.csv"),
                ("All files", "*.*"),
            ],
        )
        if not chosen:
            return
        file_path.set(chosen)
        if Path(chosen).suffix.casefold() == ".csv":
            sheet_combo["values"] = ["Sheet1"]
            sheet_name.set("Sheet1")
            return
        try:
            excel = pd.ExcelFile(chosen)
            sheet_combo["values"] = excel.sheet_names
            preferred_sheet = excel.sheet_names[0] if excel.sheet_names else "Sheet1"
            for candidate in excel.sheet_names:
                headers = pd.read_excel(excel, sheet_name=candidate, nrows=0).columns
                if "xf" in headers:
                    preferred_sheet = candidate
                    break
            sheet_name.set(preferred_sheet)
            excel.close()
        except (OSError, ValueError, ImportError) as exc:
            report_error(exc)

    root.mainloop()
    return 0


def _prompt_value(prompt, default=None, required=False):
    hint = f" [{default}]" if default is not None else ""
    value = input(f"{prompt}{hint}: ").strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        value = value[1:-1]
    if not value and default is not None:
        return default
    if required and not value:
        raise CrossTabError(f"{prompt} is required.")
    return value


def interactive_arguments():
    print("Weighted survey cross-tab")
    print("Enter an Excel/CSV file path and the row/column question IDs.")
    input_path = _prompt_value("Input file path", required=True)
    sheet = _prompt_value("Excel sheet name (ignored for CSV)", default="Sheet1")
    row_question = _prompt_value("Row question ID", required=True)
    column_question = _prompt_value("Column question ID", required=True)
    weight = _prompt_value("Weight column", default="xf")
    row_nets = _prompt_value(
        "Row NETs, e.g. NET=1,2;Another NET=3,4 (optional)"
    )
    column_nets = _prompt_value(
        "Column NETs, e.g. NET=1,2;Another NET=3,4 (optional)"
    )
    output = _prompt_value("Output Excel path", default="weighted_crosstab.xlsx")

    arguments = [
        "--input", input_path,
        "--sheet", sheet,
        "--row", row_question,
        "--column", column_question,
        "--weight", weight,
        "--output", output,
    ]
    for spec in row_nets.split(";"):
        if spec.strip():
            arguments.extend(["--row-net", spec.strip()])
    for spec in column_nets.split(";"):
        if spec.strip():
            arguments.extend(["--column-net", spec.strip()])
    return arguments


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if argv == ["--gui"]:
        return run_gui()
    if not argv:
        try:
            argv = interactive_arguments()
        except (CrossTabError, EOFError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2

    parser = argparse.ArgumentParser(
        description=(
            "Create xf-weighted survey cross-tabs. A question with multiple "
            "0/1 option columns is treated as multi-select."
        ),
        epilog=(
            'Example: python weighted_crosstab.py --input survey.xlsx --sheet Sheet1 '
            '--row Q503 --column Q505 --row-net "NET=1,2" '
            '--column-net "NET=1,3" --output result.xlsx'
        ),
    )
    parser.add_argument("--input", required=True, help="Input CSV or Excel file")
    parser.add_argument("--sheet", default="Sheet1", help="Excel worksheet (default: Sheet1)")
    parser.add_argument("--row", help="Row question ID or column prefix")
    parser.add_argument("--column", help="Column question ID or prefix")
    parser.add_argument("--weight", default="xf", help="Weight field (default: xf)")
    parser.add_argument(
        "--all-demographics",
        "--all-banners-demos",
        dest="all_demographics",
        action="store_true",
        help="Export every question before xf cross-tabulated against every banner/demo after xf",
    )
    parser.add_argument(
        "--row-net", action="append", default=[], metavar="LABEL=OPTIONS",
        help="Add a row NET, e.g. --row-net 'NET=1,2' (repeatable)",
    )
    parser.add_argument(
        "--column-net", action="append", default=[], metavar="LABEL=OPTIONS",
        help="Add a column NET, e.g. --column-net 'NET=1,2' (repeatable)",
    )
    parser.add_argument("--output", default="weighted_crosstab.xlsx", help="Output workbook")
    parser.add_argument("--encoding", default="utf-8-sig", help="CSV encoding")
    args = parser.parse_args(argv)

    try:
        df = read_data(args.input, args.sheet, args.encoding)
        if args.all_demographics:
            result = calculate_all_demographic_crosstabs(df, args.weight)
            write_result(result, args.output)
            print(
                f"Finished. All-question demographic cross-tabs saved to: {args.output}"
            )
            print("Worksheets: Weighted, Column %, Bases")
            return 0
        if not args.row or not args.column:
            raise CrossTabError(
                "The --row and --column arguments are required unless "
                "--all-demographics is used."
            )
        result = calculate_crosstab(
            df,
            args.row,
            args.column,
            args.weight,
            parse_nets(args.row_net),
            parse_nets(args.column_net),
        )
        write_result(result, args.output)
    except (CrossTabError, OSError, UnicodeError, pd.errors.ParserError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    print(f"Finished. Weighted cross-tab saved to: {args.output}")
    print("Worksheets: Weighted, Row %, Column %, Total %, Bases")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
