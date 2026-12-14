import os
import tempfile
import unittest

import openpyxl
import pandas as pd

from weighted_crosstab import (
    CrossTabError,
    calculate_all_demographic_crosstabs,
    calculate_crosstab,
    calculate_demographic_crosstab,
    calculate_net_summary,
    find_demographic_columns,
    find_question_ids,
    parse_nets,
    write_result,
)


class WeightedCrossTabTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame(
            {
                "Qsingle": [1, 2, 1, 2],
                "Qmulti_1": [1, 1, 0, 0],
                "Qmulti_2": [1, 0, 1, 0],
                "xf": [2.0, 3.0, 5.0, 7.0],
            }
        )

    def test_weighted_cells_and_percentages(self):
        result = calculate_crosstab(self.data, "Qsingle", "Qmulti")

        self.assertEqual(result["Weighted"].loc["1", "1"], 2.0)
        self.assertEqual(result["Weighted"].loc["1", "2"], 7.0)
        self.assertAlmostEqual(result["Row %"].loc["1", "1"], 2 / 7)
        self.assertAlmostEqual(result["Column %"].loc["1", "1"], 2 / 5)
        self.assertAlmostEqual(result["Total %"].loc["1", "1"], 2 / 17)

    def test_multiselect_net_counts_a_respondent_once(self):
        result = calculate_crosstab(
            self.data,
            "Qsingle",
            "Qmulti",
            column_nets=parse_nets(["NET=1,2"]),
        )

        # Respondent 1 selected both options, but contributes once to the NET.
        self.assertEqual(result["Weighted"].loc["1", "NET"], 7.0)
        self.assertEqual(result["Weighted"].loc["2", "NET"], 3.0)

    def test_multiselect_rejects_non_binary_values(self):
        invalid = self.data.copy()
        invalid.loc[0, "Qmulti_1"] = 2

        with self.assertRaisesRegex(CrossTabError, "other than 0/1"):
            calculate_crosstab(invalid, "Qsingle", "Qmulti")

    def test_net_requires_known_options(self):
        with self.assertRaisesRegex(CrossTabError, "not available"):
            calculate_crosstab(
                self.data,
                "Qsingle",
                "Qmulti",
                column_nets=parse_nets(["NET=1,9"]),
            )

    def test_demographic_crosstab_uses_all_columns_after_weight(self):
        data = self.data.copy()
        data["Demo A"] = [1, 1, 1, 0]
        data["Demo B"] = [0, 1, 0, 1]

        demographics = find_demographic_columns(data)
        result = calculate_demographic_crosstab(
            data, "Qsingle", demographics
        )

        self.assertEqual(demographics, ["Demo A", "Demo B"])
        self.assertEqual(result["Weighted"].loc["1", "Demo A"], 7.0)
        self.assertAlmostEqual(result["Column %"].loc["1", "Demo A"], 7 / 10)

    def test_question_ids_are_grouped_before_weight_column(self):
        data = pd.DataFrame(
            {"Q609_1": [1], "Q609_2": [0], "xf": [1], "Demo": [1], "Q999_1": [1]}
        )

        self.assertEqual(find_question_ids(data), ["Q609"])
        self.assertEqual(find_demographic_columns(data), ["Demo", "Q999_1"])

    def test_all_demographic_crosstabs_include_every_question_and_blank_rows(self):
        data = pd.DataFrame(
            {
                "Qsingle": [1, 2, 1, 2],
                "Qmulti_1": [1, 1, 0, 0],
                "Qmulti_2": [1, 0, 1, 0],
                "xf": [2.0, 3.0, 5.0, 7.0],
            }
        )
        data = data.rename(
            columns={"Qsingle": "Q1", "Qmulti_1": "Q2_1", "Qmulti_2": "Q2_2"}
        )
        data["Demo A"] = [1, 1, 1, 0]
        data["Demo B"] = [0, 1, 0, 1]

        result = calculate_all_demographic_crosstabs(data)

        weighted = result["Weighted"]
        self.assertIn("Question", weighted.columns)
        self.assertIn("Total", weighted.columns)
        self.assertIn("Demo A", weighted.columns)
        self.assertIn("Demo B", weighted.columns)
        self.assertEqual(
            set(weighted["Question"].dropna()) - {"", "Base"},
            {"Q1", "Q2"},
        )
        self.assertTrue((weighted["Question"] == "").sum() >= 2)
        base_rows = weighted[weighted["Question"] == "Base"]
        self.assertEqual(len(base_rows), 2)
        self.assertTrue((base_rows["Demo A"] > 0).all())
        self.assertTrue((base_rows["Demo B"] > 0).all())
        self.assertEqual(weighted.iloc[0]["Question"], "Base")
        self.assertIn("Column %", result)
        self.assertIn("Bases", result)

    def test_grid_question_columns_are_kept_as_single_select_questions(self):
        data = pd.DataFrame(
            {
                "Q748_A_1": [3.0, 3.0, 3.0, 4.0],
                "Q748_A_2": [1.0, 2.0, 3.0, 4.0],
                "xf": [2.0, 3.0, 5.0, 7.0],
                "Demo": [1, 1, 0, 1],
            }
        )

        questions = find_question_ids(data)

        self.assertEqual(questions, ["Q748_A_1", "Q748_A_2"])

        result = calculate_all_demographic_crosstabs(data)
        weighted = result["Weighted"]
        self.assertIn("Q748_A_1", set(weighted["Question"]))
        self.assertIn("Q748_A_2", set(weighted["Question"]))

    def test_all_demographic_report_includes_total_level(self):
        data = pd.DataFrame(
            {
                "Q1": [1, 2, 1, 2],
                "xf": [2.0, 3.0, 5.0, 7.0],
                "Demo": [1, 1, 0, 1],
            }
        )

        result = calculate_all_demographic_crosstabs(data)

        base_row = result["Weighted"][result["Weighted"]["Question"] == "Base"].iloc[0]
        self.assertEqual(base_row["Total"], 17.0)

        percentages = result["Column %"]
        option_rows = percentages[
            (percentages["Question"] == "Q1") & (percentages["Option"] == "1")
        ]
        self.assertAlmostEqual(option_rows.iloc[0]["Total"], 7 / 17)

    def test_standalone_net_summary_unions_multi_selects(self):
        data = self.data.copy()
        data["Demo A"] = [1, 1, 1, 0]
        data["Demo B"] = [0, 1, 0, 1]
        result = calculate_net_summary(
            data,
            "Qmulti",
            nets=parse_nets(["NET=1,2"]),
            demographic_columns=["Demo A", "Demo B"],
        )

        self.assertEqual(result["Weighted"].loc["NET", "Demo A"], 10.0)
        self.assertEqual(result["Weighted"].loc["NET", "Demo B"], 3.0)
        self.assertAlmostEqual(result["Column %"].loc["NET", "Demo B"], 0.3)

    def test_writer_saves_demographic_and_net_result_sheets(self):
        demographic_data = self.data.copy()
        demographic_data["Demo"] = [1, 1, 0, 1]
        demographic_result = calculate_demographic_crosstab(
            demographic_data, "Qsingle", ["Demo"]
        )
        net_result = calculate_net_summary(
            demographic_data,
            "Qmulti",
            nets=parse_nets(["NET=1,2"]),
            demographic_columns=["Demo"],
        )

        with tempfile.TemporaryDirectory() as directory:
            demo_path = os.path.join(directory, "demographics.xlsx")
            net_path = os.path.join(directory, "net.xlsx")
            write_result(demographic_result, demo_path)
            write_result(net_result, net_path)

            demo_book = openpyxl.load_workbook(demo_path, read_only=True)
            try:
                self.assertIn("Column %", demo_book.sheetnames)
            finally:
                demo_book.close()
            net_book = openpyxl.load_workbook(net_path, data_only=True)
            try:
                self.assertIn("Weighted", net_book.sheetnames)
                self.assertIn("Column %", net_book.sheetnames)
                self.assertEqual(net_book["Column %"]["B2"].number_format, "0%")
            finally:
                net_book.close()

    def test_combined_column_percent_base_displays_as_integer(self):
        data = pd.DataFrame(
            {
                "Q1": [1, 2, 1, 2],
                "xf": [2.0, 3.0, 5.0, 7.0],
                "Demo": [1, 1, 0, 1],
            }
        )
        result = calculate_all_demographic_crosstabs(data)

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "all.xlsx")
            write_result(result, path)

            book = openpyxl.load_workbook(path, data_only=True)
            try:
                sheet = book["Column %"]
                base_row = next(
                    row
                    for row in range(2, sheet.max_row + 1)
                    if sheet.cell(row=row, column=2).value == "Base"
                )
                demo_column = next(
                    column
                    for column in range(1, sheet.max_column + 1)
                    if sheet.cell(row=1, column=column).value == "Demo"
                )
                self.assertEqual(
                    sheet.cell(row=base_row, column=demo_column).number_format,
                    "#,##0",
                )
                option_row = base_row + 1
                self.assertEqual(
                    sheet.cell(row=option_row, column=demo_column).number_format,
                    "0%",
                )
            finally:
                book.close()


if __name__ == "__main__":
    unittest.main()
