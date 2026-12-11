import unittest
import pandas as pd

class TestStudentData(unittest.TestCase):
    def test_dataset_columns_and_values(self):
        from pathlib import Path
        data = Path(__file__).resolve().parents[1] / "data" / "student_performance.csv"
        df = pd.read_csv(data)
        self.assertTrue({"study_hours_per_day", "attendance_percentage",
                         "previous_score", "assignment_average", "result"}.issubset(df.columns))
        self.assertTrue(set(df["result"].unique()).issubset({"Pass", "At Risk"}))
        self.assertGreater(len(df), 0)

if __name__ == "__main__":
    unittest.main()
