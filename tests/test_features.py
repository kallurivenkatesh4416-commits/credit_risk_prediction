import sys
import unittest
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from credit_risk_prediction.features import build_single_applicant_features, clean_feature_names


class FeatureTests(unittest.TestCase):
    def test_clean_feature_names_are_unique_and_xgboost_safe(self):
        names = clean_feature_names(["A B", "A-B", "[bad]<name>", ""])
        self.assertEqual(names, ["A_B", "A_B_1", "bad_name", "feature"])

    def test_single_applicant_features_align_to_training_schema(self):
        row = pd.DataFrame(
            [
                {
                    "SK_ID_CURR": 1,
                    "DAYS_BIRTH": -40 * 365,
                    "DAYS_EMPLOYED": -5 * 365,
                    "DAYS_REGISTRATION": -4000,
                    "DAYS_ID_PUBLISH": -1200,
                    "DAYS_LAST_PHONE_CHANGE": -300,
                    "AMT_CREDIT": 500000.0,
                    "AMT_INCOME_TOTAL": 180000.0,
                    "AMT_ANNUITY": 24000.0,
                    "AMT_GOODS_PRICE": 450000.0,
                    "CNT_CHILDREN": 0,
                    "CNT_FAM_MEMBERS": 2.0,
                    "EXT_SOURCE_1": 0.4,
                    "EXT_SOURCE_2": 0.5,
                    "EXT_SOURCE_3": 0.6,
                    "FLAG_DOCUMENT_2": 0,
                    "FLAG_DOCUMENT_3": 1,
                    "FLAG_MOBIL": 1,
                    "FLAG_EMP_PHONE": 1,
                    "FLAG_WORK_PHONE": 0,
                    "FLAG_CONT_MOBILE": 1,
                    "FLAG_PHONE": 1,
                    "FLAG_EMAIL": 0,
                    "CODE_GENDER": "F",
                }
            ]
        )
        features = build_single_applicant_features(
            row,
            ["AMT_CREDIT", "CREDIT_INCOME_RATIO", "CODE_GENDER_F", "UNKNOWN_BINARY"],
            binary_columns=["CODE_GENDER_F", "UNKNOWN_BINARY"],
        )
        self.assertEqual(list(features.columns), ["AMT_CREDIT", "CREDIT_INCOME_RATIO", "CODE_GENDER_F", "UNKNOWN_BINARY"])
        self.assertAlmostEqual(
            float(features.loc[0, "CREDIT_INCOME_RATIO"]),
            500000.0 / 180000.0,
            places=5,
        )
        self.assertEqual(int(features.loc[0, "CODE_GENDER_F"]), 1)
        self.assertEqual(int(features.loc[0, "UNKNOWN_BINARY"]), 0)


if __name__ == "__main__":
    unittest.main()
