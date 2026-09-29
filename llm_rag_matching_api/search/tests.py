import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
from django.test import SimpleTestCase

from indigo_pipeline.collection import database

from .engine.professor_aggregator import ProfessorAggregator, _load_project_professor_details


class ProfessorAggregatorTests(SimpleTestCase):
    def tearDown(self):
        _load_project_professor_details.cache_clear()

    def test_project_name_is_read_from_filtered_document_metadata(self):
        document = {
            "professor_info": {"SQ": "8552", "NM": ""},
            "metadata": {
                "PRJ_RSPR_EMP_NM": "김은영",
                "PRJ_RSPR_EMP_DEPT_NM": "기계공학과",
                "PRJ_RSPR_EMP_ID": "20100001",
                "PRJ_RSPR_EMP_EMAIL": "kimeunyoung@inu.ac.kr",
            },
        }

        professor_info = ProfessorAggregator()._extract_professor_info(document, "project")

        self.assertEqual(professor_info["NM"], "김은영")
        self.assertEqual(professor_info["HG_NM"], "기계공학과")
        self.assertEqual(professor_info["EMP_NO"], "20100001")
        self.assertEqual(professor_info["EMAIL"], "kimeunyoung@inu.ac.kr")
        self.assertEqual(professor_info["SQ"], "")
        self.assertEqual(document["professor_info"]["NM"], "")

    def test_project_name_falls_back_to_original_project_data(self):
        projects = [
            {
                "SQ": "2136521",
                "PRJ_RSPR_EMP_NM": "송병근",
                "PRJ_RSPR_EMP_DEPT_NM": "기계공학과",
                "PRJ_RSPR_EMP_ID": "20100075",
                "PRJ_RSPR_EMP_EMAIL": "bksong@inu.ac.kr",
            },
            {
                "SQ": "123",
                "professor_info": {
                    "SQ": "456",
                    "EMP_NO": "999",
                    "NM": "기존 교수",
                    "COLG_NM": "공과대학",
                    "HG_NM": "기계공학과",
                    "WKGD_NM": "교수",
                    "EMAIL": "existing@inu.ac.kr",
                },
            },
        ]
        document = {"professor_info": {"SQ": "2136521.0", "NM": ""}}

        with TemporaryDirectory() as temp_dir:
            project_file = Path(temp_dir) / "project.json"
            project_file.write_text(json.dumps(projects, ensure_ascii=False), encoding="utf-8")
            with patch("search.engine.professor_aggregator.PROJECT_DATA_FILE", project_file):
                professor_info = ProfessorAggregator()._extract_professor_info(document, "project")

        self.assertEqual(professor_info["NM"], "송병근")
        self.assertEqual(professor_info["COLG_NM"], "공과대학")
        self.assertEqual(professor_info["HG_NM"], "기계공학과")
        self.assertEqual(professor_info["EMP_NO"], "20100075")
        self.assertEqual(professor_info["EMAIL"], "bksong@inu.ac.kr")
        self.assertEqual(professor_info["SQ"], "")

    def test_project_join_uses_employee_sq_instead_of_project_sq(self):
        project_data = pd.DataFrame(
            [{"SQ": "project-sq", "PRJ_RSPR_EMP_ID": "20100075", "PRJ_NM": "test"}]
        )
        employee_data = pd.DataFrame(
            [
                {
                    "SQ": "employee-sq",
                    "EMP_NO": "20100075",
                    "NM": "송병근",
                    "COLG_NM": "공과대학",
                    "HG_NM": "기계공학과",
                    "WKGD_NM": "교수",
                    "EMAIL": "bksong@inu.ac.kr",
                }
            ]
        )

        def get_dataframe(category, _connection):
            return project_data if category == database.CAT_PROJECT else employee_data

        with patch.object(database, "get_api_dataframe", side_effect=get_dataframe):
            result = database.get_project_with_professor_info(object())

        self.assertEqual(result[0]["project_data"]["SQ"], "project-sq")
        self.assertEqual(result[0]["professor_info"]["SQ"], "employee-sq")
