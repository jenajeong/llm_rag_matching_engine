import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from django.test import SimpleTestCase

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
            },
        }

        professor_info = ProfessorAggregator()._extract_professor_info(document, "project")

        self.assertEqual(professor_info["NM"], "김은영")
        self.assertEqual(professor_info["HG_NM"], "기계공학과")
        self.assertEqual(document["professor_info"]["NM"], "")

    def test_project_name_falls_back_to_original_project_data(self):
        projects = [
            {
                "SQ": "2136521",
                "PRJ_RSPR_EMP_NM": "송병근",
                "PRJ_RSPR_EMP_DEPT_NM": "기계공학과",
            }
        ]
        document = {"professor_info": {"SQ": "2136521.0", "NM": ""}}

        with TemporaryDirectory() as temp_dir:
            project_file = Path(temp_dir) / "project.json"
            project_file.write_text(json.dumps(projects, ensure_ascii=False), encoding="utf-8")
            with patch("search.engine.professor_aggregator.PROJECT_DATA_FILE", project_file):
                professor_info = ProfessorAggregator()._extract_professor_info(document, "project")

        self.assertEqual(professor_info["NM"], "송병근")
        self.assertEqual(professor_info["HG_NM"], "기계공학과")
