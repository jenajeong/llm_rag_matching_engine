import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
from django.test import SimpleTestCase

from indigo_pipeline.collection import database

from .engine import result_cache, service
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


class SearchResponsePrivacyTests(SimpleTestCase):
    PRIVATE_KEYS = {
        "BIRTH_DT",
        "HANDP_NO",
        "OFCE_TELNO",
        "GEN_GBN",
        "NAT_GBN",
        "EMP_NO",
        "SQ",
        "RECHER_REG_NO",
        "HOOF_GBN",
        "PRJ_RSPR_EMP_ID",
        "professor_id",
    }
    PRIVATE_VALUES = ("1900-01-01", "010-0000-0000", "032-000-0000", "TEST-EMP-NO", "TEST-REG-NO")

    def setUp(self):
        professor_info = {
            "SQ": "",
            "EMP_NO": "TEST-EMP-NO",
            "NM": "홍길동",
            "GEN_GBN": "M",
            "BIRTH_DT": "1900-01-01",
            "NAT_GBN": "KR",
            "RECHER_REG_NO": "TEST-REG-NO",
            "WKGD_NM": "교수",
            "COLG_NM": "공과대학",
            "HG_NM": "산업경영공학과",
            "HOOF_GBN": "재직",
            "HANDP_NO": "010-0000-0000",
            "OFCE_TELNO": "032-000-0000",
            "EMAIL": "test@example.com",
        }
        self.documents = {
            "patent": [
                {"no": "p1", "data_type": "patent", "title": "특허", "text": "특허 본문", "year": None,
                 "professor_info": professor_info, "metadata": {"kipris_register_status": "등록"}},
            ],
            "article": [
                {"no": "a1", "data_type": "article", "title": "논문", "text": "논문 본문", "year": 2025,
                 "professor_info": professor_info,
                 "metadata": {"THSS_PATICP_GBN": "제1저자", "JRNL_GBN": "SCIE"}},
            ],
            "project": [
                {"no": "j1", "data_type": "project", "title": "과제", "text": "과제 본문", "year": 2025,
                 "professor_info": professor_info,
                 "metadata": {"PRJ_RSPR_EMP_ID": "TEST-EMP-NO", "TOT_RND_AMT": 100000000}},
            ],
        }
        raw_results = {
            "query": "배터리",
            "high_level_keywords": ["배터리"],
            "low_level_keywords": ["배터리"],
            "merged_results": [
                {"doc_type": doc_type, "similarity": 0.9, "document": "설명",
                 "metadata": {"source_doc_id": documents[0]["no"], "name": "배터리"}}
                for doc_type, documents in self.documents.items()
            ],
        }

        temp_dir = TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.cache_dir = Path(temp_dir.name)
        for patcher in (
            patch.object(service, "OPENAI_API_KEY", "test"),
            patch.object(service, "HybridRetriever"),
            patch.object(
                ProfessorAggregator,
                "_load_original_documents",
                lambda _self, doc_type, _doc_id: self.documents[doc_type],
            ),
            patch.object(result_cache, "SEARCH_RESULT_CACHE_DIR", self.cache_dir),
        ):
            mocked = patcher.start()
            self.addCleanup(patcher.stop)
            if patcher.attribute == "HybridRetriever":
                mocked.return_value.retrieve.return_value = raw_results

    def _collect_keys(self, value):
        if isinstance(value, dict):
            keys = set(value)
            for child in value.values():
                keys |= self._collect_keys(child)
            return keys
        if isinstance(value, list):
            return set().union(*(self._collect_keys(child) for child in value)) if value else set()
        return set()

    def _assert_no_private_data(self, payload):
        self.assertEqual(self._collect_keys(payload) & self.PRIVATE_KEYS, set())
        serialized = json.dumps(payload, ensure_ascii=False)
        for value in self.PRIVATE_VALUES:
            self.assertNotIn(value, serialized)

    def test_response_and_saved_result_exclude_private_data(self):
        response = self.client.post(
            "/api/v1/search/recommend",
            data=json.dumps({"query": "배터리"}),
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 200)
        self._assert_no_private_data(response.json())

        saved_files = list(self.cache_dir.glob("search_*.json"))
        self.assertEqual(len(saved_files), 1)
        self._assert_no_private_data(json.loads(saved_files[0].read_text(encoding="utf-8")))

    def test_response_keeps_fields_used_by_page_and_report(self):
        result = service.recommend_professors({"query": "배터리"})

        professors = result["ahp_results"]["ranked_professors"]
        self.assertEqual(len(professors), 1)
        self.assertEqual(professors[0]["rank"], 1)
        self.assertEqual(
            professors[0]["professor_info"],
            {
                "NM": "홍길동",
                "COLG_NM": "공과대학",
                "HG_NM": "산업경영공학과",
                "WKGD_NM": "교수",
                "EMAIL": "test@example.com",
            },
        )
        self.assertGreater(professors[0]["total_score"], 0)
        for doc_type, documents in self.documents.items():
            public_document = professors[0]["documents"][doc_type][0]
            for field in ("no", "title", "text", "year"):
                self.assertEqual(public_document[field], documents[0][field])
            self.assertIn("score", professors[0]["document_scores"][doc_type][0])
