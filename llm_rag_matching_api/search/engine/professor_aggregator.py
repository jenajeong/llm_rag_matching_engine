import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

from .settings import (
    DATA_TRAIN_ARTICLE_FILE,
    DATA_TRAIN_PATENT_FILE,
    DATA_TRAIN_PROJECT_FILE,
    PROJECT_DATA_FILE,
)


def _normalize_id(raw_id: Any) -> str:
    if raw_id is None:
        return ""

    value = str(raw_id).strip()
    if not value:
        return ""

    try:
        number = float(value)
    except (TypeError, ValueError):
        return value

    return str(int(number)) if number == int(number) else value


@lru_cache(maxsize=1)
def _load_project_professor_details(file_path: str) -> Dict[str, Dict[str, str]]:
    path = Path(file_path)
    if not path.exists():
        return {}

    try:
        with open(path, "r", encoding="utf-8") as file:
            projects = json.load(file)
    except (OSError, json.JSONDecodeError):
        return {}

    profiles_by_name: Dict[str, Dict[str, str]] = {}
    colleges_by_department: Dict[str, set[str]] = defaultdict(set)
    for project in projects:
        professor_info = project.get("professor_info") or {}
        name = str(professor_info.get("NM") or "").strip()
        if name:
            profile = profiles_by_name.setdefault(name, {})
            for key in ("SQ", "EMP_NO", "NM", "COLG_NM", "HG_NM", "WKGD_NM", "EMAIL"):
                value = str(professor_info.get(key) or "").strip()
                if value:
                    profile.setdefault(key, value)

        department = str(professor_info.get("HG_NM") or "").strip()
        college = str(professor_info.get("COLG_NM") or "").strip()
        if department and college:
            colleges_by_department[department].add(college)

    details: Dict[str, Dict[str, str]] = {}
    for project in projects:
        professor_id = _normalize_id(project.get("SQ") or project.get("sq"))
        name = str(project.get("PRJ_RSPR_EMP_NM") or project.get("prj_rspr_emp_nm") or "").strip()
        department = str(
            project.get("PRJ_RSPR_EMP_DEPT_NM") or project.get("prj_rspr_emp_dept_nm") or ""
        ).strip()
        employee_id = str(project.get("PRJ_RSPR_EMP_ID") or project.get("prj_rspr_emp_id") or "").strip()
        email = str(project.get("PRJ_RSPR_EMP_EMAIL") or project.get("prj_rspr_emp_email") or "").strip()
        if not professor_id or not (name or department or employee_id or email):
            continue

        professor_details = details.setdefault(professor_id, {})
        for key, value in profiles_by_name.get(name, {}).items():
            professor_details.setdefault(key, value)
        if name:
            professor_details.setdefault("NM", name)
        if department:
            professor_details.setdefault("HG_NM", department)
            colleges = colleges_by_department.get(department, set())
            if len(colleges) == 1:
                professor_details.setdefault("COLG_NM", next(iter(colleges)))
        if employee_id:
            professor_details.setdefault("EMP_NO", employee_id)
        if email:
            professor_details.setdefault("EMAIL", email)
    return details


class ProfessorAggregator:
    def __init__(self):
        self._data_cache = {
            "patent": None,
            "article": None,
            "project": None,
        }
        self._index_cache = {
            "patent": None,
            "article": None,
            "project": None,
        }

    def aggregate_by_professor(self, rag_results: Dict[str, Any], doc_types: list[str] | None = None) -> Dict[str, Dict[str, Any]]:
        if doc_types is None:
            doc_types = ["patent", "article", "project"]

        professor_data = defaultdict(
            lambda: {
                "professor_info": None,
                "documents": {"patent": [], "article": [], "project": []},
            }
        )

        for document in rag_results.get("retrieved_docs", []):
            doc_no = str(document.get("no", ""))
            doc_type = document.get("data_type", "")
            if not doc_no or doc_type not in doc_types:
                continue

            original_documents = self._load_original_documents(doc_type, doc_no)
            for original_doc in original_documents:
                professor_info = self._extract_professor_info(original_doc, doc_type)
                if not professor_info:
                    continue

                raw_id = professor_info.get("SQ") or professor_info.get("EMP_NO")
                professor_id = self._normalize_professor_id(raw_id)
                if not professor_id:
                    continue

                professor_data[professor_id]["professor_info"] = self._choose_professor_info(
                    professor_data[professor_id]["professor_info"],
                    professor_info,
                )

                professor_data[professor_id]["documents"][doc_type].append(original_doc)

        return self._merge_same_professor(dict(professor_data))

    def _normalize_professor_id(self, raw_id: Any) -> str:
        return _normalize_id(raw_id)

    def _merge_same_professor(self, professor_data: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        if not professor_data:
            return professor_data

        parent: Dict[str, str] = {}

        def find(item: str) -> str:
            if item not in parent:
                parent[item] = item
            if parent[item] != item:
                parent[item] = find(parent[item])
            return parent[item]

        def union(left: str, right: str) -> None:
            left_root, right_root = find(left), find(right)
            if left_root != right_root:
                parent[max(left_root, right_root)] = min(left_root, right_root)

        for professor_id, data in professor_data.items():
            info = data.get("professor_info") or {}
            sq = self._normalize_professor_id(info.get("SQ"))
            emp_no = self._normalize_professor_id(info.get("EMP_NO"))

            find(professor_id)
            if sq:
                find(sq)
                union(professor_id, sq)
            if emp_no:
                find(emp_no)
                union(professor_id, emp_no)

        merged = defaultdict(
            lambda: {
                "professor_info": None,
                "documents": {"patent": [], "article": [], "project": []},
            }
        )

        for professor_id, data in professor_data.items():
            canonical = find(professor_id)
            merged[canonical]["professor_info"] = self._choose_professor_info(
                merged[canonical]["professor_info"],
                data["professor_info"],
            )
            for doc_type in ("patent", "article", "project"):
                merged[canonical]["documents"][doc_type].extend(data["documents"].get(doc_type, []))

        return dict(merged)

    def _choose_professor_info(self, current: Optional[Dict[str, Any]], candidate: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not current:
            return candidate
        if not candidate:
            return current
        return candidate if self._professor_info_score(candidate) > self._professor_info_score(current) else current

    def _professor_info_score(self, professor_info: Dict[str, Any]) -> int:
        keys = ("NM", "name", "EMP_NO", "SQ", "EMAIL", "COLG_NM", "HG_NM", "WKGD_NM", "RECHER_REG_NO")
        return sum(1 for key in keys if str(professor_info.get(key) or "").strip())

    def _extract_professor_info(self, document: Dict[str, Any], doc_type: str = "") -> Optional[Dict[str, Any]]:
        professor_info = document.get("professor_info")
        if not professor_info:
            return None
        if not (professor_info.get("SQ") or professor_info.get("EMP_NO")):
            return None
        display_keys = ("NM", "COLG_NM", "HG_NM", "WKGD_NM", "EMAIL")
        if doc_type == "project" and any(
            not str(professor_info.get(key) or "").strip() for key in display_keys
        ):
            professor_info = self._enrich_project_professor_info(document, professor_info)
        return professor_info

    def _enrich_project_professor_info(
        self,
        document: Dict[str, Any],
        professor_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        metadata = document.get("metadata") or {}
        name = str(
            document.get("PRJ_RSPR_EMP_NM")
            or document.get("prj_rspr_emp_nm")
            or metadata.get("PRJ_RSPR_EMP_NM")
            or metadata.get("prj_rspr_emp_nm")
            or ""
        ).strip()
        department = str(
            document.get("PRJ_RSPR_EMP_DEPT_NM")
            or document.get("prj_rspr_emp_dept_nm")
            or metadata.get("PRJ_RSPR_EMP_DEPT_NM")
            or metadata.get("prj_rspr_emp_dept_nm")
            or ""
        ).strip()
        employee_id = str(
            document.get("PRJ_RSPR_EMP_ID")
            or document.get("prj_rspr_emp_id")
            or metadata.get("PRJ_RSPR_EMP_ID")
            or metadata.get("prj_rspr_emp_id")
            or ""
        ).strip()
        email = str(
            document.get("PRJ_RSPR_EMP_EMAIL")
            or document.get("prj_rspr_emp_email")
            or metadata.get("PRJ_RSPR_EMP_EMAIL")
            or metadata.get("prj_rspr_emp_email")
            or ""
        ).strip()

        project_details: Dict[str, str] = {}
        if not name or not department or not employee_id or not email:
            professor_id = self._normalize_professor_id(professor_info.get("SQ"))
            project_details = _load_project_professor_details(str(PROJECT_DATA_FILE)).get(professor_id, {})
            name = name or project_details.get("NM", "")
            department = department or project_details.get("HG_NM", "")
            employee_id = employee_id or project_details.get("EMP_NO", "")
            email = email or project_details.get("EMAIL", "")

        if not (name or department or employee_id or email or project_details):
            return professor_info

        enriched_info = dict(professor_info)
        fallback_values = {
            **project_details,
            "NM": name,
            "HG_NM": department,
            "EMP_NO": employee_id,
            "EMAIL": email,
        }
        for key, value in fallback_values.items():
            if value and not str(enriched_info.get(key) or "").strip():
                enriched_info[key] = value

        had_only_project_sq = not any(
            str(professor_info.get(key) or "").strip()
            for key in ("EMP_NO", "NM", "COLG_NM", "HG_NM", "WKGD_NM", "EMAIL")
        )
        if had_only_project_sq and employee_id and not project_details.get("SQ"):
            enriched_info["SQ"] = ""
        return enriched_info

    def _split_document_ids(self, raw_doc_id: str) -> list[str]:
        return [part.strip() for part in str(raw_doc_id).split(",") if part.strip()]

    def _load_original_documents(self, doc_type: str, raw_doc_id: str) -> list[Dict[str, Any]]:
        file_paths = {
            "patent": DATA_TRAIN_PATENT_FILE,
            "article": DATA_TRAIN_ARTICLE_FILE,
            "project": DATA_TRAIN_PROJECT_FILE,
        }

        file_path = Path(file_paths.get(doc_type, ""))
        if not file_path.exists():
            return []

        if self._data_cache[doc_type] is None:
            with open(file_path, "r", encoding="utf-8") as file:
                self._data_cache[doc_type] = json.load(file)
            self._index_cache[doc_type] = {
                str(item.get("no")): item
                for item in self._data_cache[doc_type]
                if item.get("no") is not None
            }

        index = self._index_cache[doc_type] or {}
        resolved_documents = []
        seen_doc_ids = set()

        for doc_id in self._split_document_ids(raw_doc_id):
            if doc_id in seen_doc_ids:
                continue
            seen_doc_ids.add(doc_id)
            document = index.get(doc_id)
            if document:
                resolved_documents.append(document)

        return resolved_documents
