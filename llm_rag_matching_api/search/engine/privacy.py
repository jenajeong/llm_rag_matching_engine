"""
검색 응답에 내보낼 항목을 고르는 모듈

수집 데이터의 professor_info에는 생년월일, 휴대전화 번호, 사번 같은 개인정보가 들어 있다.
검색 응답과 검색 결과 저장 파일에는 화면과 보고서에 필요한 항목만 남긴다.
"제외할 항목"이 아니라 "내보낼 항목"을 적어 두어, 수집 항목이 늘어도 자동으로 노출되지 않게 한다.
"""

from typing import Any, Dict, List, Optional


DOC_TYPES = ("patent", "article", "project")

# 이름, 단과대학, 학과, 근무 부서, 이메일
PUBLIC_PROFESSOR_FIELDS = ("NM", "COLG_NM", "HG_NM", "WKGD_NM", "EMAIL")
PUBLIC_DOCUMENT_FIELDS = ("no", "data_type", "title", "text", "year")
PUBLIC_DOCUMENT_SCORE_FIELDS = ("no", "title", "score")


def _pick(source: Optional[Dict[str, Any]], fields: tuple[str, ...]) -> Dict[str, Any]:
    source = source or {}
    return {field: source[field] for field in fields if field in source}


def _pick_by_doc_type(
    documents_by_type: Optional[Dict[str, List[Dict[str, Any]]]],
    fields: tuple[str, ...],
) -> Dict[str, List[Dict[str, Any]]]:
    documents_by_type = documents_by_type or {}
    return {
        doc_type: [_pick(document, fields) for document in documents_by_type.get(doc_type) or []]
        for doc_type in DOC_TYPES
    }


def to_public_professors(ranked_professors: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    순위가 매겨진 교수 목록에서 공개해도 되는 항목만 골라 새 목록을 만든다.

    professor_id는 SQ가 없으면 사번(EMP_NO)이 들어가므로 내보내지 않는다.
    """
    return [
        {
            "rank": professor.get("rank"),
            "professor_info": _pick(professor.get("professor_info"), PUBLIC_PROFESSOR_FIELDS),
            "total_score": professor.get("total_score"),
            "scores_by_type": professor.get("scores_by_type", {}),
            "documents": _pick_by_doc_type(professor.get("documents"), PUBLIC_DOCUMENT_FIELDS),
            "document_scores": _pick_by_doc_type(
                professor.get("document_scores"), PUBLIC_DOCUMENT_SCORE_FIELDS
            ),
        }
        for professor in ranked_professors
    ]
