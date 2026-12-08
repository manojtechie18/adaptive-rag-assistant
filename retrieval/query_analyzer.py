"""Query analyzer: classify a question and choose a retrieval strategy.

Rule-based on purpose: it adds no delay and no RAM. Phase 9 measures its
accuracy on a labelled question set.
"""
import re
from typing import List, Optional

from core.models import QueryPlan, QueryType, RetrievalStrategy

_SCHEMA = re.compile(r"\b(columns?|fields?|schema|headers?)\b")
_COMPARE = re.compile(
    r"\b(compare|compared|comparison|versus|vs|difference between|growth|grow|grew|grown|change from)\b")
_AGG = re.compile(
    r"\b(total|sum|average|mean|avg|how many|count|number of|maximum|minimum|"
    r"highest|lowest|largest|smallest|overall|combined)\b")
_EXACT = re.compile(
    r"^(who|when|where|which|how much|how long|how old)\b|\b(mentioned|specified|exact|exactly)\b")
_LEAD = re.compile(
    r"^(explain|describe|list|summari[sz]e|outline|tell me about|what are)\s+(?:the\s+)?",
    re.IGNORECASE)
_WHAT_IS = re.compile(
    r"^(?:what is|what's|what are|what was)\s+(?:a |an |the )?(.+?)\??$")

TOP_K = {"semantic": 5, "hybrid": 6, "structured": 6, "multi": 4}


def split_subquestions(question: str) -> List[str]:
    """Split a multi-part question into separate questions."""
    parts = [p.strip() for p in re.split(r"\?\s*", question) if p.strip()]
    if len(parts) >= 2:
        return [p + "?" for p in parts]
    match = _LEAD.match(question.strip())
    if match:
        rest = question.strip()[match.end():].rstrip(" ?.")
        pieces = [p.strip() for p in re.split(
            r"\s+and\s+|;", rest) if p.strip()]
        if len(pieces) >= 2:
            return [f"{match.group(1)} {p}" for p in pieces]
    return [question.strip()]


def _is_exact(low: str, original: str) -> bool:
    if re.search(r"\d", low) or '"' in original:
        return True
    if _EXACT.search(low):
        return True
    match = _WHAT_IS.match(low.strip())
    # "what is <detailed phrase>"
    return bool(match and len(match.group(1).split()) > 3)


def analyze_query(question: str, document_ids: Optional[List[str]] = None) -> QueryPlan:
    original = question.strip()
    low = original.lower()
    ids = list(document_ids or [])
    subs = split_subquestions(original)

    def make(qtype, strategy, k, reason, content_types=None) -> QueryPlan:
        return QueryPlan(question=original, query_type=qtype, strategy=strategy, top_k=k,
                         reason=reason, document_ids=ids, content_types=content_types or [])

    if _SCHEMA.search(low):
        return make(QueryType.CONCEPTUAL, RetrievalStrategy.SEMANTIC, TOP_K["semantic"],
                    "question about table structure: metadata filter content_type=schema",
                    ["schema"])
    if _COMPARE.search(low):
        return make(QueryType.COMPARISON, RetrievalStrategy.STRUCTURED, TOP_K["structured"],
                    "comparison words found: try pandas on a matching table first")
    if _AGG.search(low):
        return make(QueryType.NUMERICAL, RetrievalStrategy.STRUCTURED, TOP_K["structured"],
                    "calculation words found: try pandas on a matching table first")
    if len(subs) >= 2:
        return make(QueryType.MULTI_SECTION, RetrievalStrategy.MULTI_QUERY, TOP_K["multi"],
                    "several parts, one search each: " + " | ".join(subs))
    if _is_exact(low, original):
        return make(QueryType.EXACT_LOOKUP, RetrievalStrategy.HYBRID, TOP_K["hybrid"],
                    "specific fact wanted (digits, who/when/which, or a detailed phrase): "
                    "keyword + semantic")
    return make(QueryType.CONCEPTUAL, RetrievalStrategy.SEMANTIC, TOP_K["semantic"],
                "general concept question: semantic search")
