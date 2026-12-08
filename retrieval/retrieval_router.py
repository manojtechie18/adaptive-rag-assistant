"""Retrieval router: runs the strategy chosen by the query analyzer."""
import re
from typing import Dict, List, Optional, Tuple

import config
from core.logging_setup import get_logger
from core.models import (
    QueryPlan, QueryType, RetrievalStrategy, RetrievedContext, RetrievedItem,
)

from retrieval.keyword_search import keyword_search, query_terms
from retrieval.query_analyzer import analyze_query, split_subquestions
from retrieval.semantic_search import semantic_search
from retrieval.structured_search import run_structured
from storage import document_repository as repo

logger = get_logger(__name__)
RRF_K = 60                  # standard Reciprocal Rank Fusion constant
CANDIDATES = 10             # how many results each search contributes
MAX_MULTI_ITEMS = 8


def _rrf(result_lists: List[List[RetrievedItem]]) -> List[RetrievedItem]:
    """Reciprocal Rank Fusion: a chunk ranked high in several lists wins."""
    scores: Dict[str, float] = {}
    first_seen: Dict[str, RetrievedItem] = {}
    for items in result_lists:
        for rank, item in enumerate(items, start=1):
            cid = item.chunk.chunk_id
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (RRF_K + rank)
            first_seen.setdefault(cid, item)
    ordered = sorted(scores, key=scores.get, reverse=True)
    return [RetrievedItem(first_seen[c].chunk, scores[c], "hybrid") for c in ordered]


def _hybrid(user_id: int, query: str, k: int, document_ids) -> Tuple[List[RetrievedItem], float, int]:
    semantic = semantic_search(user_id, query, CANDIDATES, document_ids)
    keyword = keyword_search(user_id, query, CANDIDATES, document_ids)
    best = semantic[0].score if semantic else 0.0
    return _rrf([semantic, keyword])[:k], best, len(keyword)


def _multi(user_id: int, plan: QueryPlan, document_ids) -> Tuple[List[RetrievedItem], float, int]:
    lists, best, keyword_total = [], 0.0, 0
    for sub in split_subquestions(plan.question):
        items, sem_best, kw_hits = _hybrid(
            user_id, sub, plan.top_k, document_ids)
        lists.append(items)
        best, keyword_total = max(best, sem_best), keyword_total + kw_hits
    merged, seen = [], set()
    for rank in range(max((len(lst) for lst in lists), default=0)):
        for lst in lists:                       # take turns, so every part gets coverage
            if rank < len(lst) and lst[rank].chunk.chunk_id not in seen:
                seen.add(lst[rank].chunk.chunk_id)
                merged.append(lst[rank])
    return merged[:MAX_MULTI_ITEMS], best, keyword_total


def _expand_parents(user_id: int, items: List[RetrievedItem]) -> List[RetrievedItem]:
    """Replace matched child chunks with their larger parent chunk."""
    parent_ids = list({i.chunk.parent_id for i in items if i.chunk.parent_id})
    if not parent_ids:
        return items
    parents = repo.load_chunks(user_id, parent_ids)
    out, seen = [], set()
    for item in items:
        pid = item.chunk.parent_id
        if pid and pid in parents:
            if pid not in seen:
                seen.add(pid)
                out.append(RetrievedItem(
                    parents[pid], item.score, item.method + "+parent"))
        else:
            out.append(item)
    return out


def _terms_matched(question: str, text: str) -> int:
    words = set(re.findall(r"[a-z0-9]+", text.lower()))
    return sum(1 for term in query_terms(question) if term in words)


def retrieve(user_id: int, question: str,
             document_ids: Optional[List[str]] = None) -> Tuple[QueryPlan, RetrievedContext]:
    """Analyze the question, search with the chosen strategy, return the evidence."""
    plan = analyze_query(question, document_ids)
    context = RetrievedContext(strategy_used=plan.strategy)

    if plan.strategy == RetrievalStrategy.STRUCTURED:
        found = run_structured(
            user_id, plan, plan.query_type == QueryType.COMPARISON)
        if found:
            context.structured_result, context.items = found
            return plan, context
        plan.strategy = RetrievalStrategy.HYBRID
        plan.reason += "; no matching table, so falling back to hybrid text search"
        context.strategy_used = plan.strategy

    ids = plan.document_ids or None
    if plan.strategy == RetrievalStrategy.SEMANTIC:
        items = semantic_search(user_id, plan.question,
                                plan.top_k, ids, plan.content_types or None)
        best, keyword_hits = (items[0].score if items else 0.0), 0
    elif plan.strategy == RetrievalStrategy.MULTI_QUERY:
        items, best, keyword_hits = _multi(user_id, plan, ids)
    else:
        items, best, keyword_hits = _hybrid(
            user_id, plan.question, plan.top_k, ids)

    if best < config.RELEVANCE_FLOOR:
        # Weak semantic match: a single shared word is not enough evidence.
        need = min(2, len(query_terms(plan.question)))
        kept = [i for i in items if _terms_matched(
            plan.question, i.chunk.text) >= need]
        if len(kept) < len(items):
            plan.reason += (f"; best similarity {best:.2f} is below {config.RELEVANCE_FLOOR}, "
                            f"so only chunks matching {need}+ query words were kept")
            items = kept

    context.items = _expand_parents(user_id, items)
    logger.info("Retrieved %d item(s) with %s", len(
        context.items), plan.strategy.value)
    return plan, context


def hybrid_search(user_id: int, query: str, k: int = 6, document_ids=None) -> List[RetrievedItem]:
    """Public hybrid search (semantic + keyword fused with RRF), used by evaluation."""
    return _hybrid(user_id, query, k, document_ids)[0]
