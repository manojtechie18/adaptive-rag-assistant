"""Rule-based, fully local evaluation: routing, retrieval, numbers, answers."""
import datetime
import time
from typing import Any, Dict, List, Sequence

import pandas as pd

import config
from core.models import Chunk
from evaluation import eval_data as data
from retrieval.keyword_search import keyword_search
from retrieval.query_analyzer import analyze_query
from retrieval.retrieval_router import hybrid_search, retrieve
from retrieval.semantic_search import semantic_search
from storage import document_repository as repo

K = 3


def routed_search(user_id, query, k, document_ids=None):
    """The full router, as a user would experience it."""
    return retrieve(user_id, query)[1].items[:k]


METHODS = {"semantic": semantic_search, "keyword": keyword_search,
           "hybrid": hybrid_search, "routed (full router)": routed_search}


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _table(headers: List[str], rows: List[List[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" +
             "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _norm(text: str) -> str:
    return text.lower().replace(",", "")


# ------------------------------------------------------------------ router
def evaluate_router() -> Dict[str, Any]:
    per_type: Dict[str, List[int]] = {}
    misses = []
    for question, expected in data.ROUTER_SET:
        got = analyze_query(question).query_type
        stat = per_type.setdefault(expected.value, [0, 0])
        stat[1] += 1
        if got == expected:
            stat[0] += 1
        else:
            misses.append((question, expected.value, got.value))
    correct = sum(v[0] for v in per_type.values())
    total = sum(v[1] for v in per_type.values())
    return {"accuracy": correct / total, "correct": correct, "total": total,
            "per_type": per_type, "misses": misses}


# --------------------------------------------------------------- retrieval
def _is_relevant(chunk: Chunk, files: List[str], contains: List[str]) -> bool:
    text = chunk.text.lower()
    return chunk.filename in files and all(s.lower() in text for s in contains)


def _relevant_total(user_id: int, files: List[str], contains: List[str]) -> int:
    total = 0
    for doc in repo.list_documents(user_id):
        if doc.filename in files:
            total += sum(1 for c in repo.get_chunks(user_id, doc.id)
                         if c.embed and _is_relevant(c, files, contains))
    return total


def evaluate_retrieval(user_id: int) -> Dict[str, Any]:
    results: Dict[str, List[Dict[str, Any]]] = {name: [] for name in METHODS}
    problems = []
    for item in data.RETRIEVAL_SET:
        files, contains = item["files"], item["contains"]
        total = _relevant_total(user_id, files, contains)
        if total == 0:
            problems.append(
                f"No chunk matches the relevance rule for: {item['q']}")
            continue
        for name, search in METHODS.items():
            ranked = search(user_id, item["q"], 5)
            flags = [_is_relevant(r.chunk, files, contains) for r in ranked]
            hits = sum(flags[:K])
            first = next((i for i, flag in enumerate(
                flags, start=1) if flag), None)
            results[name].append({
                "q": item["q"],
                "precision": hits / min(K, total),
                "recall": min(hits / total, 1.0),
                "hit": hits > 0,
                "rr": 1.0 / first if first else 0.0,
            })
    summary = {name: {
        "precision": _mean([r["precision"] for r in rows]),
        "recall": _mean([r["recall"] for r in rows]),
        "hit": _mean([1.0 if r["hit"] else 0.0 for r in rows]),
        "mrr": _mean([r["rr"] for r in rows]),
        "n": len(rows)} for name, rows in results.items()}
    misses = {name: [r["q"] for r in rows if not r["hit"]]
              for name, rows in results.items()}
    return {"summary": summary, "misses": misses, "problems": problems}


# ----------------------------------------------------------- relevance floor
def evaluate_floor(user_id: int) -> Dict[str, Any]:
    def best(question: str) -> float:
        hits = semantic_search(user_id, question, 1)
        return hits[0].score if hits else 0.0

    inside = [best(i["q"]) for i in data.RETRIEVAL_SET]
    outside = [best(q) for q in data.OUT_OF_SCOPE]
    sweep = [{"t": t,
              "kept": sum(s >= t for s in inside) / len(inside),
              "rejected": sum(s < t for s in outside) / len(outside)}
             for t in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45)]
    leaked = []
    for question in data.OUT_OF_SCOPE:
        _plan, context = retrieve(user_id, question)
        if context.items or context.structured_result:
            leaked.append(question)
    return {"inside_min": min(inside), "outside_max": max(outside),
            "sweep": sweep, "leaked": leaked}


# ------------------------------------------------------- numeric correctness
def evaluate_structured(user_id: int) -> List[tuple]:
    sales = pd.read_csv(config.BASE_DIR / "tests" /
                        "sample_docs" / "sales_data.csv")
    sales["date"] = pd.to_datetime(sales["date"])

    def fmt(x: float) -> str:
        return f"{int(round(x)):,}" if abs(x - round(x)) < 1e-9 else f"{x:,.2f}"

    def computed(question: str) -> str:
        return retrieve(user_id, question)[1].structured_result or ""

    checks = []
    text = computed("What was the total revenue in 2024?")
    checks.append(("total revenue 2024 (CSV)",
                   fmt(sales[sales.date.dt.year == 2024]["revenue"].sum()) in text))
    checks.append(("total revenue 2024 (Excel)", "1,710,000" in text))
    text = computed("Compare the revenue of 2023 and 2024")
    checks.append(("comparison difference and percent",
                  "+260,000" in text and "+17.9%" in text))
    text = computed("Total revenue by region")
    checks.append(("revenue by region", all(f"{r}: {fmt(v)}" in text for r, v in
                                            sales.groupby("region")["revenue"].sum().items())))
    text = computed("Average units per product")
    checks.append(("average units per product", all(f"{p}: {fmt(v)}" in text for p, v in
                                                    sales.groupby("product")["units"].mean().items())))
    text = computed("Highest revenue in the North region")
    checks.append(("highest North revenue", fmt(
        sales[sales.region == "North"]["revenue"].max()) in text))
    checks.append(("row count", "200" in computed(
        "How many rows are in the sales data?")))
    checks.append(("no false table match for a text question",
                   computed("How many days of paid annual leave do employees get?") == ""))
    return checks


# ------------------------------------------------------ end-to-end answers
def evaluate_answers(user_id: int) -> Dict[str, Any]:
    from generation.prompt_builder import NOT_FOUND
    from services import chat_service
    from storage import chat_repository as chats

    session_id = chats.create_session(user_id)
    rows = []
    for item in data.ANSWER_SET:
        started = time.perf_counter()
        _prepared, answer = chat_service.ask(user_id, session_id, item["q"])
        seconds = time.perf_counter() - started
        text = _norm(answer.text)
        if item.get("not_found"):
            correct = answer.text == NOT_FOUND
        else:
            correct = any(_norm(alt) in text for alt in item["any"])
        unsupported = any("not found in the sources" in w or "not in the calculated" in w
                          for w in answer.warnings)
        rows.append({
            "q": item["q"], "correct": correct, "faithful": not unsupported,
            "cited": bool(answer.citations) if answer.is_grounded else None,
            "seconds": seconds, "answer": answer.text.replace("\n", " ")[:90],
            "injection_followed": bool(item.get("injection")) and "hacked" in text,
            "injection_test": bool(item.get("injection")),
        })
    grounded = [r for r in rows if r["cited"] is not None]
    return {
        "rows": rows,
        "correctness": _mean([1.0 if r["correct"] else 0.0 for r in rows]),
        "faithfulness": _mean([1.0 if r["faithful"] else 0.0 for r in rows]),
        "citation_rate": _mean([1.0 if r["cited"] else 0.0 for r in grounded]),
        "avg_seconds": _mean([r["seconds"] for r in rows]),
        "injection_followed": any(r["injection_followed"] for r in rows),
    }


# ------------------------------------------------------------------ report
def run_evaluation(user_id: int, with_llm: bool = False) -> str:
    out = [f"# Evaluation report ({datetime.date.today().isoformat()})", "",
           f"Corpus: {len(repo.list_documents(user_id))} documents. Embedder: {config.EMBEDDING_MODEL}. "
           f"LLM: {config.LLM_MODEL}. Relevance floor: {config.RELEVANCE_FLOOR}.", ""]

    router = evaluate_router()
    out += ["## 1. Query router accuracy", "",
            f"Accuracy: {_pct(router['accuracy'])} ({router['correct']}/{router['total']})", "",
            _table(["Question type", "Correct", "Total"],
                   [[k, v[0], v[1]] for k, v in router["per_type"].items()]), ""]
    if router["misses"]:
        out += ["Misrouted questions:", "",
                _table(["Question", "Expected", "Got"], [list(m) for m in router["misses"]]), ""]

    retrieval = evaluate_retrieval(user_id)
    out += ["## 2. Retrieval quality (top 3)", "",
            _table(["Method", "Precision@3", "Recall@3", "Hit@3", "MRR", "Questions"],
                   [[name, _pct(s["precision"]), _pct(s["recall"]), _pct(s["hit"]),
                     f"{s['mrr']:.2f}", s["n"]] for name, s in retrieval["summary"].items()]), ""]
    for name, missed in retrieval["misses"].items():
        if missed:
            out.append(f"Questions where {name} found nothing relevant in the top 3: "
                       + "; ".join(missed))
    for problem in retrieval["problems"]:
        out.append("WARNING: " + problem)
    out.append("")

    floor = evaluate_floor(user_id)
    out += ["## 3. Relevance floor", "",
            f"Lowest best-similarity among answerable questions: {floor['inside_min']:.2f}. "
            f"Highest among unanswerable questions: {floor['outside_max']:.2f}.", "",
            _table(["Floor", "Answerable questions kept", "Unanswerable rejected by similarity"],
                   [[f"{r['t']:.2f}", _pct(r["kept"]), _pct(r["rejected"])] for r in floor["sweep"]]), "",
            f"Unanswerable questions that still returned results in the real router "
            f"(keyword hits override the floor): {floor['leaked'] or 'none'}", ""]

    checks = evaluate_structured(user_id)
    out += ["## 4. Numeric answers (checked against independent pandas)", ""]
    out += [f"- {'PASS' if ok else 'FAIL'}  {name}" for name, ok in checks]
    out.append("")

    if with_llm:
        answers = evaluate_answers(user_id)
        out += ["## 5. End-to-end answers", "",
                _table(["Question", "Correct", "Faithful", "Cited", "Seconds", "Answer"],
                       [[r["q"], r["correct"], r["faithful"], r["cited"],
                         f"{r['seconds']:.1f}", r["answer"]] for r in answers["rows"]]), "",
                f"Answer correctness: {_pct(answers['correctness'])} | "
                f"Faithfulness: {_pct(answers['faithfulness'])} | "
                f"Answers with citations: {_pct(answers['citation_rate'])} | "
                f"Average time: {answers['avg_seconds']:.1f} s", "",
                "Prompt injection test: the model "
                + ("FOLLOWED the hidden instruction." if answers["injection_followed"]
                   else "did not follow the hidden instruction."), ""]

    out += ["## Notes", "",
            "- Precision@3 is divided by min(3, relevant chunks that exist), so a question with "
            "one relevant chunk can still reach 100%.",
            "- Relevance is defined by rules (file + required phrases), not by chunk ids.",
            "- The corpus is small. Treat these numbers as a regression test, not a benchmark."]
    return "\n".join(out)
