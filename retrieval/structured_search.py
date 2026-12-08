"""Structured retrieval: numeric questions are computed by pandas, never by the LLM.

The question is parsed by fixed rules (operation, measure column, group-by,
filters, years). Every column and value is checked against the real table,
so nothing can be invented.
"""
import calendar
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

import config
from core.logging_setup import get_logger
from core.models import ContentType, QueryPlan, RetrievedItem
from preprocessing.text_cleaner import read_text_file
from storage import document_repository as repo

logger = get_logger(__name__)
MAX_SOURCES = 3
MAX_GROUP_LINES = 20

_OPS = [   # first match wins; the default is "sum"
    ("count", r"\bhow many\b|\bcount\b|\bnumber of\b"),
    ("mean", r"\baverage\b|\bmean\b|\bavg\b"),
    ("max", r"\bhighest\b|\bmaximum\b|\bmax\b|\blargest\b|\bbiggest\b"),
    ("min", r"\blowest\b|\bminimum\b|\bmin\b|\bsmallest\b"),
    ("sum", r"\btotal\b|\bsum\b|\boverall\b|\bcombined\b"),
]
_OP_LABEL = {"sum": "Total", "mean": "Average",
             "count": "Count", "max": "Highest", "min": "Lowest"}
_MONTHS = {n.lower(): i for i, n in enumerate(
    calendar.month_name) if n and n != "May"}
_YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")
_GROUP_CUE = re.compile(r"\b(?:by|per|each|across)\s+(?:the\s+)?([a-z_]+)")
_cache: Dict[str, Any] = {}


@dataclass
class TabularSource:
    document_id: str
    filename: str
    path: Path
    kind: str                 # csv, xlsx, json
    sheet: Optional[str]
    delimiter: str
    rows: int
    table_id: str

    @property
    def label(self) -> str:
        return self.filename + (f" (sheet '{self.sheet}')" if self.sheet else "")


@dataclass
class StructuredAnswer:
    text: str
    source: TabularSource
    score: int


# --------------------------------------------------------------- sources
def list_sources(user_id: int, document_ids: Optional[List[str]] = None) -> List[TabularSource]:
    wanted = set(document_ids or [])
    sources: List[TabularSource] = []
    for doc in repo.list_documents(user_id):
        if (doc.status != "indexed" or doc.file_type not in ("csv", "xlsx", "json")
                or not doc.profile_json or (wanted and doc.id not in wanted)):
            continue
        path = config.UPLOAD_DIR / str(user_id) / f"{doc.id}.{doc.file_type}"
        if not path.exists():
            continue
        profile = json.loads(doc.profile_json)
        meta = profile.get("metadata", {})
        if doc.file_type == "csv":
            sources.append(TabularSource(doc.id, doc.filename, path, "csv", None,
                                         meta.get("delimiter", ","),
                                         profile.get("row_count") or 0, "t1"))
        elif doc.file_type == "xlsx":
            for index, sheet in enumerate(meta.get("sheets", []), start=1):
                sources.append(TabularSource(doc.id, doc.filename, path, "xlsx", sheet["sheet"],
                                             ",", sheet["rows"], f"s{index}"))
        elif meta.get("records_are_objects"):
            sources.append(TabularSource(doc.id, doc.filename, path, "json", None, ",",
                                         profile.get("row_count") or 0, "t1"))
    return sources


def _load_frame(source: TabularSource) -> pd.DataFrame:
    key = (str(source.path), source.sheet, source.path.stat().st_mtime)
    if _cache.get("key") == key:
        return _cache["df"]
    if source.kind == "csv":
        df = None
        for encoding in ("utf-8-sig", "cp1252"):
            try:
                df = pd.read_csv(
                    source.path, sep=source.delimiter, encoding=encoding)
                break
            except UnicodeDecodeError:
                continue
        if df is None:
            raise ValueError("unreadable CSV")
    elif source.kind == "xlsx":
        df = pd.read_excel(source.path, sheet_name=source.sheet)
    else:
        df = pd.json_normalize(json.loads(read_text_file(source.path)))
    _cache.clear()
    _cache.update(key=key, df=df)
    return df


# --------------------------------------------------------------- helpers
def _is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def _names(column: str) -> List[str]:
    base = column.lower().replace("_", " ").strip()
    return [n for n in {base, base + "s", base.rstrip("s")} if n]


def _mentions(question: str, column: str) -> bool:
    return any(re.search(rf"\b{re.escape(n)}\b", question) for n in _names(str(column)))


def _year_column(df: pd.DataFrame) -> Optional[str]:
    return next((c for c in df.columns if _is_numeric(df[c]) and "year" in str(c).lower()), None)


def _date_column(df: pd.DataFrame) -> Optional[str]:
    return next((c for c in df.columns
                 if pd.api.types.is_datetime64_any_dtype(df[c])
                 or re.search(r"(^|[\s_])date($|[\s_])", str(c).lower())), None)


def _fmt(value: Any) -> str:
    value = float(value)
    if abs(value - round(value)) < 1e-9:
        return f"{int(round(value)):,}"
    return f"{value:,.2f}"


def _mask(df, dates, year_col, months, filters) -> pd.Series:
    mask = pd.Series(True, index=df.index)
    year = filters.get("__year__")
    if year is not None:
        mask &= (df[year_col] == year) if year_col else (dates.dt.year == year)
    if months:
        mask &= dates.dt.month.isin(months)
    for column, values in filters.items():
        if column != "__year__":
            mask &= df[column].astype(str).isin(values)
    return mask


def _scope(label: str, filters: Dict[str, Any], months: List[int]) -> str:
    parts = [label] if label else []
    parts += [f"{c}={'|'.join(v)}" for c,
              v in filters.items() if c != "__year__"]
    parts += [calendar.month_name[m] for m in months]
    return f" ({', '.join(parts)})" if parts else ""


# ----------------------------------------------------------- the engine
def _answer_for(question: str, df: pd.DataFrame, source: TabularSource,
                comparison: bool) -> Optional[StructuredAnswer]:
    q = question.lower()
    years = [int(y) for y in dict.fromkeys(_YEAR_RE.findall(q))]
    months = [n for name, n in _MONTHS.items() if re.search(rf"\b{name}\b", q)]
    op = next((name for name, pattern in _OPS if re.search(pattern, q)), "sum")

    year_col, date_col = _year_column(df), _date_column(df)
    if (years and not (year_col or date_col)) or (months and not date_col):
        return None                       # this table cannot answer a time question
    dates = None
    if date_col is not None:
        dates = df[date_col] if pd.api.types.is_datetime64_any_dtype(df[date_col]) \
            else pd.to_datetime(df[date_col], errors="coerce")

    measures = [c for c in df.columns
                if _is_numeric(df[c]) and c != year_col and _mentions(q, c)]
    text_cols = [c for c in df.columns if not _is_numeric(df[c])
                 and not pd.api.types.is_datetime64_any_dtype(df[c])]

    filters: Dict[str, List[str]] = {}
    for column in text_cols:
        if df[column].nunique(dropna=True) > 100:
            continue
        hits = [str(v) for v in df[column].dropna().unique()
                if len(str(v)) >= 2 and re.search(rf"\b{re.escape(str(v).lower())}\b", q)]
        if hits:
            filters[column] = hits

    groupby = next((c for c in text_cols + ([year_col] if year_col else [])
                    if any(re.search(rf"\b(?:by|per|each|across)\s+(?:the\s+)?{re.escape(n)}\b", q)
                           for n in _names(str(c)))), None)
    if _GROUP_CUE.search(q) and groupby is None:
        return None                       # "by X" asked, but this table has no such column

    stem = source.filename.rsplit(".", 1)[0].lower().replace("_", " ")
    score = (2 * len(measures) + len(filters) + (1 if groupby else 0)
             + (1 if re.search(rf"\b{re.escape(stem)}\b", q) else 0))
    if op != "count" and not measures:
        return None
    if op == "count" and score < 2 and not re.search(r"\b(rows?|records?|entries)\b", q):
        return None

    # Variants: one per year, and one per value when two values of a column are named.
    base = ([(str(y), {"__year__": y}) for y in years] if len(years) >= 2
            else [(str(years[0]) if years else "", {"__year__": years[0] if years else None})])
    multi_col = next(
        (c for c, vals in filters.items() if len(vals) >= 2), None)
    fixed = {c: v for c, v in filters.items() if c != multi_col}
    variants: List[Tuple[str, Dict[str, Any]]] = []
    for year_label, year_filter in base:
        if multi_col:
            for value in filters[multi_col]:
                label = " ".join(x for x in (value, year_label) if x)
                variants.append(
                    (label, {**fixed, **year_filter, multi_col: [value]}))
        else:
            variants.append((year_label, {**fixed, **year_filter}))

    lines: List[str] = []
    pending: Dict[str, List[Tuple[str, float]]] = {}
    for measure in (measures or [None]):
        title = f"{_OP_LABEL[op]} of {measure}" if measure else "Number of rows"
        for label, flt in variants:
            part = df[_mask(df, dates, year_col, months, flt)]
            scope = _scope(label, {c: v for c, v in flt.items()}, months)
            if len(part) == 0:
                lines.append(f"{title}{scope}: no matching rows")
                continue
            if groupby:
                grouped = (part.groupby(groupby).size() if measure is None
                           else part.groupby(groupby)[measure].agg(op))
                grouped = grouped.sort_values(ascending=False)
                lines.append(
                    f"{title} by {groupby}{scope} ({len(part)} rows):")
                for key, value in list(grouped.items())[:MAX_GROUP_LINES]:
                    lines.append(f"  {key}: {_fmt(value)}")
                if len(grouped) > MAX_GROUP_LINES:
                    lines.append(
                        f"  ... and {len(grouped) - MAX_GROUP_LINES} more")
                continue
            if measure is None:
                value, note = len(part), ""
            else:
                series = part[measure]
                value = getattr(series, op)()
                missing = int(series.isna().sum())
                note = f" ({len(part)} rows" + \
                    (f", {missing} missing value(s) excluded)" if missing else ")")
            lines.append(f"{title}{scope}: {_fmt(value)}{note}")
            pending.setdefault(measure or "rows", []).append(
                (label or "all", float(value)))

    if comparison and not groupby:
        for name, values in pending.items():
            if len(values) >= 2:
                (first_label, first), (last_label,
                                       last) = values[0], values[-1]
                diff = last - first
                pct = f" ({diff / first * 100:+.1f}%)" if first else ""
                sign = "+" if diff >= 0 else "-"
                lines.append(f"Difference in {name}, {last_label} vs {first_label}: "
                             f"{sign}{_fmt(abs(diff))}{pct}")

    if not any("no matching rows" not in line for line in lines):
        return None
    return StructuredAnswer(f"Source: {source.label}\n" + "\n".join(lines), source, score)


def run_structured(user_id: int, plan: QueryPlan,
                   comparison: bool) -> Optional[Tuple[str, List[RetrievedItem]]]:
    """Try every tabular source. Returns (computed text, evidence items) or None."""
    answers: List[StructuredAnswer] = []
    for source in list_sources(user_id, plan.document_ids):
        if source.rows > config.STRUCTURED_MAX_ROWS:
            logger.warning("%s has %d rows: too large for in-memory analysis",
                           source.label, source.rows)
            continue
        try:
            result = _answer_for(plan.question, _load_frame(
                source), source, comparison)
        except Exception as exc:
            logger.warning("Structured query failed on %s: %s",
                           source.label, exc)
            continue
        if result:
            answers.append(result)
    if not answers:
        return None
    # keep only the best-matching tables
    best = max(a.score for a in answers)
    answers = [a for a in answers if a.score == best][:MAX_SOURCES]

    items: List[RetrievedItem] = []
    for answer in answers:
        for chunk in repo.get_chunks(user_id, answer.source.document_id):
            if chunk.content_type == ContentType.SCHEMA and chunk.table_id == answer.source.table_id:
                items.append(RetrievedItem(chunk, 1.0, "structured"))
                break
    logger.info("Structured answer from %d table(s)", len(answers))
    return "\n\n".join(a.text for a in answers), items
