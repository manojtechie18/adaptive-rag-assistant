"""Answer validation: citations must exist, numbers must come from the sources."""
import re
from typing import List, Optional, Set, Tuple

from core.models import Answer, Citation, RetrievalStrategy
from generation.prompt_builder import NOT_FOUND, PromptBundle

_MARKER = re.compile(r"\[(\d{1,2})\]")
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "ninety": 90, "hundred": 100, "thousand": 1000, "million": 1_000_000,
}
_STOP = {
    "the", "and", "for", "are", "was", "were", "this", "that", "with", "from", "has", "have",
    "had", "its", "not", "but", "can", "will", "you", "your", "our", "their", "which", "what",
    "when", "how", "who", "any", "all", "per", "each", "than", "then", "also", "into", "about",
    "there", "these", "those", "been", "being", "would", "could", "should",
}


def _numbers(text: str) -> Set[float]:
    found: Set[float] = set()
    for raw in _NUMBER.findall(text):
        try:
            found.add(round(float(raw.replace(",", "")), 4))
        except ValueError:
            pass
    return found


def _word_numbers(text: str) -> Set[float]:
    low = text.lower()
    return {float(value) for word, value in _WORDS.items() if re.search(rf"\b{word}\b", low)}


def _show(value: float) -> str:
    return f"{value:,.0f}" if value == int(value) else str(value)


def _tokens(text: str) -> Set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2 and w not in _STOP}


def _attribute(text: str, bundle: PromptBundle) -> Tuple[List[int], bool]:
    """The model did not cite: find the source that best matches the answer.

    Returns (source numbers, confident). Uses the share of the answer's
    words and numbers that appear in each source.
    """
    answer_tokens = _tokens(_MARKER.sub("", text))
    scored = []
    for number, item in enumerate(bundle.sources, start=1):
        overlap = (len(answer_tokens & _tokens(item.chunk.text)) / len(answer_tokens)
                   if answer_tokens else 0.0)
        scored.append((overlap, number))
    scored.sort(key=lambda s: (-s[0], s[1]))
    best_overlap, best_number = scored[0]
    chosen = [best_number]
    if len(scored) > 1 and best_overlap > 0 and scored[1][0] >= best_overlap * 0.95:
        # a near-tie: genuinely equal evidence
        chosen.append(scored[1][1])
    return chosen, best_overlap >= 0.5


def _citations(bundle: PromptBundle, numbers: List[int]) -> List[Citation]:
    out, seen = [], set()
    for number in numbers:
        chunk = bundle.sources[number - 1].chunk
        key = (chunk.filename, chunk.page_number, chunk.section_heading)
        if key not in seen:
            seen.add(key)
            out.append(Citation(chunk.filename, chunk.page_number,
                                chunk.section_heading, chunk.chunk_id))
    return out


def validate_answer(raw_text: str, question: str, bundle: PromptBundle,
                    structured_result: Optional[str], strategy: RetrievalStrategy) -> Answer:
    """Check the model's answer and build the final Answer with citations."""
    text = (raw_text or "").strip()
    if not text or "could not find this in your documents" in text.lower():
        return Answer(NOT_FOUND, [], strategy, False, [])

    warnings: List[str] = []
    available = len(bundle.sources)
    markers = [int(m) for m in _MARKER.findall(text)]
    valid = sorted({m for m in markers if 1 <= m <= available})
    invalid = sorted({m for m in markers if not 1 <= m <= available})

    if invalid:
        text = _MARKER.sub(lambda m: m.group(0) if 1 <= int(
            m.group(1)) <= available else "", text)
        warnings.append(
            "The model referred to sources that do not exist; those references were removed.")
    if not valid and available:
        if structured_result:
            # the calculation used these tables
            valid = list(range(1, available + 1))
        else:
            valid, confident = _attribute(text, bundle)
            if not confident:
                warnings.append("Could not match this answer to a specific source; "
                                "the closest source is shown.")

    # Numbers in the answer must appear in the sources, the computed result or the question.
    source_text = (" ".join(i.chunk.text for i in bundle.sources) + " "
                   + (structured_result or "") + " " + question)
    allowed = _numbers(source_text) | _word_numbers(source_text)
    claimed = _numbers(_MARKER.sub("", text))
    unsupported = sorted(
        x for x in claimed if x not in allowed and not (x <= 10 and x == int(x)))

    citations = _citations(bundle, valid)
    if unsupported:
        shown = ", ".join(_show(x) for x in unsupported)
        if structured_result:
            text = "Calculated from your data:\n" + structured_result
            citations = _citations(bundle, list(range(1, available + 1)))
            warnings.append(f"The model's wording contained numbers that are not in the calculated "
                            f"result ({shown}), so the exact calculated result is shown instead.")
        else:
            warnings.append(
                f"These numbers were not found in the sources: {shown}. Please verify them.")

    return Answer(text, citations, strategy, True, warnings)
