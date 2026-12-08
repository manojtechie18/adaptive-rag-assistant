"""OCR with Tesseract: page image in, text and confidence out."""
from pathlib import Path
from typing import Tuple, Union

import pymupdf
import pytesseract
from PIL import Image
from pytesseract import Output

import config
from core.exceptions import ExtractionError
from core.logging_setup import get_logger
from preprocessing.text_cleaner import clean_text

logger = get_logger(__name__)
LOW_CONFIDENCE = 0.60

# Use the configured Tesseract path if it exists (works even when PATH is wrong).
if Path(config.TESSERACT_CMD).exists():
    pytesseract.pytesseract.tesseract_cmd = config.TESSERACT_CMD


def _ocr_image(image: Image.Image) -> Tuple[str, float]:
    """Run OCR. Returns (clean text, mean word confidence between 0 and 1)."""
    try:
        data = pytesseract.image_to_data(
            image, lang=config.OCR_LANGUAGE, output_type=Output.DICT
        )
    except (pytesseract.TesseractError, pytesseract.TesseractNotFoundError) as exc:
        raise ExtractionError(
            "Text recognition (OCR) failed.", details=str(exc)) from exc

    lines: dict = {}
    confidences = []
    for i, word in enumerate(data["text"]):
        word = word.strip()
        try:
            conf = float(data["conf"][i])
        except ValueError:
            continue
        if not word or conf < 0:
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        lines.setdefault(key, []).append(word)
        confidences.append(conf)

    out, last_par = [], None
    for (block, par, _line), words in lines.items():
        if last_par is not None and (block, par) != last_par:
            out.append("")                      # blank line between paragraphs
        out.append(" ".join(words))
        last_par = (block, par)

    mean_conf = (sum(confidences) / len(confidences) /
                 100) if confidences else 0.0
    return clean_text("\n".join(out)), mean_conf


def ocr_pdf_page(page: pymupdf.Page) -> Tuple[str, float]:
    """Render one page to a grayscale image (small in RAM) and OCR it."""
    pixmap = page.get_pixmap(dpi=config.OCR_DPI, colorspace=pymupdf.csGRAY)
    image = Image.frombytes("L", (pixmap.width, pixmap.height), pixmap.samples)
    del pixmap
    return _ocr_image(image)


def ocr_image_file(path: Union[str, Path]) -> Tuple[str, float]:
    with Image.open(path) as img:
        return _ocr_image(img.convert("L"))
