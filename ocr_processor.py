"""
ocr_processor.py
-----------------
OCR ("scanner") support, used in two situations:

1. A PDF has no real text layer (it's a scan of a paper, not a digitally
   generated PDF) -- `extract_text_with_ocr` detects this per-page and
   falls back to rasterizing + OCR-ing just those pages.
2. The user physically scans a paper using their device camera (via
   Streamlit's `st.camera_input`) or uploads a photo of a page --
   `ocr_uploaded_image` runs Tesseract directly on that image.

Requires the Tesseract OCR *engine* to be installed on the system separately
from the `pytesseract` Python package (which is just a thin wrapper) --
see README.md for OS-specific install instructions. If Tesseract isn't on
PATH, set the TESSERACT_CMD environment variable to its full executable path.

PDF page rasterization uses pdfplumber's built-in `page.to_image()`, which
(as of pdfplumber >= 0.10) renders via the bundled `pypdfium2` engine -- no
extra system dependency like Poppler or ImageMagick is needed for that part.
"""

import io
import os
import pdfplumber
import pytesseract
from PIL import Image

_custom_cmd = os.environ.get("TESSERACT_CMD")
if _custom_cmd:
    pytesseract.pytesseract.tesseract_cmd = _custom_cmd

MIN_WORDS_PER_PAGE = 15  # below this, a page is treated as "no usable text layer"


def tesseract_available() -> bool:
    try:
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def extract_text_with_ocr(file_bytes: bytes) -> dict:
    """
    Extracts text page-by-page. For any page whose normal text-layer
    extraction yields too few words (i.e. it's likely a scanned image),
    rasterizes that page and runs Tesseract OCR on it instead. Mixed
    documents (some real pages, some scanned pages) are handled correctly
    since the decision is made per page.

    Returns: {"text": str, "used_ocr": bool, "pages_ocred": int, "total_pages": int}
    """
    text_parts = []
    used_ocr = False
    pages_ocred = 0
    total_pages = 0

    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        total_pages = len(pdf.pages)
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            if len(page_text.split()) < MIN_WORDS_PER_PAGE:
                try:
                    pil_image = page.to_image(resolution=300).original
                    ocr_text = pytesseract.image_to_string(pil_image)
                    if len(ocr_text.split()) > len(page_text.split()):
                        page_text = ocr_text
                        used_ocr = True
                        pages_ocred += 1
                except Exception:
                    pass  # keep whatever (possibly empty) text-layer text we had
            text_parts.append(page_text)

    return {
        "text": "\n".join(text_parts),
        "used_ocr": used_ocr,
        "pages_ocred": pages_ocred,
        "total_pages": total_pages,
    }


def ocr_uploaded_image(image_bytes: bytes) -> str:
    """OCR a single photographed/scanned page image (JPG/PNG), e.g. from a
    webcam capture (st.camera_input) or a direct photo upload."""
    pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    return pytesseract.image_to_string(pil_image)
