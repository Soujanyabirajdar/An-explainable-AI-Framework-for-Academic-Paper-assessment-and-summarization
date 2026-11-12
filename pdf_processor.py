"""
pdf_processor.py
----------------
Extracts raw text from an uploaded academic paper PDF and splits it into
the standard IMRaD-style sections so downstream feature extraction and
summarization can reason about structure.
"""

import re
import io
import pdfplumber

SECTION_HEADERS = [
    "abstract", "introduction", "related work", "background",
    "methodology", "methods", "materials and methods", "experiment",
    "experimental setup", "results", "discussion", "results and discussion",
    "conclusion", "conclusions", "future work", "acknowledgment",
    "acknowledgement", "references", "bibliography", "appendix",
]

HEADER_PATTERN = re.compile(
    r"^\s*(?:\d+[\.\)]?\s*)?(" + "|".join(SECTION_HEADERS) + r")\s*$",
    re.IGNORECASE,
)


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract plain text from a PDF given as raw bytes."""
    text_parts = []
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            text_parts.append(page_text)
    return "\n".join(text_parts)


def guess_title(raw_text: str, fallback: str) -> str:
    """Heuristic: the first non-empty line of reasonable length is usually the title."""
    for line in raw_text.splitlines():
        line = line.strip()
        if 5 < len(line) < 200 and not line.lower().startswith("abstract"):
            return line
    return fallback


def split_into_sections(raw_text: str) -> dict:
    """
    Walk the text line by line, and whenever a line matches a known section
    header, start accumulating text under that section. Returns a dict of
    {section_name: text}. Anything before the first detected header is
    stored under 'preamble' (title, authors, affiliations, etc).
    """
    sections = {"preamble": []}
    current = "preamble"

    for line in raw_text.splitlines():
        stripped = line.strip()
        match = HEADER_PATTERN.match(stripped)
        if match:
            current = match.group(1).lower()
            sections.setdefault(current, [])
            continue
        sections.setdefault(current, []).append(line)

    return {k: "\n".join(v).strip() for k, v in sections.items() if "".join(v).strip()}


def get_body_text(sections: dict) -> str:
    """Concatenate everything except references/bibliography/appendix for NLP use."""
    exclude = {"references", "bibliography", "appendix", "acknowledgment", "acknowledgement"}
    return "\n\n".join(v for k, v in sections.items() if k not in exclude)


def count_references(sections: dict, raw_text: str) -> int:
    """Rough count of reference entries, used for citation density features."""
    ref_text = sections.get("references") or sections.get("bibliography") or ""
    if ref_text:
        # Reference entries typically start a new line with [n] or a number+period
        entries = re.findall(r"(?:^|\n)\s*(?:\[\d+\]|\d+\.)\s+", ref_text)
        if entries:
            return len(entries)
    # Fallback: count in-text citation markers like [12] or (Smith et al., 2020)
    bracket_citations = re.findall(r"\[\d+(?:,\s*\d+)*\]", raw_text)
    author_year_citations = re.findall(r"\([A-Z][a-zA-Z\-]+(?:\s+et al\.)?,?\s+\d{4}\)", raw_text)
    return max(len(bracket_citations), len(author_year_citations))
