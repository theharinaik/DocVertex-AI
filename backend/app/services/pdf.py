import re
from threading import Lock

import pymupdf

# PyMuPDF does not support concurrent calls from Python threads.
PDF_LOCK = Lock()


class InvalidPDF(ValueError):
    pass


def extract_pages(content: bytes, max_pages: int) -> list[str]:
    if not content.startswith(b"%PDF-"):
        raise InvalidPDF("The file must be a PDF.")
    try:
        with PDF_LOCK, pymupdf.open(stream=content, filetype="pdf") as pdf:
            if pdf.needs_pass:
                raise InvalidPDF("Password-protected PDFs are not supported.")
            if not 1 <= len(pdf) <= max_pages:
                raise InvalidPDF(f"PDFs must contain between 1 and {max_pages} pages.")
            pages = []
            total_characters = 0
            for page in pdf:
                page_text = page.get_text(sort=True)
                total_characters += len(page_text)
                if total_characters > 1_000_000:
                    raise InvalidPDF("The PDF exceeds the one-million-character text limit.")
                pages.append(page_text)
            return pages
    except (pymupdf.FileDataError, RuntimeError, ValueError) as error:
        if isinstance(error, InvalidPDF):
            raise
        raise InvalidPDF("The PDF could not be read.") from error


def exact_evidence_rects(page, excerpt: str):
    tokens = excerpt.split()
    if len(tokens) < 2:
        return []
    words = page.get_text("words", sort=True)
    matches = []
    for index, word in enumerate(words):
        if word[4] != tokens[0]:
            continue
        span = words[index:index + len(tokens)]
        if [part[4] for part in span] == tokens and all(
            earlier[5] == later[5] or (
                0 < later[1] - earlier[1] <= 2 * max(earlier[3] - earlier[1], later[3] - later[1])
                and later[0] < earlier[2]
            )
            for earlier, later in zip(span, span[1:])
        ):
            matches.append(span)
            if len(matches) > 1:
                return []
    if not matches:
        return character_evidence_rects(page, " ".join(tokens))
    lines = {}
    for word in matches[0]:
        rect = pymupdf.Rect(word[:4])
        line = tuple(word[5:7])
        lines[line] = lines[line] | rect if line in lines else rect
    return list(lines.values())


def character_evidence_rects(page, excerpt):
    """Match exact glyphs when a word boundary in the extraction hides the span."""
    text = []
    positions = []
    lines = []

    def space():
        if text and text[-1] != " ":
            text.append(" ")
            positions.append(None)

    for block_number, block in enumerate(page.get_text("rawdict")["blocks"]):
        for line in block.get("lines", ()):
            line_number = len(lines)
            lines.append((block_number, pymupdf.Rect(line["bbox"])))
            for span in line["spans"]:
                for glyph in span["chars"]:
                    for char in glyph["c"]:
                        if char.isspace():
                            space()
                        else:
                            text.append(char)
                            positions.append((line_number, glyph["bbox"]))
            space()

    source = "".join(text)
    start = source.find(excerpt)
    match = []
    while start >= 0:
        end = start + len(excerpt)
        # A line can contain “used.The” or “3)BOOTP”. The punctuation is an
        # actual boundary; a substring inside another word is not.
        preceding_word = re.search(r"\w", source[max(0, start - 1):start])
        following_word = re.match(r"\w", source[end:end + 1])
        # Some PDFs also omit the space after a sentence. Recognize an
        # attached sentence opener without treating numeric suffixes as breaks.
        sentence_boundary = excerpt.endswith((".", "!", "?")) and re.match(
            r"(?:The|This|These|Those|It|They|A|An|When|If|Host|Network|Only|So) ", source[end:end + 12]
        )
        if not preceding_word and (not following_word or sentence_boundary):
            rects = {}
            for position in positions[start:end]:
                if position is None:
                    continue
                line_number, bbox = position
                rect = pymupdf.Rect(bbox)
                rects[line_number] = rects[line_number] | rect if line_number in rects else rect
            selected_lines = [lines[number] for number in rects]
            connected = all(
                older_block == newer_block or (
                    0 < newer.y0 - older.y0
                    and newer.y0 - older.y1 <= max(older.height, newer.height) + 2
                    and abs(newer.x0 - older.x0) <= 34
                    and newer.x0 < older.x1
                )
                for (older_block, older), (newer_block, newer)
                in zip(selected_lines, selected_lines[1:])
            )
            if connected:
                if match:
                    return []
                match = list(rects.values())
        start = source.find(excerpt, start + 1)
    return match


def render_page(content: bytes, page_number: int, *, excerpt: str | None = None) -> bytes:
    return render_page_preview(content, page_number, excerpt=excerpt)[0]


def render_page_preview(content: bytes, page_number: int, *, excerpt: str | None = None):
    with PDF_LOCK, pymupdf.open(stream=content, filetype="pdf") as pdf:
        page = pdf[page_number - 1]
        scale = min(2, 1400 / max(page.rect.width, page.rect.height, 1))
        matrix = pymupdf.Matrix(scale, scale)
        rects = exact_evidence_rects(page, excerpt) if excerpt else []
        if rects:
            page.add_highlight_annot(rects)
        image = page.get_pixmap(matrix=matrix, alpha=False)
        anchor = None
        if rects:
            rect = rects[0] * page.rotation_matrix * matrix
            if image.width and image.height:
                x = (rect.x0 - image.x) / image.width
                y = (rect.y0 - image.y) / image.height
                if 0 <= x <= 1 and 0 <= y <= 1:
                    anchor = (x, y)
        return image.tobytes("png"), anchor
