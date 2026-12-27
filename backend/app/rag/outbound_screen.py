"""Conservative, local checks on the complete outbound Gemini context."""
from collections import defaultdict
import re
import unicodedata

from app.rag.gemini import ProviderUnavailable
from app.services.pdf_text import normalize_pdf_text, unreadable_text


class GeminiContentBlocked(ProviderUnavailable):
    def __init__(self, reason):
        self.reason = reason
        super().__init__("Outbound document screening blocked the request.")


def clean_outbound_text(text):
    return normalize_pdf_text(text)


SUSPECT = re.compile(
    r"[^\s@]+\s*@\s*[\w.-]+\s*\.\s*\w{2,}"
    r"|\b(?:aadhaar|aadhar|pan|passport|roll|student|patient|employee|account)\s*(?:id|number|no\.?|#)\s*[:=]?\s*\w"
    r"|\b(?:full name|date of birth|home address|medical record|patient name|diagnosis)\s*[:=]"
    r"|\b(?:phone|mobile|contact|email)\s*[:=]"
    r"|\b(?:api[_ -]?key|access[_ -]?token|secret|password|private[_ -]?key)\s*[:=]\s*\S"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|\b(?:AIza[\w-]{30,}|sk-[\w-]{20,}|sb_secret_[\w-]+|gh[pousr]_[\w-]{20,}|AKIA[A-Z0-9]{16})\b"
    r"|\b(?:confidential|internal use only|do not distribute|not for distribution|proprietary)\b",
    re.IGNORECASE,
)


LONG_NUMBER = re.compile(r"\b(?:\d[ .()\-]*){10,}\d?\b")
EXAMPLE_START = r"^[ \t]*Example of an (?:IPv4|IP) address[ \t]*(?:is[ \t]*)?[-:][ \t\r\n]*"
BINARY_FIELD = r"(?P<binary>[01]{8}(?:\.[01]{8}){3})[ \t]*\(Binary Representation\)"
IPV4_EXAMPLE = re.compile(
    EXAMPLE_START + BINARY_FIELD +
    r"[ \t]*(?:OR|=)[ \t\r\n]*(?P<decimal>[0-9]{1,3}(?:\.[0-9]{1,3}){3})"
    r"[ \t]*\(Decimal Representation\)[ \t]*(?=\r?$)",
    re.IGNORECASE | re.MULTILINE | re.ASCII,
)
CLIPPED_EXAMPLE = re.compile(
    EXAMPLE_START + BINARY_FIELD + r"[ \t]*OR[ \t\r\n]*\Z",
    re.IGNORECASE | re.MULTILINE | re.ASCII,
)


def matching_ipv4_examples(text):
    for example in IPV4_EXAMPLE.finditer(text):
        binary = example["binary"]
        equivalent = ".".join(str(int(octet, 2)) for octet in binary.split("."))
        if equivalent == example["decimal"]:
            yield example


def verified_page_examples(records):
    """Collect complete conversion examples only from the same selected PDF page."""
    examples = defaultdict(set)
    for doc, chunk in records:
        for example in matching_ipv4_examples(clean_outbound_text(chunk.text)):
            examples[doc.id, chunk.page].add(example["binary"])
    return examples


def screen_text(text, page_examples=None):
    normalized = unicodedata.normalize("NFKC", text)
    if SUSPECT.search(normalized):
        raise GeminiContentBlocked("restricted")
    allowed = set()
    # Only server-selected PDF excerpts can use this exception. Require exact
    # ASCII notation and keep both representations intact in the payload.
    if page_examples is not None and normalized == text and "binary representation" in text.casefold():
        for example in matching_ipv4_examples(text):
            allowed.update((example.span("binary"), example.span("decimal")))
        for clipped in CLIPPED_EXAMPLE.finditer(text):
            # An existing index can split the paired notation between overlapping
            # chunks. Accept the clipped copy only when that page proves the pair.
            if clipped["binary"] in page_examples:
                allowed.add(clipped.span("binary"))
    for number in LONG_NUMBER.finditer(normalized):
        end = number.start() + len(number[0].rstrip(" .()-"))
        if (number.start(), end) not in allowed:
            raise GeminiContentBlocked("restricted")
    if unreadable_text(normalized):
        raise GeminiContentBlocked("unreadable")


def screen_document_evidence(records, *, cancelled=None):
    examples = verified_page_examples(records)
    for doc, chunk in records:
        if cancelled and cancelled():
            break
        screen_text(clean_outbound_text(chunk.text), examples.get((doc.id, chunk.page), ()))
    return examples


def screen_gemini_context(payload, *, pdf_examples=()):
    def inspect(value, path=()):
        if isinstance(value, str):
            examples = None
            if len(path) == 3 and path[0] == "excerpts" and path[2] == "text":
                index = path[1]
                if type(index) is int and 0 <= index < len(pdf_examples):
                    examples = pdf_examples[index]
            screen_text(value, examples)
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                inspect(item, path + (index,))
        elif isinstance(value, dict):
            for key, item in value.items():
                inspect(key)
                inspect(item, path + (key,))
        elif value is not None and type(value) not in (int, bool, float):
            raise GeminiContentBlocked("screening_error")
    try:
        inspect(payload)
    except (TypeError, ValueError, RecursionError) as error:
        raise GeminiContentBlocked("screening_error") from error
