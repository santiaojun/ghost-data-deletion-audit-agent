"""PDF evidence through the text layer only (no OCR, no VLM).

The corpus PDFs are ReportLab output with a real text layer: content streams
are FlateDecode / ASCII85Decode compressed and text is shown with ``Tj``
literal strings under identity-mapped subset fonts. A small stdlib extractor
is enough; ``pypdf`` is not a dependency. An encrypted PDF or one without
any text is FAILED, not guessed.

A document yields one observation per resource ID it names. Category comes
from what the document is (an attachment, a retention journal, ...) and
falls back to the resource namespace, with the basis recorded. A document
that names subject identifiers but no resource ID becomes an
``UnresourcedMention`` carrying its document references (statement, ticket
and order numbers); the index may resolve those through catalog aliases.
"""

from __future__ import annotations

import base64
import re
import zlib
from datetime import datetime

from audit.evidence.model import (
    UNDETERMINED,
    EMAIL_IN_TEXT_RE,
    IdentifierHit,
    Observation,
    SourceKind,
    StateHint,
    UnresourcedMention,
    RESOURCE_ID_RE,
    category_for_namespace,
    namespace_system,
)
from audit.identity import IdType, normalize_value
from audit.timeutil import parse_ts


class PdfEvidenceError(ValueError):
    pass


_OBJ_STREAM = re.compile(rb"(\d+) 0 obj\s*<<(.*?)>>\s*stream\r?\n", re.S)
_TEXT_BLOCK = re.compile(rb"BT(.*?)ET", re.S)
_LITERAL = re.compile(rb"\((?:\\.|[^\\)])*\)")
_ESCAPES = {b"n": b"\n", b"r": b"\r", b"t": b"\t", b"b": b"\b", b"f": b"\f"}

USER_ID_IN_TEXT = re.compile(r"\buser_\d+\b")
PHONE_IN_TEXT = re.compile(r"\+\d[\d ()-]{6,}\d")
HASH_IN_TEXT = re.compile(r"\b[0-9a-f]{64}\b")
DOC_REFERENCE = re.compile(r"\b(?:NST-\d{4}-\d{4}-\d{4}|CS-\d+|ORD-\d+|CJX-\d{8}-\d{4})\b")
_MONTHS = {m: i for i, m in enumerate(
    ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"), start=1)}
# "captured 12 Sep 2026 07:30 UTC"; the colon is rendered as a gap in the text layer.
DOC_TIME = re.compile(
    r"\b(captured|issued|generated)\s+(\d{1,2}) ([A-Z][a-z]{2}) (\d{4})\s+(\d{2})[\s:|]+(\d{2})\s+UTC")

# Document kind -> category, by phrases the document uses about itself.
_DOC_KINDS = (
    (re.compile(r"attachment properties|attachment", re.I), "SUPPORT_ATTACHMENT", "document:attachment"),
    (re.compile(r"compliance journal|signed record extract", re.I), "SECURITY_AUDIT_LOG",
     "document:compliance journal extract"),
    (re.compile(r"retention register|tax records register", re.I), "LEGAL_HOLD_RECORD",
     "document:retention register"),
)


def _unescape(raw: bytes) -> str:
    raw = re.sub(rb"\\([nrtbf()\\])", lambda m: _ESCAPES.get(m.group(1), m.group(1)), raw)
    raw = re.sub(rb"\\([0-7]{1,3})", lambda m: bytes([int(m.group(1), 8)]), raw)
    return raw.decode("latin-1")


def extract_text(data: bytes) -> str:
    """Text of every BT..ET block, one line per block, in stream order."""
    if not data.startswith(b"%PDF-"):
        raise PdfEvidenceError("not a PDF file")
    if b"/Encrypt" in data:
        raise PdfEvidenceError("encrypted PDF")
    lines: list[str] = []
    for m in _OBJ_STREAM.finditer(data):
        start = m.end()
        end = data.find(b"endstream", start)
        if end < 0:
            raise PdfEvidenceError(f"object {m.group(1).decode()}: unterminated stream")
        stream, header = data[start:end], m.group(2)
        try:
            if b"/ASCII85Decode" in header:
                stream = stream.strip()
                stream = base64.a85decode(stream[:-2] if stream.endswith(b"~>") else stream)
            if b"/FlateDecode" in header:
                stream = zlib.decompress(stream)
        except (ValueError, zlib.error) as exc:
            raise PdfEvidenceError(f"object {m.group(1).decode()}: cannot decode stream: {exc}") from exc
        if b"Tj" not in stream and b"TJ" not in stream:
            continue
        for block in _TEXT_BLOCK.findall(stream):
            text = "".join(_unescape(lit[1:-1]) for lit in _LITERAL.findall(block))
            if text.strip():
                lines.append(text)
    if not lines:
        raise PdfEvidenceError("no text layer")
    return "\n".join(lines)


def _identifiers(text: str) -> tuple[IdentifierHit, ...]:
    hits: set[IdentifierHit] = set()
    for m in USER_ID_IN_TEXT.finditer(text):
        hits.add(IdentifierHit(IdType.USER_ID, m.group(0), "document:text"))
    for m in EMAIL_IN_TEXT_RE.finditer(text):
        hits.add(IdentifierHit(IdType.EMAIL, normalize_value(IdType.EMAIL, m.group(0)), "document:text"))
    for m in PHONE_IN_TEXT.finditer(text):
        hits.add(IdentifierHit(IdType.PHONE, normalize_value(IdType.PHONE, m.group(0)), "document:text"))
    for m in HASH_IN_TEXT.finditer(text):
        hits.add(IdentifierHit(IdType.EMAIL_HASH, m.group(0), "document:text"))
    return tuple(sorted(hits))


def _pii(hits: tuple[IdentifierHit, ...]) -> frozenset[str]:
    groups = {IdType.EMAIL: "email", IdType.PHONE: "phone", IdType.EMAIL_HASH: "email_hash"}
    return frozenset(groups[h.kind] for h in hits if h.kind in groups)


def document_time(text: str) -> datetime | None:
    m = DOC_TIME.search(text)
    if m is None:
        return None
    _, day, mon, year, hh, mm = m.groups()
    if mon not in _MONTHS:
        return None
    return parse_ts(f"{year}-{_MONTHS[mon]:02d}-{int(day):02d}T{hh}:{mm}:00Z")


def _category(text: str, resource_id: str) -> tuple[str, str]:
    for pattern, category, basis in _DOC_KINDS:
        if pattern.search(text):
            return category, basis
    return category_for_namespace(resource_id)


def parse_pdf(file_id: str, data: bytes, manifest_time: datetime):
    """Return (source_kind, observations, unresourced, undecided, text)."""
    text = extract_text(data)
    when = document_time(text) or manifest_time
    hits = _identifiers(text)
    resources = sorted(set(RESOURCE_ID_RE.findall(text)))
    observations, undecided = [], []
    for rid in resources:
        category, basis = _category(text, rid)
        if category == UNDETERMINED:
            undecided.append(f"document {rid}")
        observations.append(Observation(
            source_id=file_id, source_kind=SourceKind.PDF, system_id=namespace_system(rid), copy="document",
            collection="document", resource_id=rid, data_category=category, category_basis=basis,
            identifiers_found=hits, pii_fields_present=_pii(hits), state_hint=StateHint.PRESENT,
            state_fields=(), record_time=when, manifest_time=manifest_time, locator=f"document text {rid}",
        ))
    unresourced = []
    if not resources and hits:
        unresourced.append(UnresourcedMention(file_id, hits, tuple(sorted(set(DOC_REFERENCE.findall(text)))), when,
                                              "document text"))
    return SourceKind.PDF, observations, unresourced, undecided, text
