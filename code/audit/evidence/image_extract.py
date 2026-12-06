"""Screenshot evidence through a vision model (Prompt 5).

The VLM only transcribes what each screenshot shows (resource IDs, user IDs,
emails, phones, names, references, status, explicit flags). Everything after
that is deterministic code:

* every value is re-validated by format (``user_<n>``, email syntax, phone
  digits, the resource-ID grammar); a value that fails is dropped and counted;
* identifiers become the same ``IdentifierHit`` / ``Observation`` records as
  every other format, so ownership is decided by the index matching them
  against the identity tables, never by the model;
* the model's ``record_kind`` is only a ``[weak]`` category hint that
  explicit evidence elsewhere overrides;
* a record without a resource ID becomes an ``UnresourcedMention`` that the
  index may resolve through catalog aliases (file name, document number, or
  a lone user ID).

The observation time is the screenshot's manifest capture time.
"""

from __future__ import annotations

import re
from types import MappingProxyType

from audit.evidence.model import (
    DATA_FLOW,
    EMAIL_RE,
    RESOURCE_ID_RE,
    USER_ID_RE,
    WEAK,
    FileResult,
    FileStatus,
    IdentifierHit,
    Observation,
    SourceKind,
    StateHint,
    UnresourcedMention,
    category_for_namespace,
    namespace_system,
)
from audit.identity import IdType, normalize_value
from audit.io.loaders import EvidenceFile
from audit.llm.client import LLMClient, png_block, text_block
from audit.llm.prompts import Prompt, load_prompt

RECORD_KINDS = ("user_profile", "search_index_entry", "analytics_profile", "support_ticket", "support_attachment",
                "user_export", "security_audit_event", "backup_archive", "data_flow", "account_tombstone",
                "marketing_profile", "legal_hold_record", "object_storage_file", "activity_mention", "other")

KIND_CATEGORY = {
    "user_profile": "USER_PROFILE", "search_index_entry": "SEARCH_INDEX_ENTRY",
    "analytics_profile": "ANALYTICS_PROFILE", "support_ticket": "SUPPORT_MESSAGE",
    "support_attachment": "SUPPORT_ATTACHMENT", "user_export": "USER_EXPORT",
    "security_audit_event": "SECURITY_AUDIT_LOG", "backup_archive": "BACKUP_ARCHIVE", "data_flow": DATA_FLOW,
    "account_tombstone": "ACCOUNT_TOMBSTONE", "marketing_profile": "MARKETING_PROFILE",
    "legal_hold_record": "LEGAL_HOLD_RECORD",
}

_STR_LIST = {"type": "array", "items": {"type": "string"}}
_TRI = {"type": "string", "enum": ["true", "false", "not_shown"]}

IMAGE_SCHEMA = {
    "type": "object",
    "properties": {
        "screen_title": {"type": "string"},
        "product_area": {"type": "string"},
        "records": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "resource_id": {"type": "string"},
                    "record_kind": {"type": "string", "enum": list(RECORD_KINDS)},
                    "user_ids": _STR_LIST,
                    "emails": _STR_LIST,
                    "phones": _STR_LIST,
                    "names": _STR_LIST,
                    "references": _STR_LIST,
                    "status": {"type": "string"},
                    "enabled": _TRI,
                    "restore_allowed": _TRI,
                    "identifiers_hidden": {"type": "string", "enum": ["true", "false"]},
                    "timestamps": _STR_LIST,
                },
                "required": ["resource_id", "record_kind", "user_ids", "emails", "phones", "names", "references",
                             "status", "enabled", "restore_allowed", "identifiers_hidden", "timestamps"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["screen_title", "product_area", "records"],
    "additionalProperties": False,
}

_PHONE_SHAPE = re.compile(r"^\+?[\d\s().-]{7,}$")


def _clean_identifiers(rec: dict) -> tuple[tuple[IdentifierHit, ...], int]:
    """Format-validated identifiers and the number of rejected values."""
    hits: set[IdentifierHit] = set()
    rejected = 0
    for uid in rec["user_ids"]:
        v = uid.strip()
        if USER_ID_RE.match(v):
            hits.add(IdentifierHit(IdType.USER_ID, v, "vlm:user_ids"))
        else:
            rejected += 1
    for email in rec["emails"]:
        v = email.strip()
        if EMAIL_RE.match(v):
            hits.add(IdentifierHit(IdType.EMAIL, normalize_value(IdType.EMAIL, v), "vlm:emails"))
        else:
            rejected += 1
    for phone in rec["phones"]:
        v = phone.strip()
        digits = normalize_value(IdType.PHONE, v)
        if _PHONE_SHAPE.match(v) and len(digits) >= 7:
            hits.add(IdentifierHit(IdType.PHONE, digits, "vlm:phones"))
        else:
            rejected += 1
    return tuple(sorted(hits)), rejected


def _pii(rec: dict, hits: tuple[IdentifierHit, ...]) -> frozenset[str] | None:
    present = {"email" for h in hits if h.kind is IdType.EMAIL} | {"phone" for h in hits if h.kind is IdType.PHONE}
    if any(n.strip() for n in rec["names"]):
        present.add("name")
    if present:
        return frozenset(present)
    if rec["identifiers_hidden"] == "true":
        return frozenset()
    return None  # a screen that shows no identifier does not prove the record holds none


# Console status-chip vocabulary (deterministic, applied after extraction). Only an exact
# label match counts; any other label leaves the record merely PRESENT.
FLOW_STATUS = MappingProxyType({
    **{k: StateHint.FLOW_ACTIVE for k in ("healthy", "running", "enabled", "active", "syncing", "connected", "live")},
    **{k: StateHint.FLOW_DISABLED for k in ("paused", "disabled", "stopped", "inactive", "off", "disconnected")},
})
RESTORE_STATUS = MappingProxyType({
    **{k: StateHint.RESTORE_ALLOWED for k in ("restorable", "restore allowed", "restore available", "available",
                                              "eligible")},
    **{k: StateHint.RESTORE_BLOCKED for k in ("blocked", "restore blocked", "locked", "not restorable",
                                              "restore disabled", "ineligible")},
})


def _status_label(rec: dict) -> str:
    return " ".join(str(rec.get("status", "")).strip().lower().split())


def _state(rec: dict, category: str) -> StateHint | None:
    if rec["record_kind"] == "activity_mention":
        return None  # an activity line is a claim about an operation, not a record
    if category == DATA_FLOW:
        if rec["enabled"] != "not_shown":
            return StateHint.FLOW_ACTIVE if rec["enabled"] == "true" else StateHint.FLOW_DISABLED
        return FLOW_STATUS.get(_status_label(rec), StateHint.PRESENT)
    if category == "BACKUP_ARCHIVE":
        if rec["restore_allowed"] != "not_shown":
            return StateHint.RESTORE_ALLOWED if rec["restore_allowed"] == "true" else StateHint.RESTORE_BLOCKED
        return RESTORE_STATUS.get(_status_label(rec), StateHint.PRESENT)
    return StateHint.PRESENT


def records_to_result(ef: EvidenceFile, sha: str, data: dict, producer: str) -> FileResult:
    observations, unresourced, undecided = [], [], []
    rejected = 0
    for i, rec in enumerate(data["records"]):
        hits, bad = _clean_identifiers(rec)
        rejected += bad
        rid = rec["resource_id"].strip().lower()
        if rid and not RESOURCE_ID_RE.fullmatch(rid):
            rejected += 1
            rid = ""
        locator = f"records[{i}] {rec['record_kind']}" + (f" {rid}" if rid else "")
        if not rid:
            refs = {r.strip() for r in rec["references"] if r.strip()}
            if len(hits) == 1 and hits[0].kind is IdType.USER_ID:
                refs.add(hits[0].value)  # a lone user ID may name a catalogued record (e.g. a tombstone)
            if hits or refs:
                unresourced.append(UnresourcedMention(ef.file_id, hits, tuple(sorted(refs)), ef.captured_at, locator))
            continue
        kind_category = KIND_CATEGORY.get(rec["record_kind"])
        if kind_category is not None:
            category, basis = kind_category, f"{WEAK} vlm:record_kind={rec['record_kind']}"
        else:
            category, basis = category_for_namespace(rid)
        if category == "UNDETERMINED":
            undecided.append(locator)
        state_fields = tuple(sorted((k, rec[k]) for k in ("enabled", "restore_allowed", "identifiers_hidden", "status")
                                    if rec[k] not in ("", "not_shown", "false" if k == "identifiers_hidden" else "")))
        observations.append(Observation(
            source_id=ef.file_id, source_kind=SourceKind.IMAGE, system_id=namespace_system(rid),
            copy="screenshot", collection=rec["record_kind"], resource_id=rid, data_category=category,
            category_basis=basis, identifiers_found=hits, pii_fields_present=_pii(rec, hits),
            state_hint=_state(rec, category), state_fields=state_fields, record_time=ef.captured_at,
            manifest_time=ef.captured_at, locator=locator,
        ))
    return FileResult(
        ef.file_id, ef.file_path, "vlm", FileStatus.PARSED, content_sha256=sha, observations=tuple(observations),
        unresourced=tuple(unresourced), undecided_categories=tuple(undecided), units=len(data["records"]),
        source_kind=SourceKind.IMAGE.value, producer=producer, rejected_values=rejected,
    )


class ImageExtractor:
    """Callable used by ``build_index`` for screenshot files."""

    def __init__(self, llm: LLMClient, prompt: Prompt | None = None):
        self._llm = llm
        self._prompt = prompt or load_prompt("image_extract")

    def extract(self, ef: EvidenceFile, data: bytes) -> dict | None:
        result = self._llm.run(
            purpose="image_extract", item_id=ef.file_id, prompt=self._prompt,
            content=[png_block(data), text_block("Transcribe the records shown in this screenshot.")],
            schema=IMAGE_SCHEMA, max_tokens=8000)
        return result.data if result.ok else {"__error__": result.error}

    def __call__(self, ef: EvidenceFile, data: bytes, sha: str) -> FileResult:
        if not data.startswith(b"\x89PNG"):
            return FileResult(ef.file_id, ef.file_path, "vlm", FileStatus.FAILED, "not a PNG image",
                              content_sha256=sha)
        out = self.extract(ef, data)
        producer = f"{self._llm.provider.name}/{self._llm.provider.model} {self._prompt.key}"
        if "__error__" in out:
            return FileResult(ef.file_id, ef.file_path, "vlm", FileStatus.FAILED, f"VLM: {out['__error__']}",
                              content_sha256=sha, producer=producer)
        return records_to_result(ef, sha, out, producer)
