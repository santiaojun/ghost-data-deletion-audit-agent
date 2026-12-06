"""Evidence data model shared by every parser (plan 11.4).

An ``Observation`` is one fact read from one place in one file: a SQL row, a
JSON record, a ledger line, a log line (or a joined pair of log lines), a PDF
document. It names the resource it is about and can carry two independent
kinds of information:

* attribution: ``identifiers_found`` (user_id / email / email_hash / phone
  values seen in the unit, for anyone, not filtered to a subject);
* state: ``state_hint`` plus ``pii_fields_present`` and ``state_fields``.

An observation may attribute, prove a state, or both (``roles``). Each keeps
its own ``record_time`` (finest time available in the unit) and the file's
``manifest_time``; the record-time and citation gates are applied per case
later (``audit.gates``), never at parse time.

Category and identifier detection rules live here so that every parser uses
the same vocabulary.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from types import MappingProxyType
from typing import Iterable, Mapping

from audit.identity import IdType, normalize_value


class SourceKind(str, Enum):
    SQL_NARROW = "sql_narrow"  # typed single-collection dump, one table per copy
    SQL_REPLICA = "sql_replica"  # generic record_json dump, primary + replica tables
    SQL_INVENTORY = "sql_inventory"  # typed multi-table inventory with snapshot_scope
    JSON_BUNDLE = "json_bundle"
    JSON_SERVICE_EXPORT = "json_service_export"
    JSON_LEDGER = "json_ledger"
    JSON_COLLECTION = "json_collection"
    TXT_LEDGER = "txt_ledger"
    LOG = "log"
    PDF = "pdf"
    IMAGE = "image"  # screenshot transcribed by a vision model
    ACTIVITY = "activity"


class StateHint(str, Enum):
    PRESENT = "PRESENT"
    ABSENT = "ABSENT"
    IDENTIFIABLE = "IDENTIFIABLE"  # explicit "still linked to a person" signal
    ANONYMIZED = "ANONYMIZED"
    REDACTED = "REDACTED"
    FLOW_ACTIVE = "FLOW_ACTIVE"
    FLOW_DISABLED = "FLOW_DISABLED"
    RESTORE_ALLOWED = "RESTORE_ALLOWED"
    RESTORE_BLOCKED = "RESTORE_BLOCKED"


class Role(str, Enum):
    ATTRIBUTION = "ATTRIBUTION"
    STATE = "STATE"


UNDETERMINED = "UNDETERMINED"  # data_category that could not be decided from content
WEAK = "[weak]"  # marks a category_basis that explicit evidence elsewhere overrides


def is_weak_basis(basis: str) -> bool:
    return WEAK in basis


@dataclass(frozen=True, order=True)
class IdentifierHit:
    kind: IdType
    value: str  # normalized (see audit.identity.normalize_value)
    field: str  # where it was seen, e.g. "customer_email" or "message_text:text"


@dataclass(frozen=True)
class Observation:
    source_id: str  # manifest file_id, or activity_id for activity observations
    source_kind: SourceKind
    system_id: str
    copy: str  # table / replica / collection / log service the record was read from
    collection: str  # collection, table, list or event family (category evidence)
    resource_id: str
    data_category: str  # deletion_rules data_category, DATA_FLOW, or UNDETERMINED
    category_basis: str  # how the category was determined
    identifiers_found: tuple[IdentifierHit, ...]
    pii_fields_present: frozenset[str] | None  # None: the unit does not show record fields
    state_hint: StateHint | None
    state_fields: tuple[tuple[str, str], ...]
    record_time: datetime
    manifest_time: datetime
    locator: str  # row / record / line reference inside the file
    locator_lines: tuple[int, ...] = ()

    @property
    def roles(self) -> frozenset[Role]:
        roles = set()
        if self.identifiers_found:
            roles.add(Role.ATTRIBUTION)
        if self.state_hint is not None:
            roles.add(Role.STATE)
        return frozenset(roles)

    @property
    def exposes_pii(self) -> bool | None:
        """True when any of name/email/phone/email_hash is non-null in the record."""
        return None if self.pii_fields_present is None else bool(self.pii_fields_present)


class CoverageKind(str, Enum):
    TARGETED = "TARGETED"  # complete dump of one copy of one collection
    EMPTY_COLLECTION = "EMPTY_COLLECTION"  # explicitly empty records list for one copy
    WIDE = "WIDE"  # many rows listed, but omission is not proof (spike 10.2.1)
    LISTED_ONLY = "LISTED_ONLY"  # only the listed/queried resources are described


ABSENCE_PROVING = frozenset({CoverageKind.TARGETED, CoverageKind.EMPTY_COLLECTION})


@dataclass(frozen=True)
class CoverageScope:
    source_id: str
    system_id: str
    copy: str
    collection: str
    kind: CoverageKind
    capture_time: datetime
    manifest_time: datetime
    resource_ids: frozenset[str]

    def proves_absent(self, resource_id: str) -> bool:
        """Omission proves ABSENT only for this copy, and only for targeted or empty captures."""
        return self.kind in ABSENCE_PROVING and resource_id not in self.resource_ids


@dataclass(frozen=True)
class LineageEdge:
    """``upstream`` can (re)create or feed ``downstream``."""

    upstream: str  # resource_id
    downstream: str  # resource_id
    kind: str  # source_resource_id | connector_repopulated | restore_repopulated | alias
    source_id: str  # file_id or activity_id
    record_time: datetime
    locator: str


@dataclass(frozen=True)
class AliasLink:
    """A document reference (statement / ticket / order number) that names a resource."""

    alias: str
    resource_id: str
    source_id: str
    record_time: datetime


# --------------------------------------------------------------------------
# Systems
# --------------------------------------------------------------------------

CANONICAL_SYSTEMS = frozenset({
    "account_service", "search_service", "analytics_platform", "support_platform", "export_service",
    "integration_service", "backup_service", "security_service", "identity_service", "legal_service",
    "marketing_platform", "object_storage",
})

# Resource namespace -> owning system, as used by every evidence format and the samples.
_NAMESPACE_SYSTEM = (
    ("audit_record_", "security_service"), ("data_flow_", "integration_service"),
    ("legal_hold_", "legal_service"), ("account_", "account_service"), ("search_", "search_service"),
    ("analytics_", "analytics_platform"), ("support_", "support_platform"), ("export_", "export_service"),
    ("backup_", "backup_service"), ("tombstone_", "identity_service"), ("marketing_", "marketing_platform"),
    ("object_", "object_storage"),
)

RESOURCE_ID_RE = re.compile(
    r"\b(?:audit_record|data_flow|legal_hold|account|search|analytics|support|export|backup|tombstone|"
    r"marketing|object)_\d+\b"
)


def namespace_system(resource_id: str) -> str:
    for prefix, system in _NAMESPACE_SYSTEM:
        if resource_id.startswith(prefix):
            return system
    return ""


def canonical_system(resource_id: str, reported: str) -> str:
    """The owning system: the reported one when canonical, else the resource namespace."""
    if reported in CANONICAL_SYSTEMS:
        return reported
    return namespace_system(resource_id) or reported


# --------------------------------------------------------------------------
# Categories
# --------------------------------------------------------------------------

DATA_FLOW = "DATA_FLOW"

# collection / table / list name -> category. Keys with a system qualify
# generic names ("profiles" is an analytics list in service exports).
COLLECTION_CATEGORY = MappingProxyType({
    "customer_profiles": "USER_PROFILE",
    "profile_lookups": "USER_PROFILE",
    "customer_search_documents": "SEARCH_INDEX_ENTRY",
    "search_documents": "SEARCH_INDEX_ENTRY",
    "index_queries": "SEARCH_INDEX_ENTRY",
    "customer_analytics_reports": "ANALYTICS_PROFILE",
    "customer_analytics_profiles": "ANALYTICS_PROFILE",
    "analytics_platform/profiles": "ANALYTICS_PROFILE",
    "support_conversations": "SUPPORT_MESSAGE",
    "ticket_attachments": "SUPPORT_ATTACHMENT",
    "customer_export_jobs": "USER_EXPORT",
    "customer_exports": "USER_EXPORT",
    "exports": "USER_EXPORT",
    "security_audit_events": "SECURITY_AUDIT_LOG",
    "security_audit_records": "SECURITY_AUDIT_LOG",
    "audit_records": "SECURITY_AUDIT_LOG",
    "retained_order_records": "LEGAL_HOLD_RECORD",
    "backup_catalog": "BACKUP_ARCHIVE",
    "backup_restore_entries": "BACKUP_ARCHIVE",
    "restore_entries": "BACKUP_ARCHIVE",
    "deleted_customer_references": "ACCOUNT_TOMBSTONE",
    "connector_configurations": DATA_FLOW,
    "connector_subscriptions": DATA_FLOW,
    "connectors": DATA_FLOW,
})

# Collections whose category depends on record content (support_records, tickets).
CONTENT_DECIDED = frozenset({"support_records", "tickets"})

# Log event family -> category.
_EVENT_CATEGORY = (
    ("profile_lookup", "USER_PROFILE"),
    ("index_query", "SEARCH_INDEX_ENTRY"),
    ("audit_record", "SECURITY_AUDIT_LOG"),
    ("retained_order", "LEGAL_HOLD_RECORD"),
    ("connector_", DATA_FLOW),
    ("restore_", "BACKUP_ARCHIVE"),
    ("message_", "SUPPORT_MESSAGE"),
    ("attachment_", "SUPPORT_ATTACHMENT"),
    ("analytics_", "ANALYTICS_PROFILE"),
    ("export_download", "USER_EXPORT"),
)


def category_for_collection(collection: str, system: str = "") -> tuple[str, str]:
    qualified = f"{system}/{collection}"
    if qualified in COLLECTION_CATEGORY:
        return COLLECTION_CATEGORY[qualified], f"collection:{qualified}"
    if collection in COLLECTION_CATEGORY:
        return COLLECTION_CATEGORY[collection], f"collection:{collection}"
    return UNDETERMINED, f"unknown collection:{collection}"


# Resource namespace -> category, used only as a recorded fallback when the
# unit itself names no collection, record type or event family. Namespaces
# shared by two categories (support_, object_) are deliberately absent.
_NAMESPACE_CATEGORY = (
    ("audit_record_", "SECURITY_AUDIT_LOG"), ("data_flow_", DATA_FLOW), ("legal_hold_", "LEGAL_HOLD_RECORD"),
    ("account_", "USER_PROFILE"), ("search_", "SEARCH_INDEX_ENTRY"), ("analytics_", "ANALYTICS_PROFILE"),
    ("export_", "USER_EXPORT"), ("backup_", "BACKUP_ARCHIVE"), ("tombstone_", "ACCOUNT_TOMBSTONE"),
    ("marketing_", "MARKETING_PROFILE"),
)


def category_for_namespace(resource_id: str) -> tuple[str, str]:
    for prefix, category in _NAMESPACE_CATEGORY:
        if resource_id.startswith(prefix):
            return category, f"{WEAK} namespace:{prefix}"
    return UNDETERMINED, f"namespace without unique category:{resource_id.rsplit('_', 1)[0]}_"


def category_for_event(event: str, resource_id: str) -> tuple[str, str]:
    if event.startswith("support_ticket_read"):
        # A ticket readback shows requester fields only, like the tickets list.
        return "SUPPORT_MESSAGE", f"{WEAK} event:{event} (ticket record, same rule as the tickets list)"
    for prefix, category in _EVENT_CATEGORY:
        if event.startswith(prefix):
            return category, f"event:{event}"
    category, basis = category_for_namespace(resource_id)
    return category, f"event:{event} (no event family); {basis}"


_ATTACHMENT_FIELDS = frozenset({"file_name", "storage_class", "uploaded_by", "attachment_id", "file"})
_MESSAGE_FIELDS = frozenset({"message_excerpt", "message_text", "message"})


# Content that belongs to someone other than the subject (deletion_rules rule_05:
# "shared customer, agent, or order context"). On explicit categories this
# matched 54 SUPPORT_MESSAGE records and 0 SUPPORT_ATTACHMENT records.
SHARED_CONTEXT_RE = re.compile(
    r"\b(?:orders?|ORD-\d+|agents?|replied|reply|replies|thread|participants?|cc|colleagues?)\b", re.I)


def support_record_category(fields: Mapping[str, object]) -> tuple[str, str]:
    """SUPPORT_MESSAGE vs SUPPORT_ATTACHMENT from record content (Prompt 4 item 10).

    The rules distinguish a message carrying shared context (rule_05, REDACT)
    from an attachment belonging only to the subject (rule_06, DELETE):

    * message text with shared-context content (order, agent reply, thread,
      other participants) -> SUPPORT_MESSAGE, decided;
    * message text without such content -> SUPPORT_MESSAGE, [weak]: absence
      of a shared-context signal does not prove subject-only content (30
      explicit messages show no signal), and 7 of 48 cross-checkable records
      in this shape are explicit ``ticket_attachments`` elsewhere;
    * attachment fields only -> SUPPORT_ATTACHMENT, [weak];
    * anything else -> UNDETERMINED, reported.

    Text naming a second person is caught by the index as an attribution
    conflict (identifiers of two registered users on one resource).
    The index lets explicit evidence (collection, record_type, event) win.
    """
    present = {k for k, v in fields.items() if not is_null(v)}
    has_message = bool(present & _MESSAGE_FIELDS)
    has_file = bool(present & _ATTACHMENT_FIELDS) or any(
        isinstance(v, str) and v.lower().endswith((".pdf", ".png", ".jpg", ".zip")) for v in fields.values())
    if has_message and not has_file:
        text = " ".join(str(fields[k]) for k in sorted(present & _MESSAGE_FIELDS))
        m = SHARED_CONTEXT_RE.search(text)
        if m:
            return "SUPPORT_MESSAGE", f"content:shared context in message text ({m.group(0).lower()!r})"
        return "SUPPORT_MESSAGE", f"{WEAK} content:message text, no attachment fields, no shared-context signal"
    if has_file and not has_message:
        return "SUPPORT_ATTACHMENT", f"{WEAK} content:attachment fields, no message text"
    return UNDETERMINED, "content:support record with both or neither message and attachment fields"


# --------------------------------------------------------------------------
# Identifiers and PII
# --------------------------------------------------------------------------

USER_ID_RE = re.compile(r"^user_\d+$")
HASH_RE = re.compile(r"^[0-9a-fA-F]{64}$")
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$")
EMAIL_IN_TEXT_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

NULL_VALUES = frozenset({"", "null", "none", "nan"})

PII_FIELD_GROUPS = MappingProxyType({
    "name": frozenset({"full_name", "name", "display_name", "requester_name", "customer_name"}),
    "email": frozenset({"email", "requester_email", "owner_email", "customer_email", "uploaded_by"}),
    "phone": frozenset({"phone", "requester_phone", "owner_phone", "customer_phone"}),
    "email_hash": frozenset({"email_hash"}),
})
_PII_FIELD_TO_GROUP = MappingProxyType({f: g for g, fs in PII_FIELD_GROUPS.items() for f in fs})
PHONE_FIELDS = PII_FIELD_GROUPS["phone"]
FREE_TEXT_FIELDS = frozenset({"message_text", "message_excerpt", "message"})


def is_null(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in NULL_VALUES
    return False


def flatten(record: Mapping[str, object], prefix: str = "") -> dict[str, object]:
    """Flatten nested dicts (``document.email``); lists are kept as values."""
    out: dict[str, object] = {}
    for key, value in record.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flatten(value, name + "."))
        else:
            out[name] = value
    return out


def _leaf(name: str) -> str:
    return name.rsplit(".", 1)[-1]


def identifiers_in_fields(fields: Mapping[str, object]) -> tuple[IdentifierHit, ...]:
    """Every user_id / email / email_hash / phone value in the given fields."""
    hits: set[IdentifierHit] = set()
    for name, value in fields.items():
        if is_null(value) or not isinstance(value, str):
            continue
        text = value.strip()
        leaf = _leaf(name)
        if USER_ID_RE.match(text):
            hits.add(IdentifierHit(IdType.USER_ID, text, name))
        elif HASH_RE.match(text):
            hits.add(IdentifierHit(IdType.EMAIL_HASH, normalize_value(IdType.EMAIL_HASH, text), name))
        elif EMAIL_RE.match(text):
            hits.add(IdentifierHit(IdType.EMAIL, normalize_value(IdType.EMAIL, text), name))
        elif leaf in PHONE_FIELDS:
            digits = normalize_value(IdType.PHONE, text)
            if digits:
                hits.add(IdentifierHit(IdType.PHONE, digits, name))
        elif leaf in FREE_TEXT_FIELDS:
            for m in EMAIL_IN_TEXT_RE.finditer(text):
                hits.add(IdentifierHit(IdType.EMAIL, normalize_value(IdType.EMAIL, m.group(0)), f"{name}:text"))
    return tuple(sorted(hits))


def pii_in_fields(fields: Mapping[str, object]) -> frozenset[str] | None:
    """Which of name/email/phone/email_hash are non-null in a record.

    Returns None when the fields contain none of the PII field names and no
    free text, i.e. the unit does not show the record's identifying fields.
    The check is null-ness only: a value need not match the subject, and
    phone formatting is irrelevant.
    """
    seen_any = False
    present: set[str] = set()
    for name, value in fields.items():
        leaf = _leaf(name)
        group = _PII_FIELD_TO_GROUP.get(leaf)
        if group is not None:
            seen_any = True
            if not is_null(value):
                present.add(group)
        elif leaf in FREE_TEXT_FIELDS:
            seen_any = True
            if isinstance(value, str) and EMAIL_IN_TEXT_RE.search(value):
                present.add("email")
    return frozenset(present) if seen_any else None


def state_fields_of(fields: Mapping[str, object], keys: Iterable[str]) -> tuple[tuple[str, str], ...]:
    keyset = set(keys)
    return tuple(sorted((k, _text(v)) for k, v in fields.items() if _leaf(k) in keyset))


def _text(value: object) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


RECORD_STATE_KEYS = frozenset({
    "account_status", "enabled", "mode", "restore_allowed", "retention_until", "retained_until",
    "download_available", "expires_at", "last_delivery_status", "status_code", "event_code", "event_name",
    "storage_class", "retention_reason",
})


def record_state_hint(category: str, fields: Mapping[str, object]) -> StateHint:
    """State of a record that is listed in a capture: present, or a flow/restore state."""
    if category == DATA_FLOW and "enabled" in fields:
        return StateHint.FLOW_ACTIVE if _truthy(fields["enabled"]) else StateHint.FLOW_DISABLED
    if category == "BACKUP_ARCHIVE" and "restore_allowed" in fields:
        return StateHint.RESTORE_ALLOWED if _truthy(fields["restore_allowed"]) else StateHint.RESTORE_BLOCKED
    return StateHint.PRESENT


def _truthy(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes")


# --------------------------------------------------------------------------
# File ledger
# --------------------------------------------------------------------------


class FileStatus(str, Enum):
    PARSED = "PARSED"
    DEFERRED_TO_VLM = "DEFERRED_TO_VLM"
    FAILED = "FAILED"


@dataclass(frozen=True)
class UnresourcedMention:
    """Subject identifiers seen in a unit that names no resource ID."""

    source_id: str
    identifiers: tuple[IdentifierHit, ...]
    references: tuple[str, ...]  # document references (order / statement / ticket numbers)
    record_time: datetime
    locator: str


@dataclass(frozen=True)
class FileResult:
    file_id: str
    file_path: str
    parser: str
    status: FileStatus
    reason: str = ""
    content_sha256: str = ""
    observations: tuple[Observation, ...] = ()
    coverage: tuple[CoverageScope, ...] = ()
    lineage: tuple[LineageEdge, ...] = ()
    aliases: tuple[AliasLink, ...] = ()
    unresourced: tuple[UnresourcedMention, ...] = ()
    undecided_categories: tuple[str, ...] = ()  # locators of records whose category is UNDETERMINED
    line_status: tuple[tuple[int, str], ...] = ()  # logs only
    units: int = 0  # rows / records / lines read
    source_kind: str = ""  # SourceKind value of the detected schema / shape
    producer: str = ""  # model and prompt version for VLM-extracted files
    rejected_values: int = 0  # VLM values dropped by format validation
