"""Facts read from ``system_activity.csv`` that the evidence index needs.

Activity rows are claims about operations; none of them is used as state
proof here. Three kinds of rows carry structure the index records:

* lineage: ``SYNC_RECORD`` "Active connector repopulated downstream resource
  X" (a data flow can recreate X) and ``RESTORE_BACKUP`` "Restore job
  repopulated downstream resource X" (a backup can recreate X);
* attribution: ``LINK_RESOURCE_IDENTITY`` rows link a resource to an email
  and a user_id (a catalog link, kept as an attribution-only observation);
* aliases: the same rows name a document reference in parentheses
  ("export_1842 (NST-2026-0718-1842)"), which ties a document that names
  no resource ID to the resource it describes.
"""

from __future__ import annotations

import re
from typing import Iterable

from audit.evidence.model import (
    AliasLink,
    LineageEdge,
    Observation,
    SourceKind,
    canonical_system,
    category_for_namespace,
    identifiers_in_fields,
)
from audit.io.loaders import ActivityEvent

_REPOPULATED = re.compile(r"repopulated downstream resource (?P<rid>\w+)")
_LINK = re.compile(
    r"(?:linked|confirmed) (?P<rid>\w+) \((?P<alias>[^)]+)\) (?:to|belongs only to) "
    r"(?P<email>\S+@\S+?) and (?P<user>user_\d+)")

_SUBJECT_ONLY_ATTACHMENT = re.compile(r"^Attachment catalog confirmed .* belongs only to .*no other subject is linked")

LINEAGE_KINDS ={"SYNC_RECORD": "connector_repopulated", "RESTORE_BACKUP": "restore_repopulated"}


def activity_facts(events: Iterable[ActivityEvent]):
    """Return (lineage edges, attribution observations, alias links, unparsed link rows)."""
    lineage: list[LineageEdge] = []
    observations: list[Observation] = []
    aliases: list[AliasLink] = []
    unparsed: list[str] = []
    for ev in events:
        if ev.event_type in LINEAGE_KINDS:
            m = _REPOPULATED.search(ev.details)
            if m:
                lineage.append(LineageEdge(ev.resource_id, m.group("rid"), LINEAGE_KINDS[ev.event_type],
                                           ev.activity_id, ev.event_time, "details"))
        elif ev.event_type == "LINK_RESOURCE_IDENTITY":
            m = _LINK.search(ev.details)
            if m is None or m.group("rid") != ev.resource_id:
                unparsed.append(ev.activity_id)
                continue
            if _SUBJECT_ONLY_ATTACHMENT.search(ev.details):
                # deletion_rules rule_06 condition: "Attachment belongs only to the deletion subject".
                category, basis = "SUPPORT_ATTACHMENT", "activity:attachment catalog, belongs only to one subject"
            else:
                category, basis = category_for_namespace(ev.resource_id)
            observations.append(Observation(
                source_id=ev.activity_id, source_kind=SourceKind.ACTIVITY,
                system_id=canonical_system(ev.resource_id, ev.target_system), copy="data_catalog",
                collection="LINK_RESOURCE_IDENTITY", resource_id=ev.resource_id, data_category=category,
                category_basis=basis,
                identifiers_found=identifiers_in_fields({"email": m.group("email"), "user_id": m.group("user")}),
                pii_fields_present=None, state_hint=None, state_fields=(),
                record_time=ev.event_time, manifest_time=ev.event_time, locator="details",
            ))
            alias = m.group("alias").strip()
            if alias != ev.resource_id:
                aliases.append(AliasLink(alias, ev.resource_id, ev.activity_id, ev.event_time))
    return tuple(lineage), tuple(observations), tuple(aliases), tuple(unparsed)
