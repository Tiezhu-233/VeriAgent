from dataclasses import dataclass


@dataclass(frozen=True)
class ClaimInput:
    claim_id: str
    text: str
    image_refs: tuple[str, ...] = ()
    as_of: str | None = None
    image_declared: bool = False
    image_readable: bool = False
    image_missing: bool = False


@dataclass(frozen=True)
class Reference:
    raw_label: str | None
    label: str | None
    reference_text: str
    annotation_source: str | None = None
    label_source: str = "label"
    mapping_version: str = "v2"


@dataclass(frozen=True)
class Record:
    claim: ClaimInput
    reference: Reference
    sources: tuple[dict, ...] = ()
