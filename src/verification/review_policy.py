"""Disclosure-conditioned and strict review policies over validated evidence.

No signing, inference, manifest parsing, or experiment-side reference lookup.
The caller supplies already validated chain, reference and geometry gate states.
"""
from __future__ import annotations

MODES = {"disclosure-conditioned", "strict"}
EVIDENCE_STATES = {
    "message-detected", "region-removed", "signal-suppressed", "silent-other",
    "no-reference", "not-evaluated-untrusted-geometry",
    "not-evaluated-invalid-geometry",
}
LINEAGE_STATES = {
    "current", "ancestor", "fresh-root", "discontinuity", "invalid-chain", "no-manifest",
}
REFERENCE_STATES = {"signed-current", "signed-ancestor", "no-reference"}
SEMANTIC_STATES = {"ai-disclosed-in-chain", "no-ai-disclosure-in-chain", "unknown"}
GEOMETRY_STATES = {"accepted", "not-applicable", "reject-invalid", "reject-missing"}
TRUST_STATES = {"trusted", "not-applicable", "review-untrusted", "schema-rejected", "not-reached"}
LOSS_STATES = {"region-removed", "signal-suppressed"}


def decide_review_policy(
    *, lineage: str, reference: str, evidence: str, semantics: str,
    mode: str = "disclosure-conditioned", manifest_valid: bool = True,
    geometry_gate: str = "not-applicable", geometry_trust_gate: str = "not-applicable",
) -> dict[str, object]:
    """Keep input failures and evidence separate from the review decision.

    AI disclosure never bypasses lineage/reference/schema/authorization gates.
    An unknown disclosure state is not silently equated to honest disclosure.
    The policy does not establish that every source claim is semantically true.
    """
    for name, value, allowed in (
        ("mode", mode, MODES), ("lineage", lineage, LINEAGE_STATES),
        ("reference", reference, REFERENCE_STATES), ("evidence", evidence, EVIDENCE_STATES),
        ("semantics", semantics, SEMANTIC_STATES), ("geometry_gate", geometry_gate, GEOMETRY_STATES),
        ("geometry_trust_gate", geometry_trust_gate, TRUST_STATES),
    ):
        if value not in allowed:
            raise ValueError(f"unsupported {name}: {value!r}")
    if type(manifest_valid) is not bool:
        raise TypeError("manifest_valid must be bool")

    if lineage == "discontinuity":
        verdict = "discontinuity"
    elif lineage == "no-manifest":
        verdict = "no-reference"
    elif lineage == "invalid-chain" or not manifest_valid:
        verdict = "invalid-chain"
    elif (geometry_gate in {"reject-invalid", "reject-missing"}
          or geometry_trust_gate == "schema-rejected"
          or evidence == "not-evaluated-invalid-geometry"):
        verdict = "geometry-rejected"
    elif reference == "no-reference" or evidence == "no-reference":
        verdict = "no-reference"
    elif (geometry_trust_gate == "review-untrusted"
          or evidence == "not-evaluated-untrusted-geometry"):
        verdict = "review-untrusted-geometry"
    elif geometry_trust_gate == "not-reached":
        raise ValueError("pixel policy cannot run before geometry trust gate")
    elif semantics == "unknown":
        verdict = "review-unknown-disclosure"
    elif evidence == "message-detected":
        verdict = ("consistent-synthetic" if semantics == "ai-disclosed-in-chain"
                   else "integrity-clash")
    elif evidence in LOSS_STATES:
        if mode == "disclosure-conditioned" and semantics == "ai-disclosed-in-chain":
            verdict = "ai-disclosed-evidence-loss"
        else:
            verdict = ("review-evidence-removal" if evidence == "region-removed"
                       else "review-signal-suppression")
    else:
        verdict = "silent-other"

    return {
        "mode": mode, "evidence": evidence, "policy_verdict": verdict,
        "evidence_anomaly": evidence in LOSS_STATES,
        "requires_review": verdict.startswith("review-"),
        "source_conflict": verdict == "integrity-clash",
    }
