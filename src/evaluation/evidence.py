from src.agent.evidence import date_allowed
from src.data.manifest import fingerprint


def audit_evidence(result, snapshots, as_of=None, annotations=None):
    citations = result["citations"]
    reports = []
    for c in citations:
        body = snapshots.get(c["snapshot_id"])
        reports.append(
            {
                "id": c["evidence_id"],
                "exists": body is not None,
                "span": bool(
                    body
                    and fingerprint(body) == c["snapshot_id"]
                    and 0 <= c["start"] < c["end"] <= len(body)
                    and body[c["start"] : c["end"]] == c["quote"]
                ),
                "time": date_allowed(c.get("published_at"), as_of),
                "origin": c["origin_group"],
                "semantic_support": (annotations or {}).get(c["evidence_id"]),
            }
        )
    return {"citations": reports, "independent_groups": len({r["origin"] for r in reports})}
