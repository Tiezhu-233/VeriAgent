window.veriAgentCases = [
  {
    "id": "archive",
    "claim": "The archive opened in 2018.",
    "steps": [
      {
        "event": "search_attempts",
        "tool": "replay",
        "outcome": "ok",
        "ms": 0.004
      },
      {
        "event": "fetch_attempts",
        "tool": "replay",
        "outcome": "ok",
        "ms": 0.003
      },
      {
        "event": "model",
        "tool": "generate",
        "outcome": "ok",
        "ms": 0.026
      }
    ],
    "raw": "True",
    "status": "resolved",
    "reason": "evidence_sufficient",
    "verdict": "True",
    "citations": [
      {
        "evidence_id": "ec7d27bb63b1a1efa",
        "quote": "The archive opened its doors on 3 May 2018.",
        "subclaim_id": "main",
        "snapshot_id": "90e24708eaeef6a442e4bd676709421010a0136631f44d06bcfc334d55af2913",
        "source_id": "s605340921e5f",
        "url": "https://archive.example.org/history",
        "start": 0,
        "end": 43,
        "published_at": "2020-05-02",
        "origin_group": "https://archive.example.org/history",
        "call_id": 1,
        "kind": "passage"
      }
    ],
    "missing": []
  },
  {
    "id": "missing",
    "claim": "The archive opened in 2018.",
    "steps": [
      {
        "event": "search_attempts",
        "tool": "replay",
        "outcome": "empty",
        "ms": 0.002
      },
      {
        "event": "model",
        "tool": "generate",
        "outcome": "ok",
        "ms": 0.015
      },
      {
        "event": "model",
        "tool": "generate",
        "outcome": "ok",
        "ms": 0.012
      }
    ],
    "raw": "True",
    "status": "insufficient_evidence",
    "reason": "missing_citations",
    "verdict": "Unverifiable",
    "citations": [],
    "missing": [
      "A visible passage supporting the claim"
    ]
  },
  {
    "id": "timeout",
    "claim": "The archive opened in 2018.",
    "steps": [
      {
        "event": "search_attempts",
        "tool": "replay",
        "outcome": "error",
        "ms": 0.004
      }
    ],
    "raw": null,
    "status": "failed",
    "reason": "provider_timeout",
    "verdict": null,
    "citations": [],
    "missing": []
  },
  {
    "id": "six",
    "claim": "Local flood statistics",
    "steps": [
      {
        "event": "search_attempts",
        "tool": "replay",
        "outcome": "ok",
        "ms": 0.002
      },
      {
        "event": "fetch_attempts",
        "tool": "replay",
        "outcome": "ok",
        "ms": 0.002
      },
      {
        "event": "fetch_attempts",
        "tool": "replay",
        "outcome": "ok",
        "ms": 0.002
      },
      {
        "event": "fetch_attempts",
        "tool": "replay",
        "outcome": "ok",
        "ms": 0.002
      },
      {
        "event": "model",
        "tool": "generate",
        "outcome": "ok",
        "ms": 0.018
      },
      {
        "event": "replan",
        "tool": "",
        "outcome": "missing_fact",
        "ms": 0
      },
      {
        "event": "search_attempts",
        "tool": "replay",
        "outcome": "ok",
        "ms": 0.002
      },
      {
        "event": "fetch_attempts",
        "tool": "replay",
        "outcome": "ok",
        "ms": 0.002
      },
      {
        "event": "fetch_attempts",
        "tool": "replay",
        "outcome": "ok",
        "ms": 0.002
      },
      {
        "event": "fetch_attempts",
        "tool": "replay",
        "outcome": "ok",
        "ms": 0.002
      },
      {
        "event": "model",
        "tool": "generate",
        "outcome": "ok",
        "ms": 0.019
      }
    ],
    "raw": "False",
    "status": "resolved",
    "reason": "evidence_sufficient",
    "verdict": "False",
    "citations": [
      {
        "evidence_id": "e46d2c5df171d4678",
        "quote": "The official flood statistics contradict the local count.",
        "subclaim_id": "main",
        "snapshot_id": "eb8c3a7feb59fd771cc81988bb9ce45464015e3f4231a86f3517e3ec79e40340",
        "source_id": "s0b89ce9e3799",
        "url": "https://records.example.org/report",
        "start": 0,
        "end": 57,
        "published_at": null,
        "origin_group": "https://records.example.org/report",
        "call_id": 2,
        "kind": "passage"
      }
    ],
    "missing": []
  },
  {
    "id": "photo",
    "claim": "This photo was taken during the July 2025 flood in City A.",
    "steps": [
      {
        "event": "vision",
        "tool": "verify_image",
        "outcome": "observed",
        "ms": 0
      },
      {
        "event": "model",
        "tool": "generate",
        "outcome": "ok",
        "ms": 0.019
      }
    ],
    "raw": "False",
    "status": "resolved",
    "reason": "evidence_sufficient",
    "verdict": "False",
    "citations": [
      {
        "evidence_id": "e7cdf0ecfa3fa3602",
        "quote": "The archive published this same image on 2 April 2023.",
        "subclaim_id": "main",
        "snapshot_id": "5d79ff2909b32ae93085cee102671aafb786562b4bd3a8329374bfb3040cb3d2",
        "source_id": "s70eef7d16517",
        "url": "https://museum.example.org/2023/exhibit",
        "start": 0,
        "end": 54,
        "published_at": "2023-04-02",
        "origin_group": "https://museum.example.org/2023/exhibit",
        "call_id": 1,
        "kind": "image_provenance"
      }
    ],
    "missing": []
  }
];
