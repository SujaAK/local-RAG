import argparse
import json
import random
from collections import Counter
from pathlib import Path

import pandas as pd

SYSTEMS = ["S0", "S1", "S2", "S3", "S3R"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    run = Path(args.run)
    sheet_path = run / "TEST_audit_sheet.csv"
    key_path = run / "TEST_audit_key.csv"

    if sheet_path.exists() or key_path.exists():
        raise FileExistsError("TEST audit files already exist; refusing to overwrite.")

    records = []
    qid_sets = {}

    for system in SYSTEMS:
        files = list(run.glob(f"{system}__*.jsonl"))
        if len(files) != 1:
            raise ValueError(f"Expected exactly one JSONL for {system}; found {len(files)}.")

        rows = [json.loads(line) for line in files[0].read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(rows) != 42:
            raise ValueError(f"{system}: expected 42 questions, found {len(rows)}.")

        qid_sets[system] = {str(r["qid"]) for r in rows}

        for r in rows:
            evidence = {e["id"]: e["text"] for e in r["evidence"]}
            for index in r["shown"]:
                claim = r["claims"][index]
                cited = [evidence[eid] for eid in claim["evidence_ids"] if eid in evidence]
                records.append({
                    "system": system,
                    "model": r["model"],
                    "qid": str(r["qid"]),
                    "claim": claim["text"],
                    "cited_evidence": "\n---\n".join(cited),
                })

    if any(qids != qid_sets[SYSTEMS[0]] for qids in qid_sets.values()):
        raise ValueError("The five systems do not contain identical TEST question IDs.")

    expected = {"S0": 74, "S1": 88, "S2": 66, "S3": 9, "S3R": 31}
    counts = Counter(r["system"] for r in records)
    if dict(counts) != expected:
        raise ValueError(f"Claim counts differ from inspected run: {dict(counts)}")

    random.Random(args.seed).shuffle(records)

    sheet, key = [], []
    for i, record in enumerate(records, start=1):
        audit_id = f"t{i:04d}"
        sheet.append({
            "audit_id": audit_id,
            "claim": record["claim"],
            "cited_evidence": record["cited_evidence"],
            "label": "",
        })
        key.append({
            "audit_id": audit_id,
            "system": record["system"],
            "model": record["model"],
            "qid": record["qid"],
        })

    pd.DataFrame(sheet).to_csv(sheet_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(key).to_csv(key_path, index=False, encoding="utf-8-sig")

    print(f"Exported {len(sheet)} claims across {len(qid_sets[SYSTEMS[0]])} TEST questions.")
    print("System claim counts:", dict(counts))
    print("Blind annotation sheet:", sheet_path)
    print("Private audit key:", key_path)
    print("Allowed labels: Supported, Partly, Unsupported, Contradicted")

if __name__ == "__main__":
    main()
