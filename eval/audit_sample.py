"""Two-annotator human citation audit on 24 matched DEV questions."""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from itertools import combinations
from pathlib import Path

import pandas as pd

from src.crypto import get_passphrase
from src.store import read_text_private
from src.utils import load_config
from . import stats


COMMON_QIDS = (
    "q003", "q005", "q006", "q010", "q011", "q012",
    "q013", "q014", "q016", "q017", "q018", "q022",
    "q026", "q027", "q028", "q033", "q050", "q054",
    "q055", "q057", "q074", "q085", "q114", "q118",
)

EXPECTED_COUNTS = {
    "S0": 43,
    "S1": 42,
    "S2": 42,
    "S3": 33,
    "S3R": 34,
}

VALID_LABELS = {"Supported", "Partly", "Unsupported", "Contradicted"}


def inter_annotator_agreement(annotator1_path: Path, annotator2_path: Path):
    a1 = pd.read_csv(annotator1_path, dtype={"audit_id": str})
    a2 = pd.read_csv(annotator2_path, dtype={"audit_id": str})

    required = {"audit_id", "claim", "cited_evidence", "label"}
    for name, df in (("Annotator 1", a1), ("Annotator 2", a2)):
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{name} sheet is missing columns: {sorted(missing)}")
        if df["audit_id"].isna().any() or df["audit_id"].duplicated().any():
            raise ValueError(f"{name} has missing or duplicate audit IDs.")

    if len(a1) != 194 or len(a2) != 194:
        raise ValueError(f"Expected 194 rows per annotator; found {len(a1)} and {len(a2)}.")

    merged = a1.merge(
        a2, on="audit_id", how="outer",
        suffixes=("_a1", "_a2"), indicator=True,
        validate="one_to_one"
    )
    if not merged["_merge"].eq("both").all():
        raise ValueError("Annotator sheets contain different audit IDs.")

    for col in ("claim", "cited_evidence"):
        left = merged[f"{col}_a1"].fillna("").astype(str)
        right = merged[f"{col}_a2"].fillna("").astype(str)
        if not left.equals(right):
            raise ValueError(f"Annotator sheets differ in {col}.")

    for col in ("label_a1", "label_a2"):
        merged[col] = merged[col].fillna("").astype(str).str.strip()
        invalid = sorted(set(merged[col]) - VALID_LABELS)
        if invalid:
            raise ValueError(f"Invalid labels in {col}: {invalid}")

    label_order = ["Supported", "Partly", "Unsupported", "Contradicted"]
    matrix = pd.crosstab(
        merged["label_a1"], merged["label_a2"]
    ).reindex(index=label_order, columns=label_order, fill_value=0)

    n = len(merged)
    observed = (merged["label_a1"] == merged["label_a2"]).mean()
    row_margins = matrix.sum(axis=1).to_numpy()
    col_margins = matrix.sum(axis=0).to_numpy()
    expected = sum(row_margins * col_margins) / (n * n)
    kappa = (observed - expected) / (1 - expected) if expected != 1 else float("nan")

    print("\nINTER-ANNOTATOR AGREEMENT")
    print(f"Claims: {n}")
    print(f"Exact agreement: {int((merged['label_a1'] == merged['label_a2']).sum())}/{n} ({observed:.4%})")
    print(f"Cohen's kappa: {kappa:.6f}")
    print("\nCONFUSION MATRIX (rows=Annotator 1; columns=Annotator 2)")
    print(matrix.to_string())

    disagreements = merged[merged["label_a1"] != merged["label_a2"]][
        ["audit_id", "label_a1", "label_a2"]
    ]
    print("\nDISAGREEMENTS")
    if disagreements.empty:
        print("None")
    else:
        print(disagreements.to_string(index=False))




def iter_claims(run: Path, pw):
    for f in sorted(list(run.glob("*.jsonl")) + list(run.glob("*.jsonl.enc"))):
        for line in read_text_private(f, pw).splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            ev = {e["id"]: e["text"] for e in r["evidence"]}
            for i in r["shown"]:
                c = r["claims"][i]
                cited = [ev[x] for x in c["evidence_ids"] if x in ev]
                yield {
                    "system": r["system"],
                    "model": r["model"],
                    "qid": str(r["qid"]),
                    "claim": c["text"],
                    "cited_texts": cited,
                }


def matched_claims(run: Path, pw):
    claims = [
        c for c in iter_claims(run, pw)
        if c["qid"] in COMMON_QIDS
    ]

    counts = Counter(c["system"] for c in claims)
    if dict(counts) != EXPECTED_COUNTS:
        raise ValueError(
            f"Matched claim counts differ from the frozen design. "
            f"Expected {EXPECTED_COUNTS}; found {dict(counts)}"
        )

    for system in EXPECTED_COUNTS:
        qids = {c["qid"] for c in claims if c["system"] == system}
        if qids != set(COMMON_QIDS):
            raise ValueError(
                f"{system} does not have claims on exactly the 24 common questions."
            )

    if len(claims) != 194:
        raise ValueError(f"Expected 194 matched claims; found {len(claims)}.")

    return claims


def export(run: Path, seed: int, cfg, pw):
    sheet_path = run / "audit_sheet.csv"
    key_path = run / "audit_key.csv"

    if sheet_path.exists() or key_path.exists():
        raise FileExistsError(
            "Audit output already exists. Refusing to overwrite it: "
            f"{sheet_path} or {key_path}"
        )

    claims = matched_claims(run, pw)
    random.Random(seed).shuffle(claims)

    sheet, key = [], []

    for k, c in enumerate(claims, start=1):
        audit_id = f"a{k:04d}"

        sheet.append({
            "audit_id": audit_id,
            "claim": c["claim"],
            "cited_evidence": "\n---\n".join(c["cited_texts"]),
            "label": "",
        })

        key.append({
            "audit_id": audit_id,
            "system": c["system"],
            "model": c["model"],
            "qid": c["qid"],
        })

    pd.DataFrame(sheet).to_csv(
        sheet_path, index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(key).to_csv(
        key_path, index=False, encoding="utf-8-sig"
    )

    print(f"Exported {len(sheet)} claims.")
    print("System counts:", dict(Counter(c["system"] for c in claims)))
    print(f"Blind annotation sheet: {sheet_path}")
    print(f"Private audit key: {key_path}")
    print("Annotate only the label column with:")
    print(", ".join(sorted(VALID_LABELS)))


def score(run: Path, sheet: Path, boot: int, annotator2: Path | None = None):
    if annotator2 is not None:
        inter_annotator_agreement(sheet, annotator2)
    key_path = run / "audit_key.csv"
    if not key_path.exists():
        raise FileNotFoundError(f"Private audit key not found: {key_path}")
    if not sheet.exists():
        raise FileNotFoundError(f"Annotation sheet not found: {sheet}")

    ann_sheet = pd.read_csv(sheet, dtype={"audit_id": str})
    key = pd.read_csv(key_path, dtype={"audit_id": str})

    required = {"audit_id", "claim", "cited_evidence", "label"}
    missing = required - set(ann_sheet.columns)
    if missing:
        raise ValueError(f"Annotation sheet is missing columns: {sorted(missing)}")

    blind_path = run / "audit_sheet.csv"
    if not blind_path.exists():
        raise FileNotFoundError(f"Original blind audit sheet not found: {blind_path}")
    blind = pd.read_csv(blind_path, dtype={"audit_id": str})
    blind_missing = required - set(blind.columns)
    if blind_missing:
        raise ValueError(f"Original blind sheet is missing columns: {sorted(blind_missing)}")
    if blind["audit_id"].isna().any() or blind["audit_id"].duplicated().any():
        raise ValueError("Original blind sheet has missing or duplicate audit IDs.")

    if len(blind) != 194:
        raise ValueError(f"Expected 194 rows in original blind sheet; found {len(blind)}.")

    annotated_check = ann_sheet.sort_values("audit_id").reset_index(drop=True)
    blind_check = blind.sort_values("audit_id").reset_index(drop=True)
    if not annotated_check["audit_id"].equals(blind_check["audit_id"]):
        raise ValueError("Annotation sheet and original blind sheet contain different audit IDs.")

    for col in ("claim", "cited_evidence"):
        annotated_text = annotated_check[col].fillna("").astype(str)
        blind_text = blind_check[col].fillna("").astype(str)
        if not annotated_text.equals(blind_text):
            raise ValueError(f"Annotation sheet has modified {col} text.")

    if ann_sheet["audit_id"].isna().any() or ann_sheet["audit_id"].duplicated().any():
        raise ValueError("Annotation sheet has missing or duplicate audit IDs.")

    if key["audit_id"].isna().any() or key["audit_id"].duplicated().any():
        raise ValueError("Private key has missing or duplicate audit IDs.")

    if len(ann_sheet) != 194 or len(key) != 194:
        raise ValueError(
            f"Expected 194 annotation rows and 194 key rows; "
            f"found {len(ann_sheet)} and {len(key)}."
        )

    ann = ann_sheet.merge(
        key, on="audit_id", how="outer",
        validate="one_to_one", indicator=True
    )

    if not ann["_merge"].eq("both").all():
        raise ValueError("Annotation sheet and private key contain different audit IDs.")

    ann = ann.drop(columns="_merge")
    ann["label"] = ann["label"].fillna("").astype(str).str.strip()

    invalid = sorted(set(ann["label"]) - VALID_LABELS)
    if invalid:
        raise ValueError(
            f"Missing or invalid labels: {invalid}. "
            f"Allowed labels: {sorted(VALID_LABELS)}"
        )

    counts = Counter(ann["system"])
    if dict(counts) != EXPECTED_COUNTS:
        raise ValueError(
            f"System counts do not match the audit design: {dict(counts)}"
        )

    question_rates = {}
    rows = []

    for system in EXPECTED_COUNTS:
        g = ann[ann["system"] == system].copy()

        if set(g["qid"]) != set(COMMON_QIDS):
            raise ValueError(f"{system} is missing one or more common questions.")

        g["bad"] = g["label"].isin(
            ["Unsupported", "Contradicted"]
        ).astype(float)

        g["partial_or_worse"] = g["label"].isin(
            ["Partly", "Unsupported", "Contradicted"]
        ).astype(float)

        by_q = (
            g.groupby("qid")
            .agg(
                bad=("bad", "mean"),
                partial_or_worse=("partial_or_worse", "mean"),
            )
            .reindex(COMMON_QIDS)
        )

        if by_q.isna().any().any():
            raise ValueError(f"Missing question-level observations for {system}.")

        question_rates[system] = by_q["bad"].to_numpy()

        mean, lo, hi = stats.bootstrap_ci(
            by_q["bad"].tolist(), n=boot, seed=42
        )
        partial_mean, partial_lo, partial_hi = stats.bootstrap_ci(
            by_q["partial_or_worse"].tolist(), n=boot, seed=42
        )

        category_counts = Counter(g["label"])
        row = {
            "system": system,
            "claims": len(g),
            "questions": len(by_q),
        }

        for label in ("Supported", "Partly", "Unsupported", "Contradicted"):
            row[f"{label.lower()}_n"] = category_counts[label]
            row[f"{label.lower()}_pct"] = round(
                100 * category_counts[label] / len(g), 1
            )

        row["unsupported_contradicted_rate"] = round(mean, 3)
        row["primary_ci95"] = f"[{lo:.3f}, {hi:.3f}]"
        row["partial_or_worse_rate"] = round(partial_mean, 3)
        row["partial_or_worse_ci95"] = (
            f"[{partial_lo:.3f}, {partial_hi:.3f}]"
        )
        rows.append(row)

    print("\nHUMAN CITATION AUDIT - QUESTION-WEIGHTED RESULTS")
    print(pd.DataFrame(rows).to_string(index=False))

    print("\nPAIRED COMPARISONS - PRIMARY OUTCOME")
    print("Difference is second system minus first system.")
    comparisons = []

    for a, b in combinations(EXPECTED_COUNTS, 2):
        result = stats.paired_bootstrap(
            question_rates[a], question_rates[b], n=boot, seed=42
        )
        comparisons.append({
            "comparison": f"{b} - {a}",
            **result,
        })

    adjusted = stats.holm([x["p"] for x in comparisons])

    comparison_rows = []
    for result, p_holm in zip(comparisons, adjusted):
        comparison_rows.append({
            "comparison": result["comparison"],
            "difference": round(result["diff"], 3),
            "ci95": f"[{result['lo']:.3f}, {result['hi']:.3f}]",
            "permutation_p": ("<0.0001" if result["p"] < 0.0001 else f"{result['p']:.4f}"),
            "holm_p": round(p_holm, 4),
            "questions": result["n"],
        })

    print(pd.DataFrame(comparison_rows).to_string(index=False))
    print("\nBootstrap resamples:", boot)
    print("Sign-flip permutations per comparison: 100000")
    if annotator2 is not None:
        print("Inter-annotator agreement was calculated above using both independent annotation sheets.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "score"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sheet", default=None)
    ap.add_argument("--annotator2", default=None, help="Original Annotator 2 sheet; --sheet is Annotator 1/final sheet")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()

    if a.boot < 1:
        ap.error("--boot must be at least 1")

    cfg = load_config(a.config)
    run = Path(a.run)

    if a.cmd == "export":
        pw = get_passphrase() if cfg.privacy.encrypt_at_rest else None
        export(run, a.seed, cfg, pw)
    else:
        if not a.sheet:
            ap.error("score requires --sheet audit_sheet_annotated.csv")
        score(run, Path(a.sheet), a.boot, Path(a.annotator2) if a.annotator2 else None)


if __name__ == "__main__":
    main()
