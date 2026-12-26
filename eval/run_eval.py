"""Evaluation runner. Usage:
  python -m eval.run_eval --split dev --systems S0,S1,S2,S3 --models qwen2.5:7b-instruct
The test split refuses to run unless config/FROZEN exists (see docs/PREREGISTRATION.md, gate G5)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.crypto import get_passphrase
from src.manifest import write_manifest, corpus_hash, model_digest
from src.pipeline import SYSTEMS, Pipeline
from src.store import read_text_private, write_text_private
from src.utils import ROOT, config_hash, get_logger, load_config, rpath

from . import metrics as M

log = get_logger("eval")


def load_questions(cfg, split: str) -> list[dict]:
    p = rpath(cfg, "eval_dir") / "questions.jsonl"
    qs = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    return [q for q in qs if q.get("split") == split]

def questions_hash(qs: list[dict]) -> str:
    payload = json.dumps(qs, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()

def scoring_ranking(pipe: Pipeline, q: dict, res: dict, ks, system: str | None) -> list[dict]:
    """Chunks used for retrieval metrics. The answer only packs final_k chunks, so recall@10 computed from
    res["retrieved"] could never look past rank final_k. Re-rank to depth max(ks) with the same retriever settings
    (the top final_k are identical to what the system used). Keep retrieval.rerank_pool, dense_k and sparse_k >= max(ks)."""
    if system not in SYSTEMS:
        return [pipe.chunks[c] for c in res["retrieved"]]
    spec = SYSTEMS[system]
    return pipe.retriever.retrieve(q["question"], spec["mode"], spec["rerank"], final_k=max(ks))


def score_one(pipe: Pipeline, q: dict, res: dict, ks, checker, system: str | None = None) -> dict:
    gold = q.get("gold_evidence", [])
    retrieval_eligible = bool(q.get("retrieval_metrics_eligible", bool(gold))) and bool(gold)
    row = {"qid": q["id"], "type": q.get("type"), "answerable": q.get("answerable", True),
           "primary_eligible": bool(q.get("primary_eligible", True)),
           "retrieval_metrics_eligible": retrieval_eligible,
           "abstained": res["abstained"], "n_generated": res["n_generated"],
           "n_shown": len(res["shown"]), "coverage": M.coverage(len(res["shown"]), res["n_generated"]),
           "latency_total": res["latency"]["total"],
           "answered": float((not res["abstained"]) and len(res["shown"]) > 0),
           "parse_error": float(bool(res.get("parse_error"))),
           "n_repaired": res.get("n_repaired", 0),
           "repaired_rate": (res.get("n_repaired", 0) / len(res["shown"])) if res["shown"] else float("nan")}
    if retrieval_eligible:
        retrieved = scoring_ranking(pipe, q, res, ks, system)
        row.update(M.retrieval_metrics(retrieved, gold, ks))
    else:
        row.update({f"recall@{k}": float("nan") for k in ks})
        row.update({f"allgold@{k}": float("nan") for k in ks})
        row.update({"mrr": float("nan"), "ndcg@10": float("nan")})
    labels = [c.get("label") for c in res["claims"]]          # verifier labels BEFORE the abstention rule hides claims
    row.update({"n_supported": labels.count("Supported"), "n_contested": labels.count("Contested"),
                "n_unsupported": labels.count("Unsupported"), "n_insufficient": labels.count("Insufficient"),
                "truncated": float(bool(res.get("truncated")))})
    ev = {e["id"]: e for e in res["evidence"]}
    shown = [res["claims"][i] for i in res["shown"]]
    if checker is not None and shown:   # automatic citation metrics, independent NLI model, same premise builder
        row.update(M.citation_scores(shown, ev, checker.entails))
    # Fabrication on raw claims (before validators) so the validators' effect is measurable.
    raw = res["claims"] + res["dropped_claims"]
    row["fabrication_rate_raw"] = (sum(not c["validators"]["V1"] for c in raw) / len(raw)) if raw else float("nan")
    if q.get("conflict_sides"):
        row.update(M.conflict_scores(res, q["conflict_sides"]))
    return row



def _replace_with_retry(source: Path, target: Path, attempts: int = 5) -> bool:
    """Replace a checkpoint, tolerating short-lived Windows file locks."""
    for attempt in range(attempts):
        try:
            source.replace(target)
            return True
        except PermissionError:
            if attempt + 1 < attempts:
                time.sleep(0.5)
    return False


def _write_score_checkpoint(rows: list[dict], run_dir: Path) -> bool:
    """Keep the latest scores in .tmp even if scores.csv is temporarily locked."""
    tmp = run_dir / "scores.csv.tmp"
    pd.DataFrame(rows).to_csv(tmp, index=False)
    target = run_dir / "scores.csv"
    if not _replace_with_retry(tmp, target):
        log.warning("Could not replace scores.csv (possibly locked); latest scores remain in scores.csv.tmp")
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--systems", default="S0,S1,S2,S3,S3R")
    ap.add_argument("--models", default=None, help="comma-separated Ollama tags (default: config model)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-nli-metrics", action="store_true")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--determinism", type=int, default=0, help="T12: rerun first 10 questions N times, no cache")
    ap.add_argument("--tag", default="")
    ap.add_argument("--resume-dir", default=None, help="resume an existing run directory")
    ap.add_argument("--stop-after", default=None, help="stop after completing this system")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.split == "test":
        import hashlib
        marker_path = ROOT / "config" / "FROZEN_V2.json"
        if not marker_path.is_file():
            sys.exit("Refusing TEST: V2 freeze record config/FROZEN_V2.json is missing.")
        try:
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
            dataset_path = rpath(cfg, "eval_dir") / "questions.jsonl"
            config_path = Path(args.config) if args.config else ROOT / "config" / "config.win.topn.yaml"
            if not config_path.is_absolute():
                config_path = ROOT / config_path
            dataset_hash = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
            config_hash_value = hashlib.sha256(config_path.read_bytes()).hexdigest()
            if marker.get("dataset_sha256") != dataset_hash:
                sys.exit("Refusing TEST: deployed dataset hash does not match V2 freeze record.")
            if marker.get("config_sha256") != config_hash_value:
                sys.exit("Refusing TEST: configuration hash does not match V2 freeze record.")
            if marker.get("dataset_rows") != 112 or marker.get("test_questions") != 39:
                sys.exit("Refusing TEST: V2 freeze record has unexpected dataset counts.")
        except (OSError, ValueError, TypeError) as exc:
            sys.exit(f"Refusing TEST: invalid V2 freeze record: {exc}")
    if cfg.privacy.offline:
        from src.audit import block_network

        block_network()

    pw = get_passphrase() if cfg.privacy.encrypt_at_rest else None
    models = args.models.split(",") if args.models else [cfg.model]
    systems = args.systems.split(",")
    if args.stop_after is not None:
        if args.stop_after not in systems:
            sys.exit("--stop-after must name one of the requested systems")
        if len(models) != 1:
            sys.exit("--stop-after currently requires exactly one model")
    qs = load_questions(cfg, args.split)[:args.limit]
    q_hash = questions_hash(qs)

    if args.resume_dir:
        run_dir = Path(args.resume_dir)
        if not run_dir.is_absolute():
            run_dir = ROOT / run_dir
        run_dir = run_dir.resolve()

        manifest_path = run_dir / "manifest.json"
        if not run_dir.is_dir() or not manifest_path.is_file():
            sys.exit(f"Resume refused: run directory or manifest not found: {run_dir}")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        checks = {
            "split": manifest.get("split") == args.split,
            "systems": manifest.get("systems") == systems,
            "question_count": manifest.get("n_questions") == len(qs),
            "questions_hash": manifest.get("questions_hash") == q_hash,
            "config_hash": manifest.get("config_hash") == config_hash(cfg),
            "corpus_hash": manifest.get("corpus_hash") == corpus_hash(cfg),
            "models": set(manifest.get("llms", {})) == set(models),
        }
        stored_models = manifest.get("llms", {})
        current_models = {model: model_digest(model, cfg) for model in models}
        checks["model_identity"] = (
            all(value not in ("unknown", "server-reported: unknown") for value in current_models.values())
            and current_models == stored_models
        )
        failed = [name for name, passed in checks.items() if not passed]
        if failed:
            sys.exit("Resume refused; manifest mismatch: " + ", ".join(failed))
        log.info("Validated existing run for resume: %s", run_dir)
    else:
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + (f"-{args.tag}" if args.tag else "")
        run_dir = rpath(cfg, "runs_dir") / run_id
        write_manifest(cfg, run_dir, models, {
            "split": args.split, "systems": systems, "n_questions": len(qs), "questions_hash": q_hash
        })

    pipe = Pipeline(cfg, pw, use_cache=not args.no_cache)
    checker = None
    if not args.no_nli_metrics:
        from src.verify import Verifier

        chk = cfg.eval.nli_check_model
        if not chk or chk == cfg.verify.model:
            log.warning("CIRCULAR: citation metrics use the same NLI model as S3 (%s). "
                        "Set eval.nli_check_model to a different model and rely on the human audit.", cfg.verify.model)
            checker = pipe.verifier
        else:
            checker = Verifier(cfg, pipe.retriever.embedder, model=chk, label_order=cfg.eval.nli_check_label_order)

        if not args.resume_dir:
            write_manifest(cfg, run_dir, models, {
                "split": args.split, "systems": systems, "n_questions": len(qs), "questions_hash": q_hash,
                "citation_check_nli": chk or cfg.verify.model
            })

    # Recover the best available score checkpoint.
    rows = []
    if args.resume_dir:
        candidates = []
        for candidate in (run_dir / "scores.csv", run_dir / "scores.csv.tmp"):
            if candidate.is_file():
                frame = pd.read_csv(candidate)
                if not frame.empty:
                    candidates.append((len(frame), candidate.name, frame.to_dict("records")))
        if candidates:
            candidates.sort(key=lambda item: (item[0], item[1] == "scores.csv.tmp"))
            rows = candidates[-1][2]

    q_by_id = {str(q["id"]): q for q in qs}
    requested_pairs = {(model, system) for model in models for system in systems}
    score_qids = {pair: set() for pair in requested_pairs}

    for row in rows:
        pair = (str(row.get("model")), str(row.get("system")))
        if pair not in requested_pairs:
            sys.exit(f"Resume refused: unexpected score row for {pair}")
        qid = str(row.get("qid"))
        if qid not in q_by_id:
            sys.exit(f"Resume refused: score contains unknown question ID {qid}")
        if qid in score_qids[pair]:
            sys.exit(f"Resume refused: duplicate score for {pair}, question {qid}")
        score_qids[pair].add(qid)

    # Verify raw-output checkpoints against score checkpoints before skipping anything.
    raw_lines_by_pair = {}
    if args.resume_dir:
        for model, system in requested_pairs:
            filename = f"{system}__{model.replace(':', '_').replace('/', '_')}.jsonl"
            raw_path = run_dir / (filename + ".enc" if cfg.privacy.encrypt_at_rest else filename)
            lines = []
            raw_qids = set()

            if raw_path.is_file():
                content = read_text_private(raw_path, pw)
                lines = [line for line in content.splitlines() if line.strip()]
                for line in lines:
                    try:
                        item = json.loads(line)
                        qid = str(item["qid"])
                    except (json.JSONDecodeError, KeyError, TypeError):
                        sys.exit(f"Resume refused: invalid raw checkpoint line in {raw_path}")
                    if qid not in q_by_id:
                        sys.exit(f"Resume refused: unknown question ID {qid} in {raw_path}")
                    if qid in raw_qids:
                        sys.exit(f"Resume refused: duplicate raw output for {pair}, question {qid}")
                    raw_qids.add(qid)

            if raw_qids != score_qids[(model, system)]:
                sys.exit(
                    f"Resume refused: raw/score checkpoint mismatch for {system}/{model} "
                    f"(raw={len(raw_qids)}, scores={len(score_qids[(model, system)])}). "
                    "No evaluation was started."
                )
            raw_lines_by_pair[(model, system)] = lines

    for model in models:
        for system in systems:
            pair = (model, system)
            lines = raw_lines_by_pair.get(pair, [])
            completed = set(score_qids[pair])

            raw_name = f"{system}__{model.replace(':', '_').replace('/', '_')}.jsonl"
            raw_path = run_dir / raw_name
            raw_tmp = raw_path.with_name(raw_path.name + ".tmp")
            raw_final = raw_path.with_name(raw_path.name + ".enc") if cfg.privacy.encrypt_at_rest else raw_path

            pending = [q for q in qs if str(q["id"]) not in completed]
            if not pending:
                log.info("already complete %s / %s (%d questions)", system, model, len(completed))
                if args.stop_after == system:
                    log.info("Requested stopping point reached after %s; run is checkpointed.", system)
                    break
                continue
            log.info("resuming %s / %s: %d completed, %d remaining",
                     system, model, len(completed), len(pending))

            for q in pending:
                res = pipe.answer(q["question"], system, model)
                r = score_one(pipe, q, res, cfg.eval.ks, checker, system)
                r.update({"system": system, "model": model})
                rows.append(r)
                lines.append(json.dumps({"qid": q["id"], **res}, default=str))

                # Save raw evidence first; never leave a score without its raw result.
                written_tmp = write_text_private(raw_tmp, "\n".join(lines) + "\n", cfg, pw)
                if not _replace_with_retry(written_tmp, raw_final):
                    raise PermissionError(
                        f"Could not replace raw checkpoint {raw_final}; latest temporary file is {written_tmp}"
                    )

                if not _write_score_checkpoint(rows, run_dir):
                    raise PermissionError(
                        "Score checkpoint failed; latest scores remain in scores.csv.tmp. "
                        "Close any application locking scores.csv before resuming."
                    )
                completed.add(str(q["id"]))

            log.info("done %s / %s (%d questions)", system, model, len(completed))
            if args.stop_after == system:
                log.info("Requested stopping point reached after %s; run is checkpointed.", system)
                break

    if not _write_score_checkpoint(rows, run_dir):
        raise PermissionError("Final scores.csv checkpoint failed; close any application locking the file and retry.")

    if args.determinism and args.stop_after is None:
        det = {}
        for model in models:
            for system in systems:
                runs = []
                for _ in range(args.determinism):
                    p2 = Pipeline(cfg, pw, use_cache=False)
                    runs.append([p2.answer(q["question"], system, model)["markdown"] for q in qs[:10]])
                det[f"{system}/{model}"] = M.determinism_rate(runs)
        (run_dir / "determinism.json").write_text(json.dumps(det, indent=2))
        log.info("determinism (exact-match rate): %s", det)

    print(f"Run written to {run_dir}")
    print(f"Next: python -m eval.report --run {run_dir}")


if __name__ == "__main__":
    main()
