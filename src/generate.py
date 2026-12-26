"""S7. Generation: claim-form (structured output) and baseline (free text with [S#] citations)."""
from __future__ import annotations

import json
import re

from .utils import ROOT, OutputCache, rpath, split_sentences

CLAIM_SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {"type": "array", "items": {"type": "object", "properties": {
            "text": {"type": "string"},
            "evidence_ids": {"type": "array", "items": {"type": "string"}}},
            "required": ["text", "evidence_ids"]}},
        "insufficient_evidence": {"type": "boolean"}},
    "required": ["claims", "insufficient_evidence"]}

_CITE = re.compile(r"\[(S\d+)\]")


def _prompt(cfg, name: str) -> str:
    return (rpath(cfg, "prompts_dir") / name).read_text(encoding="utf-8").strip()


def _messages(cfg, system_file: str, question: str, evidence_text: str):
    user = _prompt(cfg, "user_template.txt").format(evidence=evidence_text, question=question)
    return [{"role": "system", "content": _prompt(cfg, system_file)},
            {"role": "user", "content": user}]



def fit_evidence_context(cfg, question, evidence, system_file):
    """Trim lowest-ranked evidence until the exact llama.cpp prompt fits its context."""
    evidence = list(evidence)
    if str(cfg.get("backend", "ollama")).lower() != "llamacpp":
        from .pack import render_evidence
        return evidence, render_evidence(evidence)

    import urllib.request
    from .pack import render_evidence

    lc = cfg.get("llamacpp", {}) or {}
    base = str(lc.get("url", "http://127.0.0.1:8080")).rstrip("/")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    timeout = float(lc.get("timeout", 900))

    def post_json(endpoint, payload):
        req = urllib.request.Request(
            base + endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with opener.open(req, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    try:
        props_req = urllib.request.Request(base + "/props")
        with opener.open(props_req, timeout=5) as response:
            props = json.loads(response.read().decode("utf-8"))
        context_size = int(
            (props.get("default_generation_settings") or {}).get("n_ctx") or 0
        )
        if context_size <= 0:
            raise ValueError("llama.cpp /props did not report a valid n_ctx")

        gen = cfg.get("generation", {}) or {}
        output_budget = int(gen.get("num_predict", 800))
        if system_file != "system_baseline.txt":
            retries = int(gen.get("parse_retries", 1))
            factor = float(gen.get("retry_factor", 2))
            for _ in range(retries):
                output_budget = int(output_budget * factor)

        while True:
            evidence_text = render_evidence(evidence)
            messages = _messages(cfg, system_file, question, evidence_text)
            rendered = post_json(
                "/apply-template",
                {"messages": messages, "add_generation_prompt": True},
            )["prompt"]
            token_count = len(post_json("/tokenize", {"content": rendered})["tokens"])

            if token_count + output_budget + 64 <= context_size:
                return evidence, evidence_text

            if not evidence:
                raise RuntimeError(
                    f"Question prompt alone needs {token_count} tokens; "
                    f"{output_budget} output tokens and 64 safety tokens "
                    f"do not fit llama.cpp context size {context_size}."
                )

            evidence.pop()

    except Exception as exc:
        raise RuntimeError(f"Exact llama.cpp context check failed: {exc}") from exc

def _chat_ollama(cfg, model, messages, fmt, options) -> str:
    import ollama

    resp = ollama.chat(model=model, messages=messages, format=fmt, options=options)
    return resp["message"]["content"]


def _chat_llamacpp(cfg, model, messages, fmt, num_predict=None) -> str:
    """llama.cpp `llama-server` (OpenAI-compatible). Context size is set when the server starts (-c).
    Uses only the standard library; the proxy handler is emptied so Windows system proxies never see
    the localhost request."""
    import urllib.request

    lc = cfg.get("llamacpp", {}) or {}
    url = str(lc.get("url", "http://127.0.0.1:8080")).rstrip("/") + "/v1/chat/completions"
    body = {"model": model, "messages": messages, "temperature": cfg.temperature, "seed": cfg.seed,
            "max_tokens": num_predict or cfg.generation.num_predict, "stream": False}
    if cfg.get("generation", {}).get("repeat_penalty"):
        body["repeat_penalty"] = float(cfg.generation.repeat_penalty)   # e.g. 1.1; optional, off by default
    if fmt:
        body["response_format"] = {"type": "json_schema",
                                   "json_schema": {"name": "output", "strict": True, "schema": fmt}}
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=float(lc.get("timeout", 900))) as r:
            return json.loads(r.read().decode("utf-8"))["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as e:
        error_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"llama.cpp HTTP {e.code}: {error_body}") from e


_IDENT: dict[str, str] = {}


def server_identity(cfg) -> str:
    """What llama-server has actually loaded (model file + context size), asked from the server itself.
    Used in the output-cache key and the run manifest, because `model` in the config is only a label and
    swapping the .gguf (e.g. 1.5B -> 3B) must never return the old model's cached answers."""
    import urllib.request

    base = str((cfg.get("llamacpp", {}) or {}).get("url", "http://127.0.0.1:8080")).rstrip("/")
    if base in _IDENT:
        return _IDENT[base]
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    ident = "unknown"
    for path in ("/props", "/v1/models"):
        try:
            with opener.open(base + path, timeout=5) as r:
                d = json.loads(r.read().decode("utf-8"))
        except Exception:
            continue
        if path == "/props":
            mp = d.get("model_path") or d.get("model_alias")
            n_ctx = (d.get("default_generation_settings") or {}).get("n_ctx")
            if mp:
                ident = f"{mp}|n_ctx={n_ctx}"
        else:
            m = (d.get("data") or [{}])[0]
            meta = m.get("meta") or {}
            if m.get("id"):
                ident = f"{m['id']}|params={meta.get('n_params')}|size={meta.get('size')}"
        if ident != "unknown":
            break
    if ident != "unknown":
        _IDENT[base] = ident
    return ident


def _chat(cfg, model, messages, fmt, cache: OutputCache, num_predict=None) -> str:
    backend = str(cfg.get("backend", "ollama")).lower()
    options = {"temperature": cfg.temperature, "seed": cfg.seed, "num_ctx": cfg.num_ctx,
               "num_predict": num_predict or cfg.generation.num_predict}
    ident = server_identity(cfg) if backend == "llamacpp" else ""
    key = cache.key(backend, model, ident, messages, options, fmt)
    hit = cache.get(key)
    if hit is not None:
        return hit
    if backend == "llamacpp":
        text = _chat_llamacpp(cfg, model, messages, fmt, num_predict)
    elif backend == "ollama":
        text = _chat_ollama(cfg, model, messages, fmt, options)
    else:
        raise ValueError(f"unknown backend: {backend!r} (use 'ollama' or 'llamacpp')")
    cache.set(key, text)
    return text


def _claims_from(items) -> list[dict]:
    """Normalise claim objects and drop exact repeats (same text and same citations): a small model that falls into
    a repetition loop otherwise inflates the claim counts and every claim-level rate."""
    out, seen = [], set()
    for c in items:
        if isinstance(c, dict) and str(c.get("text", "")).strip():
            ids = c.get("evidence_ids", [])
            ids = ids if isinstance(ids, list) else [ids]
            claim = {"text": str(c["text"]).strip(), "evidence_ids": [str(x) for x in ids]}
            key = (" ".join(claim["text"].lower().split()), tuple(claim["evidence_ids"]))
            if key not in seen:
                seen.add(key)
                out.append(claim)
    return out


def _salvage_claims(raw: str) -> list[dict]:
    """Complete claim objects from a JSON answer cut off by the token limit (nothing is invented)."""
    m = re.search(r'"claims"\s*:\s*\[', raw)
    if not m:
        return []
    dec, i, items = json.JSONDecoder(), m.end(), []
    while True:
        while i < len(raw) and raw[i] in " \t\r\n,":
            i += 1
        if i >= len(raw) or raw[i] != "{":
            break
        try:
            obj, i = dec.raw_decode(raw, i)
        except json.JSONDecodeError:
            break
        items.append(obj)
    return _claims_from(items)


def generate_claims(cfg, model, question, evidence_text, cache) -> dict:
    """Structured claims. A truncated or invalid JSON answer is retried with a larger token budget
    (generation.parse_retries, default 1; generation.retry_factor, default 2). If that also fails, complete claims
    are salvaged from the cut-off text (result['truncated']=True); only if nothing is usable is it a parse_error."""
    # the claims prompt is selectable (config key `claims_prompt`) so prompt variants can be compared as ablations
    msgs = _messages(cfg, str(cfg.get("claims_prompt", "system_claims.txt")), question, evidence_text)
    gen = cfg.get("generation", {}) or {}
    retries, factor = int(gen.get("parse_retries", 1)), float(gen.get("retry_factor", 2))
    budget = int(gen.get("num_predict", 800))
    raw, attempt = _chat(cfg, model, msgs, CLAIM_SCHEMA, cache), 0
    while True:
        try:
            data = json.loads(raw)
            return {"claims": _claims_from(data.get("claims", [])),
                    "insufficient_evidence": bool(data.get("insufficient_evidence")), "raw": raw, "retries": attempt}
        except (json.JSONDecodeError, AttributeError, TypeError):
            pass
        if attempt >= retries:
            break
        attempt += 1
        budget = int(budget * factor)
        raw = _chat(cfg, model, msgs, CLAIM_SCHEMA, cache, num_predict=budget)
    salvaged = _salvage_claims(raw)
    if salvaged:
        return {"claims": salvaged, "insufficient_evidence": False, "raw": raw, "truncated": True, "retries": attempt}
    return {"claims": [], "insufficient_evidence": True, "raw": raw, "parse_error": True, "retries": attempt}


def generate_baseline(cfg, model, question, evidence_text, cache) -> dict:
    """S0/S1: free text; sentences become claims so metrics are comparable across systems."""
    raw = _chat(cfg, model, _messages(cfg, "system_baseline.txt", question, evidence_text), None, cache)
    claims = []
    for sent in split_sentences(raw):
        ids = list(dict.fromkeys(_CITE.findall(sent)))
        text = _CITE.sub("", sent).strip()
        if text:
            claims.append({"text": text, "evidence_ids": ids})
    return {"claims": claims, "insufficient_evidence": False, "raw": raw}