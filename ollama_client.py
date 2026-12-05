"""Thin client for the Ollama HTTP API."""
import json
import os

import requests

BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://ollama:11434").rstrip("/")
DEFAULT_MODEL = os.environ.get("DEFAULT_MODEL", "qwen3.5:4b")

SCORE_SCHEMA = {
    "type": "object",
    "properties": {
        "company_name": {"type": "string"},
        "stock_code": {"type": "string"},
        "overall_score": {"type": "integer", "minimum": 0, "maximum": 100},
        "sub_scores": {
            "type": "object",
            "properties": {
                "profitability": {"type": "integer", "minimum": 0, "maximum": 100},
                "financial_health": {"type": "integer", "minimum": 0, "maximum": 100},
                "governance_risk": {"type": "integer", "minimum": 0, "maximum": 100},
                "growth": {"type": "integer", "minimum": 0, "maximum": 100},
            },
            "required": ["profitability", "financial_health", "governance_risk", "growth"],
        },
        "key_strengths": {"type": "array", "items": {"type": "string"}},
        "risk_flags": {"type": "array", "items": {"type": "string"}},
        "reasoning_summary": {"type": "string"},
    },
    "required": ["company_name", "stock_code", "overall_score", "sub_scores",
                 "key_strengths", "risk_flags", "reasoning_summary"],
}


def check_connection():
    """Returns (ok, message)."""
    try:
        r = requests.get(f"{BASE_URL}/api/tags", timeout=5)
        r.raise_for_status()
        return True, "Connected"
    except Exception as e:  # noqa: BLE001
        return False, str(e)


def list_models():
    try:
        r = requests.get(f"{BASE_URL}/api/tags", timeout=5)
        r.raise_for_status()
        return sorted(m["name"] for m in r.json().get("models", []))
    except Exception:  # noqa: BLE001
        return []


def model_installed(name, installed=None):
    installed = installed if installed is not None else list_models()
    return name in installed or f"{name}:latest" in installed


def pull_model(name):
    """Generator yielding (status, fraction_or_None) while downloading."""
    with requests.post(f"{BASE_URL}/api/pull", json={"model": name, "stream": True},
                       stream=True, timeout=(10, 600)) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            d = json.loads(line)
            if "error" in d:
                raise RuntimeError(d["error"])
            frac = None
            if d.get("total"):
                frac = min(1.0, d.get("completed", 0) / d["total"])
            yield d.get("status", ""), frac


def _post_chat(payload, timeout):
    return requests.post(f"{BASE_URL}/api/chat", json=payload, timeout=timeout)


def score_report(report_text, system_prompt, rubric_prompt, model, temperature=0.0,
                 seed=42, num_ctx=16384, timeout=1800):
    """Ask the model to score a report; returns a parsed dict (schema-enforced)."""
    payload = {
        "model": model,
        "stream": False,
        "format": SCORE_SCHEMA,
        "think": False,  # skip reasoning traces for qwen3-style models: faster, valid JSON
        "options": {"temperature": temperature, "seed": int(seed), "num_ctx": int(num_ctx)},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"{rubric_prompt}\n\n===== 财务报告 / REPORT =====\n{report_text}"},
        ],
    }
    r = _post_chat(payload, timeout)
    if r.status_code == 400 and "think" in r.text.lower():
        payload.pop("think")  # model doesn't support the think flag
        r = _post_chat(payload, timeout)
    if r.status_code != 200:
        raise RuntimeError(f"Ollama error {r.status_code}: {r.text[:300]}")
    content = r.json()["message"]["content"]
    return normalize(json.loads(content))


def normalize(d):
    """Make sure the result has every expected key with sane types."""
    def to_int(v):
        try:
            return max(0, min(100, int(round(float(v)))))
        except (TypeError, ValueError):
            return 0
    sub = d.get("sub_scores") or {}
    return {
        "company_name": str(d.get("company_name", "")),
        "stock_code": str(d.get("stock_code", "")),
        "overall_score": to_int(d.get("overall_score")),
        "sub_scores": {k: to_int(sub.get(k)) for k in
                       ("profitability", "financial_health", "governance_risk", "growth")},
        "key_strengths": [str(x) for x in d.get("key_strengths") or []],
        "risk_flags": [str(x) for x in d.get("risk_flags") or []],
        "reasoning_summary": str(d.get("reasoning_summary", "")),
    }
