"""Ollama chat client that returns JSON and remembers every call on disk."""

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from .data import DATA_DIR

OLLAMA_URL = os.environ.get("OLLAMA_HOST_URL", "http://127.0.0.1:11434")
MODEL = "qwen3:4b"
RELOAD_EVERY = 80  # calls


@dataclass(frozen=True)
class Reply:
    data: dict
    tokens: int  # prompt plus generated
    seconds: float  # model time of the original call, also when served from the cache
    broken: bool = False  # cut off before the JSON was complete


class OllamaLLM:
    def __init__(self, model: str = MODEL, cache_dir: Path | None = DATA_DIR / "llm-cache"):
        self.model = model
        self.cache_dir = cache_dir
        self.client = httpx.Client(base_url=OLLAMA_URL, timeout=600)
        self.sent = 0

    def _send(self, body: dict) -> dict:
        """Ollama keeps old prompts in memory, gigabytes after a few hundred calls, and then
        fails. Unloading the model now and then, or after a failure, frees them."""
        for attempt in range(5):
            if self.sent % RELOAD_EVERY == RELOAD_EVERY - 1 or attempt:
                self.client.post("/api/generate", json={"model": self.model, "keep_alive": 0})
                time.sleep(3 + 5 * attempt)
            self.sent += 1
            start = time.perf_counter()
            response = self.client.post("/api/chat", json=body)
            if response.status_code < 500:
                break
            if "token repeat limit" in response.text:
                # The model got stuck on one token. That is its answer: a broken one.
                spent = int((time.perf_counter() - start) * 1e9)
                return {"message": {"content": ""}, "eval_duration": spent}
        response.raise_for_status()
        return response.json()

    def ask(self, prompt: str, schema: dict) -> Reply:
        """One deterministic call whose output must follow a JSON schema."""
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "format": schema,
            "think": False,
            "stream": False,
            "keep_alive": "30m",
            "options": {
                "temperature": 0,
                "seed": 0,
                "num_gpu": 99,
                "num_ctx": 4096,
                "num_predict": 400,
            },
        }
        key = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:32]
        path = self.cache_dir / f"{key}.json" if self.cache_dir else None
        if path and path.exists():
            raw = json.loads(path.read_text(encoding="utf-8"))
        else:
            raw = self._send(body)
            if path:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
        try:
            data = json.loads(raw["message"]["content"])
        except json.JSONDecodeError:  # cut off: too long, or stuck
            data = {}
        return Reply(
            broken=not data,
            data=data,
            tokens=raw.get("prompt_eval_count", 0) + raw.get("eval_count", 0),
            seconds=(raw.get("prompt_eval_duration", 0) + raw.get("eval_duration", 0)) / 1e9,
        )
