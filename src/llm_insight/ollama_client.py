"""Local Ollama client with raw-response journaling and bounded retries."""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from .prompts import canonical


def append_jsonl(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(canonical(value) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


class OllamaClient:
    def __init__(self, config: dict, raw_dir: Path):
        self.config = config
        self.endpoint = config["endpoint"].rstrip("/")
        self.raw_dir = raw_dir
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def http(self, path: str, payload: dict | None = None, timeout: int | None = None) -> dict:
        request = urllib.request.Request(
            self.endpoint + path,
            data=None if payload is None else canonical(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with self.opener.open(request, timeout=timeout or int(self.config["timeout_seconds"])) as response:
            return json.load(response)

    def metadata(self) -> dict:
        version = self.http("/api/version")["version"]
        models = self.http("/api/tags")["models"]
        selected = [model for model in models if model["name"] == self.config["model"]]
        if len(selected) != 1 or selected[0]["digest"] != self.config["model_digest"]:
            raise RuntimeError("configured Qwen model digest missing or changed")
        show = self.http("/api/show", {"model": self.config["model"]})
        return {"version": version, "model": selected[0], "details": show.get("details"), "parameters": show.get("parameters"), "template_bytes": len(show.get("template", "").encode("utf-8"))}

    def chat(self, request_id: str, messages: list[dict], schema: dict, purpose: str) -> dict:
        payload = {
            "model": self.config["model"],
            "messages": messages,
            "format": schema,
            "stream": False,
            "options": {
                "temperature": self.config["temperature"],
                "seed": self.config["seed"],
                "num_ctx": self.config["num_ctx"],
                "num_predict": self.config["num_predict"],
            },
        }
        last_error = None
        for attempt in range(int(self.config["transport_retries"]) + 1):
            started = time.monotonic()
            response = None
            transient = False
            try:
                response = self.http("/api/chat", payload)
                if response.get("done") is not True:
                    raise RuntimeError("Ollama response not complete")
                if response.get("done_reason") == "length":
                    raise RuntimeError("Ollama output reached length limit")
                event = {"request_id": request_id, "purpose": purpose, "attempt": attempt, "started_at": datetime.now(timezone.utc).isoformat(), "seconds": time.monotonic() - started, "payload": payload, "response": response, "transient": False, "error": None}
                append_jsonl(self.raw_dir / "requests.jsonl", event)
                return event
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                transient = exc.code in {429, 500, 502, 503, 504}
                last_error = f"HTTP {exc.code}: {body[:500]}"
            except (urllib.error.URLError, TimeoutError) as exc:
                transient = True
                last_error = f"{type(exc).__name__}: {exc}"
            event = {"request_id": request_id, "purpose": purpose, "attempt": attempt, "started_at": datetime.now(timezone.utc).isoformat(), "seconds": time.monotonic() - started, "payload": payload, "response": response, "transient": transient, "error": last_error}
            append_jsonl(self.raw_dir / "requests.jsonl", event)
            if not transient or attempt >= int(self.config["transport_retries"]):
                break
            time.sleep(2**attempt)
        raise RuntimeError(f"Ollama request failed: {last_error}")
