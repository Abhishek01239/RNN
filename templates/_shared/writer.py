"""Writes with an open AI model that runs on this computer, so nobody needs an AI key. Or with the owner's own AI provider.

The model is Qwen3.5 4B (Apache 2.0) and the program is llama.cpp (MIT). Both are fixed versions, checked by their SHA-256.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import socket
import subprocess
import tarfile
import time
from pathlib import Path
from typing import Any

from llm import chat
from runtime import BASE, AutomationError, log, request

MODELS = BASE / "models"
PROGRAM = ("llama.tar.gz", "https://github.com/ggml-org/llama.cpp/releases/download/b13880/llama-b13880-bin-ubuntu-x64.tar.gz", "968a0f3ce8e134d4495c13cbe3eedbbbd3f41e5955024181b2bdbf8d9d5cb2f6")
MODEL = ("writer.gguf", "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/e87f176479d0855a907a41277aca2f8ee7a09523/Qwen3.5-4B-Q4_K_M.gguf", "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4")


def fetch(name: str, url: str, sha256: str) -> Path:
    """Downloads a file once and refuses it when it is not exactly the expected one."""
    path = MODELS / name
    if path.exists():
        return path
    MODELS.mkdir(exist_ok=True)
    part = path.with_suffix(".part")
    for attempt in range(3):
        try:
            seen = hashlib.sha256()
            with request("GET", url, stream=True, timeout=120, what="A model download") as res, part.open("wb") as out:
                for chunk in res.iter_content(4 * 1024 * 1024):
                    seen.update(chunk)
                    out.write(chunk)
            if seen.hexdigest() != sha256:
                raise AutomationError("A downloaded model is not the expected file")
            part.rename(path)
            return path
        except (AutomationError, OSError) as exc:  # OSError covers a connection that breaks halfway
            part.unlink(missing_ok=True)
            if attempt == 2:
                raise AutomationError("The free models could not be downloaded. Run the automation again later.") from exc
            log(f"Trying a download again: {type(exc).__name__}")
            time.sleep(float(os.environ.get("AUTOMATION_BACKOFF", "5")) * (attempt + 1))
    raise AssertionError


class Writer:
    """Use it with `with`, so the model leaves the memory before the video is made."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg, self.own, self.server = cfg, bool(cfg.get("use_ai")), None
        self.url = ""

    def __enter__(self) -> Writer:
        if self.own:
            return self
        if platform.system() != "Linux" or platform.machine() not in ("x86_64", "AMD64"):
            raise AutomationError("The free AI model needs a Linux computer with an Intel or AMD processor. Turn on your own AI key instead.")
        folder = MODELS / "llama"
        if not folder.exists():
            with tarfile.open(fetch(*PROGRAM)) as archive:
                archive.extractall(folder, filter="data")
        program, model = next(folder.rglob("llama-server")), fetch(*MODEL)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        # It gets no secrets: only what it needs to start
        self.server = subprocess.Popen([program, "-m", model, "--host", "127.0.0.1", "--port", str(port), "-c", "8192", "-np", "1", "--no-webui"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                       env={"PATH": os.environ.get("PATH", ""), "LD_LIBRARY_PATH": str(program.parent)})
        for _ in range(120):
            if self.server.poll() is not None:
                break
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", port)) == 0 and request("GET", f"{self.url}/health", ok=(503,), what="The AI model").status_code == 200:
                    return self
            time.sleep(1)
        self.__exit__()
        raise AutomationError("The free AI model could not start on this computer.")

    def __exit__(self, *_: Any) -> None:
        if self.server:
            self.server.kill()
            self.server.wait()
            self.server = None

    def ask(self, system: str, user: str, schema: dict[str, Any], creative: bool = False) -> dict[str, Any]:
        """An answer in the given shape."""
        heat = 0.7 if creative else 0.1
        for attempt in range(3):
            if self.own:
                raw = chat(self.cfg, f"{system}\nAnswer with valid JSON only, in this shape: {json.dumps(schema)}", user, temperature=heat)
            else:
                raw = request("POST", f"{self.url}/v1/chat/completions", timeout=1200, what="The AI model", json={
                    "temperature": heat, "max_tokens": 2200, "chat_template_kwargs": {"enable_thinking": False}, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                    "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}}}).json()["choices"][0]["message"]["content"]
            try:
                answer = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip()))
                if isinstance(answer, dict) and all(k in answer for k in schema["required"]):
                    return answer
            except json.JSONDecodeError:
                pass
            log(f"The AI answer had the wrong shape, try {attempt + 1} of 3")
        raise AutomationError("The AI model did not give a usable answer. Run the automation again.")
