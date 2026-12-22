"""OpencodeProfile — simple adapter for OpenCode (https://opencode.ai).

How it works:
1. ``render_config`` writes ``opencode.json`` (pointing OpenCode at NSL's
   OpenAI-compatible shim and remote MCP server) and ``query.txt`` into
   the per-episode scratch directory (mounted at ``/work``).
2. The container runs ``/opt/nsl/run.sh``, which executes
   ``opencode run --standalone --auto --format json`` and saves the
   newline-delimited JSON output to ``/work/transcript.jsonl``.
3. ``read_transcript`` parses those JSON lines into a standard
   ``{"messages": [...], "events": [...]}`` dict.
4. ``to_artifacts`` extracts the final assistant reply and pairs it with
   the recorded tool calls.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from src.harness.profiles.base import HarnessProfile
from src.task.types import (
    Capability,
    CapabilityInvocation,
    CapabilityResult,
    EpisodeArtifacts,
    EpisodeConstraints,
    TaskPromptSpec,
    Workflow,
)


class OpencodeProfileConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    agent: str | None = None
    transcript_filename: str = "transcript.jsonl"


def _extract_text(event: dict[str, Any]) -> str | None:
    """Pull assistant text from an OpenCode JSON event, if present."""
    # OpenCode `--format json` emits events with either top-level `text`
    # or `part.text` (for text parts).
    part = event.get("part")
    if isinstance(part, dict):
        text = part.get("text")
        if isinstance(text, str) and text.strip():
            return text
    text = event.get("text")
    if isinstance(text, str) and text.strip():
        return text
    return None


class OpencodeProfile(HarnessProfile):
    name = "opencode"
    profile_config_class = OpencodeProfileConfig
    config: OpencodeProfileConfig

    def __init__(self, config: OpencodeProfileConfig) -> None:
        super().__init__(config)

    # --- Container launch ---

    def default_args(self, scratch: Path) -> list[str]:
        return ["sh", "/opt/nsl/run.sh"]

    def env(self, scratch: Path) -> dict[str, str]:
        env_vars = {
            "HOME": "/tmp",
            "OPENCODE_CONFIG": "/work/opencode.json",
            "OPENCODE_MODEL": f"nsl/{self.config.model}",
            "OPENCODE_TRANSCRIPT": self.config.transcript_filename,
        }
        if self.config.agent:
            env_vars["OPENCODE_AGENT"] = self.config.agent
        return env_vars

    # --- Config rendering ---

    def render_config(
        self,
        *,
        scratch: Path,
        query: str,
        capabilities: list[Capability],
        inference_url: str,
        mcp_url: str,
        token: str,
        prompt_spec: TaskPromptSpec | None = None,
        workflow: Workflow | None = None,
        constraints: EpisodeConstraints | None = None,
    ) -> None:
        scratch.mkdir(parents=True, exist_ok=True)

        opencode_config = {
            "$schema": "https://opencode.ai/config.json",
            "model": f"nsl/{self.config.model}",
            "providers": {
                "nsl": {
                    "name": "NSL",
                    "package": "@opencode/ai/providers/openai-compatible",
                    "settings": {
                        # Local SSE proxy inside the container forwards to
                        # /work/upstream_url.txt with stream=false.
                        "baseURL": "http://127.0.0.1:18080/v1",
                        "apiKey": token,
                    },
                    "headers": {
                        "Authorization": f"Bearer {token}",
                    },
                    "models": {
                        self.config.model: {},
                    },
                },
            },
            "mcp": {
                "servers": {
                    "nsl": {
                        "type": "remote",
                        "url": mcp_url,
                        "oauth": False,
                        "headers": {
                            "Authorization": f"Bearer {token}",
                        },
                    },
                },
            },
        }

        (scratch / "opencode.json").write_text(
            json.dumps(opencode_config, indent=2) + "\n",
            encoding="utf-8",
        )
        (scratch / "upstream_url.txt").write_text(inference_url, encoding="utf-8")
        (scratch / "query.txt").write_text(query, encoding="utf-8")

    # --- Transcript & artifacts ---

    def read_transcript(self, scratch: Path) -> dict[str, Any] | None:
        path = scratch / self.config.transcript_filename
        if not path.is_file():
            return None

        events: list[dict[str, Any]] = []
        messages: list[dict[str, Any]] = []

        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(event, dict):
                continue

            events.append(event)
            text = _extract_text(event)
            if text is not None:
                messages.append({"role": "assistant", "content": text})

        return {"messages": messages, "events": events}

    def to_artifacts(
        self,
        *,
        transcript: dict[str, Any] | None,
        capability_pairs: list[tuple[CapabilityInvocation, CapabilityResult]],
    ) -> EpisodeArtifacts:
        invocations = [pair[0] for pair in capability_pairs]
        results = [pair[1] for pair in capability_pairs]

        final_response: str | None = None
        if transcript:
            for msg in reversed(transcript.get("messages") or []):
                content = msg.get("content")
                if msg.get("role") == "assistant" and isinstance(content, str) and content.strip():
                    final_response = content
                    break

        return EpisodeArtifacts(
            capability_invocations=invocations,
            capability_results=results,
            final_response=final_response,
        )


__all__ = ["OpencodeProfile", "OpencodeProfileConfig"]
