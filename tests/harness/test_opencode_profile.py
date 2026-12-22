"""Unit tests for OpencodeProfile."""

from __future__ import annotations

import json
from pathlib import Path

from src.harness.profiles import resolve_profile
from src.harness.profiles.opencode import OpencodeProfile, OpencodeProfileConfig
from src.task.types import Capability, CapabilityInvocation, CapabilityResult


def test_resolve_opencode_profile() -> None:
    profile = resolve_profile("opencode", {"model": "qwen3-coder"})
    assert isinstance(profile, OpencodeProfile)
    assert profile.config.model == "qwen3-coder"


def test_render_config_writes_opencode_json_and_query(tmp_path: Path) -> None:
    profile = OpencodeProfile(OpencodeProfileConfig(model="qwen3-coder"))
    profile.render_config(
        scratch=tmp_path,
        query="Solve the task.",
        capabilities=[Capability(name="submit", description="Submit answer")],
        inference_url="http://172.17.0.1:9000/v1",
        mcp_url="http://172.17.0.1:9001/mcp",
        token="secret-token",
    )

    cfg = json.loads((tmp_path / "opencode.json").read_text(encoding="utf-8"))
    assert cfg["model"] == "nsl/qwen3-coder"
    assert cfg["providers"]["nsl"]["package"] == "@opencode/ai/providers/openai-compatible"
    assert cfg["providers"]["nsl"]["settings"]["baseURL"] == "http://127.0.0.1:18080/v1"
    assert cfg["providers"]["nsl"]["settings"]["apiKey"] == "secret-token"
    assert cfg["providers"]["nsl"]["headers"] == {"Authorization": "Bearer secret-token"}
    assert (tmp_path / "upstream_url.txt").read_text(encoding="utf-8") == "http://172.17.0.1:9000/v1"
    assert cfg["mcp"]["servers"]["nsl"] == {
        "type": "remote",
        "url": "http://172.17.0.1:9001/mcp",
        "oauth": False,
        "headers": {"Authorization": "Bearer secret-token"},
    }
    assert (tmp_path / "query.txt").read_text(encoding="utf-8") == "Solve the task."


def test_env_and_default_args(tmp_path: Path) -> None:
    profile = OpencodeProfile(OpencodeProfileConfig(model="qwen3-coder", agent="build"))
    assert profile.default_args(tmp_path) == ["sh", "/opt/nsl/run.sh"]
    env = profile.env(tmp_path)
    assert env["OPENCODE_CONFIG"] == "/work/opencode.json"
    assert env["OPENCODE_MODEL"] == "nsl/qwen3-coder"
    assert env["OPENCODE_AGENT"] == "build"


def test_read_transcript_and_to_artifacts(tmp_path: Path) -> None:
    profile = OpencodeProfile(OpencodeProfileConfig(model="qwen3-coder"))
    assert profile.read_transcript(tmp_path) is None

    lines = [
        json.dumps({"type": "text", "part": {"text": "Checking files..."}}),
        "not-json-noise",
        json.dumps({"type": "text", "text": "Done!"}),
    ]
    (tmp_path / "transcript.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    transcript = profile.read_transcript(tmp_path)
    assert transcript is not None
    assert profile.count_llm_turns(transcript) == 2

    inv = CapabilityInvocation(name="submit", input={"answer": 42})
    res = CapabilityResult(name="submit", output={"ok": True})
    artifacts = profile.to_artifacts(transcript=transcript, capability_pairs=[(inv, res)])
    assert artifacts.final_response == "Done!"
    assert artifacts.capability_invocations == [inv]
    assert artifacts.capability_results == [res]
