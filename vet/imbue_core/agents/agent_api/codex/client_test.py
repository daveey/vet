"""Codex's JSONL transcript is not its final response channel."""

import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import pytest

from vet.imbue_core.agents.agent_api.codex.client import CodexClient
from vet.imbue_core.agents.agent_api.codex.data_types import CodexOptions
from vet.imbue_core.agents.agent_api.data_types import AgentResultMessage
from vet.imbue_core.agents.agent_api.errors import AgentProcessError
from vet.imbue_core.async_monkey_patches_test import expect_exact_logged_errors
from vet.issue_identifiers.common import generate_issues_from_response_texts
from vet.issue_identifiers.common import generate_response_from_agent

START = {"type": "thread.started", "thread_id": "test-thread"}
DONE = {"type": "turn.completed", "usage": {"input_tokens": 10, "cached_input_tokens": 0, "output_tokens": 5}}


def text_event(text, item_id="item_0", event_type="item.completed"):
    return {"type": event_type, "item": {"id": item_id, "type": "agent_message", "text": text}}


@contextmanager
def replay(events, final_text, *, failure=None):
    paths = []

    class Transport:
        def write_stdin(self, prompt):
            pass

        def receive_messages(self):
            yield from events
            if failure:
                raise failure

    @contextmanager
    def build(options):
        cmd = list(options.cmd)
        if "--output-last-message" in cmd:
            output = Path(cmd[cmd.index("--output-last-message") + 1])
            paths.append(output)
            if final_text is not None:
                output.write_text(final_text, encoding="utf-8")
        yield Transport()

    with patch("vet.imbue_core.agents.agent_api.codex.client.AgentSubprocessCLITransport.build", build):
        yield paths
    assert all(not path.exists() for path in paths), "private result files must be cleaned up"


def response(events, final_text):
    options = CodexOptions(cli_path=Path("/test/codex"))
    with replay(events, final_text):
        with patch("vet.issue_identifiers.common.get_agent_client", lambda **kwargs: CodexClient.build(options)):
            return generate_response_from_agent("review", options)


def test_real_retained_finding_survives_preamble_and_aggregation():
    fixture = json.loads((Path(__file__).parent / "fixtures/quota-review.json").read_text())
    texts = [record["payload"]["content"][0]["text"] for record in fixture["messages"]]
    final = fixture["completion"][0]["payload"]["last_agent_message"]
    assert final == texts[-1]
    events = [START, *[text_event(text, f"item_{idx}") for idx, text in enumerate(texts)], DONE]
    # Preserve the old failure as evidence: this was silently converted into [] in 0.2.16.
    with expect_exact_logged_errors(["Response does not match the expected schema"]):
        with pytest.raises(AgentProcessError):
            list(generate_issues_from_response_texts(["\n".join(texts)]))
    actual, transcript = response(events, final)
    issues = list(generate_issues_from_response_texts([actual]))
    expected = json.loads(final)["issues"]
    assert len(issues) == len(expected) == 1
    assert issues[0].model_dump(by_alias=True) == expected[0]
    assert texts[0] in str(transcript)
    # Collation is a separate response, never an excuse to parse a concatenated transcript.
    collated, _ = response([START, text_event("I will collate the finding."), text_event(final, "item_1"), DONE], final)
    assert list(generate_issues_from_response_texts([collated])) == issues


@pytest.mark.parametrize("mode", ["finding", "clean", "malformed", "missing", "no_completion", "nonzero"])
def test_real_cli_pipeline_replays_retained_codex_result(tmp_path, mode):
    fixture = json.loads((Path(__file__).parent / "fixtures/quota-review.json").read_text())
    final = fixture["completion"][0]["payload"]["last_agent_message"]
    progress = fixture["messages"][0]["payload"]["content"][0]["text"]
    if mode == "clean":
        final = '{"issues": []}'
    elif mode == "malformed":
        final = "unparsed review"
    events = [START, text_event(progress), text_event(final, "item_1")]
    if mode != "no_completion":
        events.append(DONE)
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake = fake_bin / "codex"
    fake.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\nfrom pathlib import Path\n"
        "sys.stdin.read()\n"
        f"events = {events!r}\n"
        "for event in events: print(json.dumps(event), flush=True)\n"
        f"if {mode != 'missing'!r} and '--output-last-message' in sys.argv:\n"
        f"    Path(sys.argv[sys.argv.index('--output-last-message') + 1]).write_text({final!r}, encoding='utf-8')\n"
        f"sys.exit({7 if mode == 'nonzero' else 0})\n"
    )
    fake.chmod(0o755)
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "--allow-empty",
            "-qm",
            "baseline",
        ],
        check=True,
    )
    (repo / "example.py").write_text("def f():\n    return 42\n")
    env = {
        **os.environ,
        "PATH": str(fake_bin) + os.pathsep + os.environ["PATH"],
        "XDG_CACHE_HOME": str(tmp_path / "cache"),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
    }
    command = [
        str(Path(sys.executable).parent / "vet"),
        "--agentic",
        "--agent-harness",
        "codex",
        "--base-commit",
        "HEAD",
        "--repo",
        str(repo),
        "--output-format",
        "json",
        "review this change",
    ]
    run = subprocess.run(command, env=env, capture_output=True, text=True, timeout=60)
    if mode in ("finding", "clean"):
        assert run.returncode == (10 if mode == "finding" else 0), run.stderr
        output = json.loads(run.stdout)["issues"]
        if mode == "finding":
            assert len(output) == 1
            assert output[0]["description"] == json.loads(final)["issues"][0]["description"]
        else:
            assert output == []
        assert "Failed to parse" not in run.stderr
    else:
        assert run.returncode != 0
        assert "No issues found" not in run.stdout + run.stderr
        assert not run.stdout.strip(), "failed review must not publish an empty/partial issues list"


def test_final_channel_not_transcript_concatenation():
    # Started/updated text and progress remain in the transcript, not the result.
    final = '{"issues": []}'
    events = [
        START,
        text_event("I'll inspect the repository first."),
        text_event(final, "item_1", "item.started"),
        text_event(final, "item_1"),
        DONE,
    ]
    text, messages = response(events, final)
    assert text == final
    assert len(messages) == len(events)
    assert isinstance(messages[-1], AgentResultMessage)
    assert messages[-1].result == final


@pytest.mark.parametrize("final", [None, "", "   "])
def test_missing_final_channel_fails_closed_even_with_valid_transcript(final):
    with pytest.raises(AgentProcessError):
        response([START, text_event('{"issues": []}'), DONE], final)


def test_missing_completion_fails_closed():
    with pytest.raises(AgentProcessError):
        response([START, text_event('{"issues": []}')], '{"issues": []}')


def test_failed_turn_cannot_use_clean_final_file():
    failed = {"type": "turn.failed", "error": {"message": "quota exhausted"}}
    with pytest.raises(AgentProcessError, match="quota exhausted"):
        response([START, text_event('{"issues": []}'), failed], '{"issues": []}')


def test_nonzero_exit_after_success_cannot_produce_result():
    options = CodexOptions(cli_path=Path("/test/codex"))
    with replay([START, DONE], '{"issues": []}', failure=AgentProcessError("process failed")):
        with pytest.raises(AgentProcessError):
            list(CodexClient(options).process_query("review"))


@pytest.mark.parametrize(
    "final", ["not JSON", '{"issues":', "{}", '{"issues": null}', '{"issues": [{"description":"bad"}]}']
)
def test_invalid_final_response_is_not_an_empty_review(final):
    with expect_exact_logged_errors(["Response does not match the expected schema"]):
        with pytest.raises(AgentProcessError, match="parse"):
            list(generate_issues_from_response_texts([final]))


def test_invalid_later_response_is_not_partial_success():
    issue = {"issueCode": "logic_error", "description": "Keep the finding", "severity": 4, "confidence": 1.0}
    responses = [json.dumps({"issues": [issue]}), "not JSON"]
    with expect_exact_logged_errors(["Response does not match the expected schema"]):
        with pytest.raises(AgentProcessError):
            list(generate_issues_from_response_texts(responses))
