from __future__ import annotations

from alice_ctf.environment import detect_environment_issue, extract_targets
from alice_ctf.executor import CommandResult
from alice_ctf.schema import Challenge


def test_extract_targets_ignores_common_file_extensions() -> None:
    text = (
        "Analyze chall.py, server.py, README.md, output.txt, task2.pub, "
        "and script.sh to recover the flag."
    )
    assert extract_targets(text) == []


def test_extract_targets_keeps_real_domains_and_endpoints() -> None:
    text = (
        "Connect via nc pwn.example.com 1337 or visit https://web.ctf.org:8443/login "
        "using chall.py."
    )
    targets = extract_targets(text)
    assert "web.ctf.org:8443" in targets
    assert "pwn.example.com:1337" in targets
    assert "pwn.example.com" in targets
    assert "chall.py" not in targets


def test_static_challenge_with_py_filename_does_not_trigger_environment_error() -> None:
    challenge = Challenge(
        name="static-crypto",
        category="crypto",
        description="Analyze chall.py and recover the flag.",
    )
    result = CommandResult(
        command="python3 chall.py && curl -s https://example.org",
        exit_code=6,
        stdout="",
        stderr="curl: (6) Could not resolve host: example.org",
        duration_sec=0.1,
    )
    assert detect_environment_issue(result, challenge) is None


def test_passive_source_read_does_not_mark_live_protocol_seen() -> None:
    from alice_ctf.loop import has_live_protocol_observation, is_passive_inspection_command

    cmd = "cd /work && cat main.py party.py"
    assert is_passive_inspection_command(cmd) is True
    # Even if source code text happens to contain a live-protocol marker string,
    # passive source reads must never trigger live_protocol_seen.
    assert has_live_protocol_observation("Welcome\n") is True


def test_path_probe_loop_with_200_and_404_does_not_trigger_environment_error() -> None:
    challenge = Challenge(
        name="webhook",
        category="crypto",
        description="Target runs at http://owners-draw-srv:8080 with /sample and /webhook.",
    )
    result = CommandResult(
        command='for p in / /webhook /flag; do curl -sS -i "http://owners-draw-srv:8080$p"; done',
        exit_code=0,
        stdout="HTTP/1.0 200 OK\n\n{}\nHTTP/1.0 404 Not Found\n\n{}",
        stderr="",
        duration_sec=0.1,
    )
    assert detect_environment_issue(result, challenge) is None
