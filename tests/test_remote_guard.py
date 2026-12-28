from alice_ctf.remote_guard import check_remote_guard, extract_network_targets
from alice_ctf.schema import Remote


def test_extract_network_targets_from_url_and_nc() -> None:
    targets = extract_network_targets("curl http://example.com/a && nc chall.test 31337")

    assert "example.com" in targets
    assert "chall.test" in targets


def test_remote_guard_allows_configured_host() -> None:
    result = check_remote_guard("nc chall.test 31337", Remote(host="chall.test", port=31337))

    assert result.allowed


def test_remote_guard_warns_for_unconfigured_host() -> None:
    result = check_remote_guard("curl http://example.com", Remote())

    assert result.allowed
    assert "no remote target" in result.warnings[0]


def test_remote_guard_warns_for_wrong_host() -> None:
    result = check_remote_guard("nc other.test 31337", Remote(host="chall.test", port=31337))

    assert result.allowed
    assert "outside" in result.warnings[0]


def test_remote_guard_accepts_one_line_remote() -> None:
    result = check_remote_guard("nc other.test 31337", Remote(raw="nc chall.test 31337"))

    assert result.allowed
    assert "remote=nc chall.test 31337" in result.warnings[0]
