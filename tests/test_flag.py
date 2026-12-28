from alice_ctf.flag import find_flags, matches_flag


def test_find_flags_prefers_custom_regex_and_dedupes() -> None:
    text = "noise FLAG-custom-123 and flag{abc} and flag{abc}"

    assert find_flags(text, r"FLAG-custom-\d+") == [
        "FLAG-custom-123",
        "flag{abc}",
    ]


def test_matches_flag_uses_custom_regex() -> None:
    assert matches_flag("CTF2026{ok}", r"CTF2026\{[^}]+\}")
    assert not matches_flag("flag{ok}", r"CTF2026\{[^}]+\}")


def test_placeholder_flags_are_ignored() -> None:
    assert find_flags('flag_format: "flag{...}"') == []
    assert not matches_flag("flag{...}", r"flag\{[^}]+\}")
    assert not matches_flag("CTF{example}")
    assert not matches_flag("flag{local_test_flag}")
    assert not matches_flag("flag{fake_flag}")
    assert matches_flag("flag{unit_test}")


def test_custom_ctf_prefix_flags_are_detected() -> None:
    assert find_flags("plaintext: 0xGame{F4ct0rDB_1s_usefu1_r19ht?}") == [
        "0xGame{F4ct0rDB_1s_usefu1_r19ht?}"
    ]


def test_custom_prefix_after_escaped_newline_does_not_swallow_n() -> None:
    assert find_flags(r"b'[Description]\nHTB{d66447891b5fb6c39cd40b50f5b09d86}'") == [
        "HTB{d66447891b5fb6c39cd40b50f5b09d86}"
    ]
