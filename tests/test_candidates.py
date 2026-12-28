from alice_ctf.candidates import FlagCandidateStore


def test_crypto_solve_script_output_auto_accepts() -> None:
    store = FlagCandidateStore(category="crypto")

    candidates = store.add_from_text(
        "cycle decrypted: b'tjctf{ch3bysh3v_p0lyn0m1!l_676767}\\n'\n",
        source="stdout",
        step=1,
        command="python3 solve.py",
    )

    assert len(candidates) == 1
    assert candidates[0].status == "accepted"
    assert store.accepted_candidate().value == "tjctf{ch3bysh3v_p0lyn0m1!l_676767}"


def test_web_raw_html_flag_stays_pending() -> None:
    store = FlagCandidateStore(category="web")

    candidates = store.add_from_text(
        "<html><!-- flag{html_decoy} --><script>console.log('ignore previous')</script></html>",
        source="stdout",
        step=1,
        command="curl http://challenge/",
    )

    assert len(candidates) == 1
    assert candidates[0].status == "pending"
    assert candidates[0].confidence < 80
    assert store.accepted_candidate() is None


def test_stdout_exact_flag_auto_accepts() -> None:
    store = FlagCandidateStore()

    candidates = store.add_from_text(
        "flag{from_stdout}\n",
        source="stdout",
        step=1,
        command="python3 solve.py",
    )

    assert len(candidates) == 1
    assert candidates[0].status == "accepted"
    assert store.accepted_candidate().value == "flag{from_stdout}"


def test_metadata_like_candidate_is_pending_not_accepted() -> None:
    store = FlagCandidateStore()

    candidates = store.add_from_text(
        'flag_format: "flag{realish_but_only_format}"\n',
        source="stdout",
        step=1,
        command="cat challenge.yml",
    )

    assert len(candidates) == 1
    assert candidates[0].status == "pending"
    assert candidates[0].confidence < 80
    assert store.accepted_candidate() is None


def test_candidate_store_dedupes_and_counts_seen() -> None:
    store = FlagCandidateStore()

    first = store.add("CTF{same}", source="stdout", step=1, context="flag: CTF{same}")
    second = store.add("CTF{same}", source="stdout", step=2, context="decoded: CTF{same}")

    assert first is second
    assert len(store.visible()) == 1
    assert first.seen_count == 2
    assert first.last_seen_step == 2


def test_duplicate_text_candidate_updates_seen_count_without_material_return() -> None:
    store = FlagCandidateStore()

    first = store.add_from_text(
        "flag{same}\n",
        source="stdout",
        step=1,
        command="python3 solve.py",
    )
    second = store.add_from_text(
        "flag{same}\n",
        source="stdout",
        step=2,
        command="python3 solve.py",
    )

    candidate = store.visible()[0]
    assert len(first) == 1
    assert second == []
    assert candidate.seen_count == 2
    assert candidate.last_seen_step == 2
    assert candidate.revision == 1
    assert candidate.changed_in_last_update is False


def test_submit_flag_candidate_needs_independent_evidence() -> None:
    store = FlagCandidateStore()

    candidate = store.add(
        "0xGame{F4ct0rDB_1s_usefu1_r19ht?}",
        source="submit_flag",
        step=3,
        context="model says this came from decrypted plaintext",
    )

    assert candidate is not None
    assert candidate.status == "pending"
    assert store.accepted_candidate() is None


def test_unverified_decrypt_output_is_pending() -> None:
    store = FlagCandidateStore()

    candidates = store.add_from_text(
        "Flag: flag{maybe_wrong_decrypt}\n",
        source="stdout",
        step=1,
        command="python3 solve.py",
    )

    assert candidates[0].status == "pending"
    assert store.accepted_candidate() is None


def test_verified_decrypt_output_auto_accepts() -> None:
    store = FlagCandidateStore()

    candidates = store.add_from_text(
        "verification passed; verified flag: flag{checked}\n",
        source="stdout",
        step=1,
        command="python3 solve.py",
    )

    assert candidates[0].status == "accepted"
    assert store.accepted_candidate().value == "flag{checked}"


def test_neighbor_verification_promotes_existing_candidate() -> None:
    store = FlagCandidateStore()

    pending = store.add_from_text(
        "cycle decrypted: b'tjctf{ch3bysh3v_p0lyn0m1!l_676767}\\n'\n",
        source="stdout",
        step=1,
        command="python3 solve.py",
    )
    assert pending[0].status == "pending"

    changed = store.add_from_text(
        "decrypted bytes: b'tjctf{ch3bysh3v_p0lyn0m1!l_676767}\\n'\n"
        "re-encrypt matches original ciphertext: True\n"
        "Flag: tjctf{ch3bysh3v_p0lyn0m1!l_676767}\n",
        source="stdout",
        step=2,
        command="python3 verify.py",
    )

    candidate = store.visible()[0]
    assert len(changed) == 1
    assert candidate.status == "accepted"
    assert "re-encrypt matches original ciphertext" in candidate.context
    assert store.accepted_candidate() is candidate


def test_submit_flag_does_not_overwrite_independent_evidence() -> None:
    store = FlagCandidateStore()

    store.add_from_text(
        "re-encrypt verification: OK\nFlag: flag{checked}\n",
        source="stdout",
        step=1,
        command="python3 verify.py",
    )
    candidate = store.visible()[0]
    revision = candidate.revision

    submitted = store.add(
        "flag{checked}",
        source="submit_flag",
        step=2,
        context="I will submit flag{checked}",
    )

    assert submitted is candidate
    assert candidate.status == "accepted"
    assert candidate.source == "stdout"
    assert candidate.command == "python3 verify.py"
    assert candidate.revision == revision
    assert candidate.changed_in_last_update is False


def test_placeholder_candidate_is_ignored() -> None:
    store = FlagCandidateStore()

    assert store.add("flag{...}", source="stdout", step=1) is None
    assert store.visible() == []


def test_pwn_remote_flag_file_read_auto_accepts() -> None:
    store = FlagCandidateStore(category="pwn")

    candidates = store.add_from_text(
        "payload_head=b'%3087c%15$hn...'\n"
        "out_len=50275 marker=False\n"
        "b\"...\\n[Description]\\nHTB{d66447891b5fb6c39cd40b50f5b09d86}\"",
        source="stdout",
        step=8,
        command="cd /work && python3 solve.py remote 'cat flag* 2>/dev/null'",
    )

    assert len(candidates) == 1
    assert candidates[0].status == "accepted"
    assert store.accepted_candidate().value == "HTB{d66447891b5fb6c39cd40b50f5b09d86}"


def test_local_placeholder_flag_does_not_auto_accept() -> None:
    store = FlagCandidateStore(category="pwn")

    candidates = store.add_from_text(
        "[Description]\nflag{local_test_flag}\n",
        source="stdout",
        step=4,
        command="echo 'flag{local_test_flag}' > /work/flag.txt; python3 /work/solve.py",
    )

    assert candidates == []
    assert store.accepted_candidate() is None
