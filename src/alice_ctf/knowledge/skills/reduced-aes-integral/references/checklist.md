# Source Checklist

Source: `src/alice_ctf/prompts/skills/crypto.md`; full source file SHA-256: `5071cdb2ea828c613f46c3482fd48fe4087a0a7959b6d42a5b7458308833d777`.

The passages below come from existing project documents and are for on-demand reference. Evidence from the current challenge and the executor constraints in SKILL.md take precedence.

## Original lines 80–104

Reduced-round AES / Square-style integral puzzles:
- If source shows AES-like code with fewer than 5 rounds and a service that
  encrypts chosen plaintext under one session key, use the integral/Square
  method before trying broad brute force.
- Build one local `solve.py` with three parts: local self-test on a random key,
  one-session remote query helper, and final flag verification.
- Keep the remote interaction inside one helper function so the same session key
  is used for the encrypted flag and the chosen plaintext sets.
- For 4-round AES with final round lacking MixColumns, query 256-block delta
  sets. For each ciphertext byte, keep key-byte guesses where
  `xor(S_inv[c_byte ^ guess] for the set) == 0`; intersect several sets until
  every byte is unique.
- Match the implementation's byte order exactly. Reuse its
  `_bytes_to_matrix`, `_matrix_to_bytes`, `S_inv`, and key schedule helpers when
  possible.
- Recover the last round key, invert the key schedule, decrypt the encrypted
  flag, remove padding, and verify by re-encrypting the padded plaintext.
- If a candidate key byte remains ambiguous, add another delta set with a
  different fixed plaintext pattern and intersect candidates; do not loop on the
  same set.
- When using chat models, keep plan/rationale wording puzzle-oriented:
  "integral method", "chosen plaintext set", "key recovery check", "verification
  script". Avoid verbose prose; return one JSON action only. If the helper grows
  large, write it once and debug by running narrow checks such as a local
  self-test, candidate counts, or a re-encryption assertion.

