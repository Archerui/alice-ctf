---
name: reduced-aes-integral
description: "Use delta-set integral recovery and re-encryption checks for source-confirmed four-round AES with no final MixColumns and chosen plaintexts under one session key."
metadata:
  category: "crypto"
  keywords: "[\"AES\",\"four round\",\"4-round\",\"reduced rounds\",\"Square\",\"integral\",\"integral cryptanalysis\",\"delta set\",\"S_inv\",\"MixColumns\"]"
  source: "{\"path\":\"src/alice_ctf/prompts/skills/crypto.md\",\"section\":\"Reduced-round AES / Square-style integral puzzles:\",\"start_line\":80,\"end_line\":104,\"sha256\":\"5071cdb2ea828c613f46c3482fd48fe4087a0a7959b6d42a5b7458308833d777\"}"
  resources: "[\"references/checklist.md\"]"
---

# Four-Round AES Integral Checks

## Prerequisites
The source must confirm a four-round AES structure with the required integral property, no final MixColumns, and chosen-plaintext queries under one session key. Fewer than five rounds alone do not establish that the byte test below applies.

## Workflow
1. Put a local random-key self-check, queries within one session, and final verification in one `solve.py`. Reproduce the challenge's byte/matrix conversion, inverse S-box, and key expansion rules.
2. Construct a 256-block delta set by varying one byte through every value while holding the others fixed. Save the encrypted flag and query ciphertexts from that session.
3. For each ciphertext byte and candidate final-round key byte g, check `xor(S_inv[c_byte ^ g]) == 0` over the set.
4. Intersect candidates from more delta sets with different fixed patterns until each byte has one candidate. Repeating the same set does not resolve ambiguity.
5. Recover the final-round key, reverse the challenge's key schedule, decrypt, and handle padding.

## Verification and Failure Handling
Pass the local random-key self-check before remote queries, then re-encrypt padded plaintext and compare it with the original ciphertext. If results are unexpected, check round structure, byte layout, inverse tables, and whether the session key changed. This library records a method template, not a real challenge key or verified result.

## On-Demand Reference
`references/checklist.md` preserves the existing four-round AES passage.

## Source
Adapted only from lines 80–104 (Reduced-round AES / Square-style integral puzzles:) of `src/alice_ctf/prompts/skills/crypto.md`. Full source file SHA-256: `5071cdb2ea828c613f46c3482fd48fe4087a0a7959b6d42a5b7458308833d777`. The source provides method guidance, not a real solved challenge or a verified run record.

