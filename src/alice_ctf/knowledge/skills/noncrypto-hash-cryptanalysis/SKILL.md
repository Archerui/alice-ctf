---
name: noncrypto-hash-cryptanalysis
description: "Cryptanalysis of non-cryptographic hashes used as keyed MACs or preimage challenges (especially XXH3-64/XXH3-128): differential carry-interval seed recovery, avalanche inversion, 2D-lattice/Babai folded-product sum solving, and multi-stripe preimage synthesis."
metadata:
  category: "crypto"
  keywords: "[\"XXH3\", \"XXH3-128\", \"XXH3-64\", \"xxhash\", \"non-cryptographic hash\", \"seed recovery\", \"preimage\", \"differential collision\", \"folded multiplication\", \"avalanche\", \"SipHash\", \"MurmurHash\", \"CityHash\", \"keyed hash\"]"
  source: "{\"type\":\"curated_writeup\",\"reference\":\"General non-cryptographic hash (XXH3-128) seed-recovery and preimage cryptanalysis patterns\"}"
  resources: "[\"references/xxh3-128-internals-and-attack.md\"]"
---

# Non-Cryptographic Hash Cryptanalysis (XXH3-128 / Keyed Fast Hashes)

## Prerequisites

- Use whenever a challenge treats a fast non-cryptographic hash (`xxhash.xxh3_128`, `xxh3_64`, MurmurHash, CityHash, FNV, custom multiply-xorshift hashes) as a secret-keyed MAC, PRF, or preimage-resistant digest.
- **Never throw 64-bit multiply-xorshift hashes (like XXH3) into Z3/SAT**: 64×64 folded multiplications and avalanche blow up solver clauses and time out.
- **Never waste turns curling headers or disassembling `libxxhash.so`** in air-gapped environments: load `references/xxh3-128-internals-and-attack.md` immediately for the public XXH3-128 specification constants and pure-Python attack recipes.

## Workflow (Keyed XXH3-128 Long-Input Mode, `len > 240`)

1. **Choose clean message length = 1024 bytes**:
   - In XXH3-128 long mode (`nb_rounds = 16`, `block_len = 1024`), a 1024-byte message has `l_input = 1023`, `nb_blocks = 0`, `nb_stripes = 15`, plus the final stripe `input[-64:]` with `secret[-71:]` — **no `scramble_acc` runs at all**.
2. **Stage 1 — Differential Carry-Interval Collision Attack for the 64-bit Seed (~150 queries)**:
   - Secret words satisfy `sec[2i] = DEFAULT[2i] + seed` and `sec[2i+1] = DEFAULT[2i+1] - seed` (mod $2^{64}$).
   - **Upper 32 bits (`seed_hi`)**: Varying only the upper 32 bits of lane 0 across stripes 0..14 makes `acc[0]`'s delta linear in `s_lo[0..14]`. Partition `seed_lo` into the $\le 17$ carry-boundary intervals, build the saturated short right-kernel basis of `[[1,-1,...], [s_lo_adj[:15]]]` using a weighted `flint.fmpz_mat.lll()` (5 lines, no SageMath), guess 4 bits of `seed_hi` at a time via MITM collision queries, and extend bit-by-bit to all 32 upper bits.
   - **Lower 32 bits (`seed_lo`)**: Fix stripe 0..3 lane-0 upper halves to `s_hi[0], s_hi[1]^1, s_hi[2]^3, s_hi[3]` (zeroing products in stripes 0 & 3, leaving linear coefficients 1 and 3 on stripes 1 & 2) and recover `seed_lo` bit-by-bit via 1 collision query per bit. Verify the recovered 64-bit seed against a fresh oracle output.
3. **Stage 2 — Arbitrary 128-bit Preimage Construction (~2 seconds offline)**:
   - Invert `avalanche` on both 64-bit halves (`rshift_inv(x, 32)`, multiply by `PRIME_MX1^-1 mod 2^64`, `rshift_inv(x, 37)`).
   - Invert `merge_accs` simultaneously for both halves by zeroing lanes `2, 4, 6` of the low-half key XORs (fixing `acc[0,1,2,4,6]`), leaving `acc[3,5,7]` free to hit the high half via `sum_{j=1}^3 fold(m_j, v_j) ≡ T (mod 2^64)`.
   - Solve the 3-term folded-product sum using **2D Gauss lattice reduction** on `[[-2^64, 1], [m_j, 0]]` + Babai nearest-plane along the diagonal `(c, c)` + MITM (15 lines pure Python, ~2 seconds).
   - Fix bytes 128..1024 to arbitrary padding, invert the final stripe and stripes 14..2 backward, and hit the target 8-lane accumulator in **stripes 0 and 1** by zeroing each stripe's 32×32 product (`stripe0_hi = sec0_hi`, `stripe1_lo = sec1_lo`).
4. **Verify & Submit**:
   - Locally verify `xxh3_128_digest(payload, recovered_seed) == target_digest` before submitting to the remote service.

## Verification & Failure Handling
- Always verify the recovered 64-bit seed against a fresh oracle query on a random 1024-byte payload before running preimage synthesis.
- Locally verify `xxh3_128_1024(payload, derive_secret(seed)) == target_digest` before submitting to the remote flag mode (keeps oracle traffic minimal and avoids wasting the server alarm timeout).
- If `solve_fold_sum` misses a match on the first target sample, retry with a fresh random perturbation around `target_t - mean`.

## On-Demand Reference
Load `references/xxh3-128-internals-and-attack.md` for the complete public XXH3-128 specification (`SECRET_DEFAULT`, primes, long-mode equations) and exact pure-Python implementations of saturated LLL right-kernel, 2D Gauss/Babai folded-product solver, and 2-stripe synthesis.
- If the challenge pairs a custom XXH3 **equality-only oracle** with a **SHA-256 source-fault oracle** (e.g. `r24` + `thr35`), also read case `sha256-fault-8round-bridge-and-xxh3-carry-automaton` for the exact 8-round SHA-256 bridge + carry-automaton seed recovery (and reuse the 2-second 2D Gauss/Babai 3-term `fold64` solver for preimage synthesis!).
