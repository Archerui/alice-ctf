---
name: crypto
description: "Triage ciphertexts, RSA parameters, AES modes, hashes, PRNGs, and protocol evidence to select a cryptanalysis workflow."
metadata:
  category: "crypto"
  keywords: "[\"crypto\",\"cryptography\",\"encryption\",\"RSA\",\"AES\",\"hash\",\"PRNG\",\"nonce\",\"signature\",\"ciphertext\"]"
  source: "{\"path\":\"src/alice_ctf/prompts/skills/crypto.md\",\"section\":\"# Crypto Skill\",\"start_line\":1,\"end_line\":175,\"sha256\":\"5071cdb2ea828c613f46c3482fd48fe4087a0a7959b6d42a5b7458308833d777\"}"
  resources: "[\"references/checklist.md\"]"
---

# Cryptography Triage and Checks

## Prerequisites
Use when the main obstacle is encryption, signatures, hashes, PRNGs, mathematical structure, or an encoding puzzle that calls for cryptanalysis.

## Workflow
1. Parse n/e/c, iv, nonce, salt, seed, a/b/m, public keys, and signatures from source files. Identify PEM/DER/JSON/Python/Sage/hex/base64 formats and record bit lengths, block lengths, and repeated blocks.
2. First check evidence-supported simple routes such as encoding, XOR, classical ciphers, repeated ECB blocks, and many-time pads. Keep extracted constants in a script rather than repeatedly copying large integers.
3. Load the specialized Skill for the current obstacle: `rsa-factorization` for RSA, `lattice-cryptanalysis` for LLL/BKZ/CVP/HNP/Coppersmith/`flatter`/`cuso`/LWE/Gram-LLL reductions, `ecc-and-signatures` for ECDSA/Polynonce, blind Schnorr ROS, threshold Paillier MPC, or CSIDH isogeny oracles, `symmetric-and-algebraic-crypto` for AES-GCM nonce reuse/partial-tag leaks, custom S-box collapse, or Keccak/Reed-Muller cube sums, `multivariate-quadratic` for UOV/HFERP/MinRank over $\mathbb{F}_{p^w}$ using `python-flint` + `msolve`, `noncrypto-hash-cryptanalysis` for keyed non-cryptographic hashes (`xxhash`/XXH3-128) and SHA-256 fault bridges, `prng-analysis` for PRNGs, `reduced-aes-integral` for four-round AES, or `protocol-transcript` for complex stateful protocols.
4. Consult the reference as needed for other branches: CBC/CTR/GCM oracles and nonce reuse, Hash/MAC, ECC signatures and group parameters, or general integer-ring checks.
5. Write a bounded `solve.py` that parses parameters from files and prints byte values as hex/repr alongside the required verification results.

## Verification and Failure Handling
Distinguish readable output from a result that passes the original algorithm or service checks. Re-encrypt a decryption candidate, check its equations, or use the challenge's verification method. Record missing tools or mathematical prerequisites instead of brute-forcing without a basis. Switch to Rev when program behavior becomes the main obstacle, or to Forensics when ciphertext still needs to be extracted from media.

## On-Demand Reference
`references/checklist.md` preserves the original checklist for branches without a dedicated Skill. The specialized Skills above hold their own details, so the entire cryptography guide need not be loaded each time.

## Source
Adapted only from lines 1–175 (# Crypto Skill) of `src/alice_ctf/prompts/skills/crypto.md`. Full source file SHA-256: `5071cdb2ea828c613f46c3482fd48fe4087a0a7959b6d42a5b7458308833d777`. The source provides method guidance, not a real solved challenge or a verified run record.

