---
name: rsa-factorization
description: "When RSA n/e/c are available, parse and check parameters, inspect FactorDB and structural weaknesses, and verify decryption by equation."
metadata:
  category: "crypto"
  keywords: "[\"RSA\",\"n e c\",\"FactorDB\",\"factorization\",\"factoring\",\"common modulus\",\"shared prime\",\"low exponent\",\"Wiener\"]"
  source: "{\"path\":\"src/alice_ctf/prompts/skills/crypto.md\",\"section\":\"RSA checklist:\",\"start_line\":25,\"end_line\":71,\"sha256\":\"5071cdb2ea828c613f46c3482fd48fe4087a0a7959b6d42a5b7458308833d777\"}"
  resources: "[\"references/checklist.md\"]"
---

# RSA Parameters and Factorization Routes

## Prerequisites
Use when input contains an RSA public key, ciphertext, or related leak. First establish the origin, bit lengths, message encoding, and challenge use of n, e, and c.

## Workflow
1. Parse parameters from files into one script rather than repeatedly copying long integers. Inspect public keys with `openssl rsa -pubin -in key.pub -text -noout` when appropriate.
2. The original source recommends querying public factorization data first with `rsa_factordb --file chall.py`. Parse parameters from multiple files into one script. Consider the API call in the reference only when the helper is unsuitable.
3. Check returned factors against the original modulus. Compute the private key and plaintext only when the actual RSA structure and invertibility conditions hold. Inspect `decrypt_status` and plaintext bytes.
4. Without a known factorization, use evidence to check low exponent, common modulus, broadcast, close primes, small private key, cross-modulus GCD, CRT parameters, or partial leaks.
5. Attempt local factorization only for inputs of suitable size and structure. Check available tools and set timeouts. State the limitation when a large balanced random semiprime has no suitable available tool.

## Verification and Failure Handling
Check the factor product against the modulus, the private-key equations, and re-encryption before interpreting plaintext under the challenge's encoding. Known factors do not guarantee direct message recovery; a FactorDB miss does not prove the modulus has no weakness. Do not repeatedly retry an inapplicable Pollard rho or Fermat route.

## On-Demand Reference
`references/checklist.md` preserves the original RSA checklist, helper usage, and bounded command templates.

## Source
Adapted only from lines 25–71 (RSA checklist:) of `src/alice_ctf/prompts/skills/crypto.md`. Full source file SHA-256: `5071cdb2ea828c613f46c3482fd48fe4087a0a7959b6d42a5b7458308833d777`. The source provides method guidance, not a real solved challenge or a verified run record.

