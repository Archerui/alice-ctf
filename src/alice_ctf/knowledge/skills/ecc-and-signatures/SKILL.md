---
name: ecc-and-signatures
description: "Cryptanalysis of elliptic-curve signatures, threshold/blind signing protocols, and isogeny key-exchange oracles: ECDSA nonce reuse & Polynonce recurrences, concurrent blind Schnorr ROS one-more forgery, Paillier-MPC smooth-modulus CRT leaks, and CSIDH 4-isogeny CI-HNP."
metadata:
  category: "crypto"
  keywords: "[\"ECDSA\", \"Schnorr\", \"blind Schnorr\", \"ROS\", \"one-more forgery\", \"Polynonce\", \"polynomial nonce\", \"nonce reuse\", \"nonce recurrence\", \"secp256k1\", \"threshold ECDSA\", \"CGGMP21\", \"Paillier\", \"CSIDH\", \"isogeny\", \"CI-HNP\", \"4-isogeny\", \"Montgomery curve\"]"
  source: "{\"type\":\"curated_writeup\",\"reference\":\"General ECC signature, blind Schnorr ROS, threshold MPC, and CSIDH isogeny cryptanalysis patterns\"}"
  resources: "[\"references/signature-and-isogeny-attacks.md\"]"
---

# Elliptic-Curve Signatures, Threshold Protocols & Isogeny Cryptanalysis

## Prerequisites

- Use whenever the target involves ECDSA / Schnorr / blind signing / threshold ECDSA (Paillier-based MPC) or CSIDH / Montgomery-curve isogeny oracles.
- First verify exact curve parameters ($p, a, b, G, n$), hash-to-integer convention (byte order, truncation, mod $n$ reduction), signature verification sign (`s*G == R + c*X` vs `R - c*X`), and whether low-$s$ normalization is applied.

## Workflow

| Observed structure | Recommended primitive | Do NOT apply when |
| --- | --- | --- |
| ECDSA signatures sharing identical $r$ (or linearly related nonces $k_2 = a k_1 + b$) | **Direct Modular Elimination** | Nonces are independent (check $r_i = r_j$ and $k_i = P(i)$ first). |
| 5+ ECDSA signatures with no obvious bias where index-polynomial $k_i = P(i)$ fails | **Polynonce Recurrence Determinant** (`k_{i+1} = f(k_i) mod n`) | Signatures come from different private keys or random nonces. |
| Biased / partially leaked ECDSA/DSA nonces ($k_i < B$ or known bits) | **HNP / Kannan Embedding** (load `lattice-cryptanalysis`) | Bias is $< 1$ bit with too few samples. |
| Blind Schnorr oracle allowing $\ge \lceil \log_2 n \rceil$ (e.g. 256) **concurrent** open sessions | **Benhamouda et al. Polynomial-Time ROS Attack** | Oracle strictly enforces sequential sessions (max 1 open session at a time). |
| Threshold ECDSA / Paillier MPC (e.g. CGGMP21 Aff-G) failing to validate peer Paillier modulus $N$ (no Blum/no-small-factor ZK proof) | **Smooth-Factor Malicious Paillier Modulus + CRT Share Extraction** | Protocol verifies proper Ring-Pedersen & no-small-factors proofs on $N$. |
| CSIDH / Montgomery-curve oracle leaking top bits of shared secret $A_{\text{shared}}$ ($> \frac{13}{24}\log_2 p$ bits known) | **4-Isogeny Commutativity + Multivariate Coppersmith** (`flatter` + modular GB/CRT or `cuso`) | Oracle rejects arbitrary non-canonical curves or leaks $< \frac{13}{24}\log_2 p$ bits. |

## Verification & Failure Handling

- Always verify recovered private keys against the public key (`d * G == Q`) and verify forged signatures locally using the challenge's exact verification equation before calling a one-shot remote `submit` / `check`.
- Load `references/signature-and-isogeny-attacks.md` for exact formulas, sign conventions, and step-by-step implementations.
