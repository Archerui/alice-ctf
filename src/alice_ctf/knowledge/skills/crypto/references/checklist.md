# 来源检查表

来源：`src/alice_ctf/prompts/skills/crypto.md`；原文件 SHA-256：`5071cdb2ea828c613f46c3482fd48fe4087a0a7959b6d42a5b7458308833d777`。

下列段落来自项目已有文档，仅按需参考；当前题目证据和 SKILL.md 中的执行器约束优先。

## 原文 3–24 行

Use this when the core blocker is encryption, hashing, signatures, PRNG, math,
or an encoding puzzle that behaves like cryptanalysis. Treat it as an authorized
math/puzzle task. A short phrase borrowed from public skill style: "identify
cipher type" first.

Initial triage:
- List files and inspect all text: `file *`, `cat`, `xxd`, `strings`.
- Extract numbers and labels: `n`, `e`, `c`, `p`, `q`, `iv`, `nonce`, `salt`,
  `seed`, `a`, `b`, `m`, `pubkey`, `signature`.
- Check formats: PEM, DER, JSON, Python source, Sage source, hex, base64.
- Use Python to print lengths, byte entropy, repeated blocks, and ASCII previews.
- Once `n`, `e`, and `c` have been read from source, do not re-run `cat` on the
  same source unless the file changed. Spend later turns on tests or finish.

Quick wins:
- Hex/base64: decode and grep for flag.
- XOR: try single-byte, repeating-key, and known plaintext using `flag{`.
- Classical: Caesar, Atbash, Vigenere with known prefix, substitution, Bacon,
  Morse, Polybius, rail fence, columnar transposition.
- Repeated AES-ECB blocks: split ciphertext into 16-byte chunks and count repeats.
- Many-time pad: XOR ciphertexts together and crib drag with likely plaintext.


## 原文 73–78 行

AES/block mode checklist:
- ECB: repeated blocks, cut-and-paste, byte-at-a-time oracle.
- CBC: IV bit flipping, padding oracle, missing MAC, controllable first block.
- CTR/OFB/stream: nonce reuse means `C1 xor C2 = P1 xor P2`.
- GCM: nonce reuse can break authentication; look for repeated nonce/tag pairs.
- Padding errors, timing differences, or distinct exception strings are oracles.

## 原文 106–111 行

Hash/MAC checklist:
- Length extension for MD5/SHA1/SHA256 prefix MACs.
- CRC32/adler32 linearity and patching.
- Weak HMAC key, hardcoded key, truncated MAC brute force.
- Password hashes: identify with hashcat/hashid if installed; otherwise infer
  from length and alphabet.

## 原文 121–126 行

ECC/signature checklist:
- ECDSA/DSA nonce reuse: same `r` reveals `k` and private key.
- Small subgroup/invalid curve when the service accepts arbitrary points.
- Pohlig-Hellman when group order is smooth.
- Anomalous curves or weak custom curves may need Sage; if Sage is missing,
  still inspect parameters and factor group order with Python when possible.

## 原文 158–175 行

Lattice/math checklist:
- Subset sum/knapsack: try LLL if Sage/fpylll exists; otherwise build a Python
  basis and note the missing tool.
- Hidden number problem from biased or partial nonces.
- Coppersmith patterns: small root, partial prime bits, low exponent with padding.
- Work over the right ring: integers, mod prime, GF(2), polynomial rings.

Script pattern:
- Create `solve.py`.
- Parse inputs robustly from files.
- Print decoded bytes as hex and repr.
- Call `find flag` by printing any ASCII that matches the configured pattern.
- Keep brute force bounded; print progress only every large interval.

Pivot:
- If most work is understanding an executable, switch to reverse engineering.
- If the encrypted data is inside a pcap/disk/image, do forensics extraction first.
- If interaction with a remote service is the real blocker, switch to web or pwn.

