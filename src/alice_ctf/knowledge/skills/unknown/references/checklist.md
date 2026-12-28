# 来源检查表

来源：`src/alice_ctf/prompts/skills/unknown.md`；原文件 SHA-256：`b2f82ff1949b7e4bf44477fc5db582699d7a66601344d80a3b1fb5e9b68a3044`。

下列段落来自项目已有文档，仅按需参考；当前题目证据和 SKILL.md 中的执行器约束优先。

## 原文 3–24 行

Use this when `category: unknown` or when the metadata is misleading.

Routing pass:
- Directory shape: source tree, binary, archive, pcap, image/audio, website files,
  Dockerfile, challenge service text.
- Run `file` and `strings` on the largest or most suspicious files.
- Read challenge text, README, filenames, and comments.
- If there is a remote:
  - `http/https` points to web unless it serves artifacts.
  - raw TCP with ELF attachment often points to pwn.
  - prompt/response math often points to misc or crypto.

Signals:
- ELF/Mach-O/PE with input validation: reverse first; pwn if exploitable.
- Source code for app/API: web.
- `n/e/c`, ciphertexts, keys, nonces, signatures: crypto.
- pcap, disk image, memory dump, image/audio/pdf/archive: forensics.
- Puzzle text, encodings, pyjail, esolang, automation: misc.

After classifying:
- Follow the matching skill immediately.
- If two categories apply, extract the artifact first, then solve the core.

