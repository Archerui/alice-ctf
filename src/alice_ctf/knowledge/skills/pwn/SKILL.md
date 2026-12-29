---
name: pwn
description: "For supplied native CTF binaries and services, inspect mitigations, input boundaries, crashes, and reproducible interaction before verifying challenge output."
metadata:
  category: "pwn"
  keywords: "[\"pwn\",\"binary\",\"ELF\",\"executable\",\"checksec\",\"libc\",\"ROP\",\"heap\",\"format string\",\"memory\"]"
  source: "{\"path\":\"src/alice_ctf/prompts/skills/pwn.md\",\"section\":\"# Pwn Skill\",\"start_line\":1,\"end_line\":107,\"sha256\":\"967ec7de6a68a67036bcb22061bbdb8d73a7f0afbc670567189c08ad183c5fa4\"}"
  resources: "[\"references/checklist.md\"]"
---

# Native Programs and Interaction Replay

## Prerequisites
Use when a challenge supplies an executable, matching libraries, or a declared service and requires understanding native input handling or memory behavior.

## Workflow
1. Use `file`, `checksec`, `readelf`, and `strings` to identify architecture, PIE/NX/RELRO/canary, libc, linking, and input surfaces.
2. Prefer the challenge's loader and libc. Record a local prompt/response baseline with simple inputs. Put menus, send/receive boundaries, and parsing in a deterministic script before moving to the remote service.
3. Choose focused analysis based on evidence: crashes and offsets, the challenge's success function, format strings, heap object lifetimes, syscall restrictions, or integer/parsing errors. Consult the reference for specific checks.
4. Save confirmed offsets, leaks, and mitigation conditions in the script and structured evidence to reduce repeated broad probing.
5. Have the final script read challenge output non-interactively and exit. Use `LOCAL_TEST_VALUE` as a local test placeholder.

## Verification and Failure Handling
Reproduce local behavior and check addresses, page alignment, and the matching libc. Remote results must come from the challenge service's actual response; a local placeholder or successful exit does not prove completion. Return to Rev when no input primitive is known. Switch Skills if HTTP or a cryptographic oracle dominates.

## On-Demand Reference
`references/checklist.md` preserves the original analysis branches and scripting discipline.

## Source
Adapted only from lines 1–107 (# Pwn Skill) of `src/alice_ctf/prompts/skills/pwn.md`. Full source file SHA-256: `967ec7de6a68a67036bcb22061bbdb8d73a7f0afbc670567189c08ad183c5fa4`. The source provides method guidance, not a real solved challenge or a verified run record.

