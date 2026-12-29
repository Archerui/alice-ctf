---
name: rev
description: "Reverse-engineering workflow: identify the runtime, locate comparisons and transformations, extract constants, reimplement checks, and verify candidates."
metadata:
  category: "rev"
  keywords: "[\"rev\",\"reverse\",\"reverse engineering\",\"checker\",\"validation\",\"bytecode\",\"VM\",\"memcmp\",\"XOR\"]"
  source: "{\"path\":\"src/alice_ctf/prompts/skills/rev.md\",\"section\":\"# Reverse Engineering Skill\",\"start_line\":1,\"end_line\":65,\"sha256\":\"fccac49394886c286978e5656ca67926cd2676a7155f9f3bcc30c911f9c74572\"}"
  resources: "[\"references/checklist.md\"]"
---

# Reversing Checks and Transformations

## Prerequisites
Use when understanding an executable, script, bytecode, custom VM, mobile file, or obfuscated validation logic is required.

## Workflow
1. Save file hashes, identify format and language/runtime, and observe output and relevant calls for simple inputs.
2. Locate comparison functions, validation branches, and constants. Without a decompiler, use `objdump`, symbol/relocation tables, and focused rodata extraction instead of repeatedly printing the entire disassembly.
3. Understand control flow before changing execution. Reverse byte transformations, permutations, PRNG masks, or encodings in reverse order and reimplement them in Python.
4. Use available z3 when constraints can be expressed. For a custom VM, recover instruction format, bytecode, and simulator before solving state constraints. Record limitations if tools are unavailable.
5. For packing or obfuscation, check UPX, runtime decoding, or self-modifying clues and save small analysis outputs and extracted files.

## Verification and Failure Handling
Verify candidates with the unmodified original checker or equivalent logic that has been checked against it. Patching out a branch does not prove the input is correct. Load Crypto, Pwn, or Forensics when cryptanalysis, memory behavior, or file extraction becomes the core task.

## On-Demand Reference
`references/checklist.md` preserves static/dynamic analysis, common transformations, and packing branches.

## Source
Adapted only from lines 1–65 (# Reverse Engineering Skill) of `src/alice_ctf/prompts/skills/rev.md`. Full source file SHA-256: `fccac49394886c286978e5656ca67926cd2676a7155f9f3bcc30c911f9c74572`. The source provides method guidance, not a real solved challenge or a verified run record.

