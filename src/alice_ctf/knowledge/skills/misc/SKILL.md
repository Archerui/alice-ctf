---
name: misc
description: "Classify and automate encoding layers, pyjails, interactive quizzes, custom languages, games, and AI/ML puzzles."
metadata:
  category: "misc"
  keywords: "[\"misc\",\"miscellaneous\",\"encoding\",\"decoding\",\"pyjail\",\"esolang\",\"QR\",\"game\",\"automation\",\"interactive\"]"
  source: "{\"path\":\"src/alice_ctf/prompts/skills/misc.md\",\"section\":\"# Misc Skill\",\"start_line\":1,\"end_line\":45,\"sha256\":\"0a25f2d68e55b15bc1e636b3630347236fe81b89b342cb5d21196b9ea9d2c356\"}"
  resources: "[\"references/checklist.md\"]"
---

# Miscellaneous Triage and Interaction Automation

## Prerequisites
Use when evidence does not clearly point to Web, Pwn, Rev, Crypto, or Forensics, or when the challenge centers on encoding, a restricted interpreter, or repeated interaction.

## Workflow
1. Identify attachment types, differences, and sample patterns. If a service is present, make one minimal interaction and save the transcript.
2. Decode one layer at a time, checking byte format and changes at each step. For QR codes and barcodes, check available decoders and image transformations.
3. For pyjails, establish constraints from the version and errors before small permissibility checks. Put reading, parsing, computation, and responses for interactive quizzes in one deterministic script.
4. For custom languages or VMs, identify the syntax and necessary subset. For games, inspect saves, checksums, RNG, and scripts. For AI/ML files, inspect format, preprocessing, labels, and configuration.
5. Load the closest specialized Skill as soon as the route becomes clear.

## Verification and Failure Handling
Keep input and output artifacts for every transformation layer. Successful decoding alone does not solve the challenge. An interaction script should verify the server's response, not merely successful transmission. Keep evidence for ruled-out encoding or interpreter hypotheses.

## On-Demand Reference
`references/checklist.md` preserves the original encoding and category checks.

## Source
Adapted only from lines 1–45 (# Misc Skill) of `src/alice_ctf/prompts/skills/misc.md`. Full source file SHA-256: `0a25f2d68e55b15bc1e636b3630347236fe81b89b342cb5d21196b9ea9d2c356`. The source provides method guidance, not a real solved challenge or a verified run record.

