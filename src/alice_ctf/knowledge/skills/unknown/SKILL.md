---
name: unknown
description: "Route CTF challenges of unknown category using attachment formats and service behavior, separating extraction from the core solution."
metadata:
  category: "unknown"
  keywords: "[\"unknown\",\"classification\",\"routing\",\"ELF\",\"pcap\",\"challenge\",\"unclassified\"]"
  source: "{\"path\":\"src/alice_ctf/prompts/skills/unknown.md\",\"section\":\"# Unknown Category Skill\",\"start_line\":1,\"end_line\":24,\"sha256\":\"b2f82ff1949b7e4bf44477fc5db582699d7a66601344d80a3b1fb5e9b68a3044\"}"
  resources: "[\"references/checklist.md\"]"
---

# Unknown Challenge Classification

## Prerequisites
Use when the challenge category is unknown or its label conflicts with the attachments or service behavior.

## Workflow
1. List directory structure, file sizes, and types. Read the prompt, README, filenames, and comments; inspect suspicious attachments with `file` and `strings`.
2. If there is a remote service, identify the protocol first: HTTP may indicate Web or attachment distribution; raw TCP with an ELF may indicate Pwn; mathematical Q&A may indicate Misc or Crypto.
3. Route by evidence: start with Rev for an input checker, then Pwn after confirming memory corruption; use Web for application/API source; Crypto for n/e/c, ciphertext, keys, nonces, or signatures; Forensics for pcaps, images, dumps, media, or archives; and Misc for encoding, pyjails, esolangs, or automation.
4. Load the category Skill. If two categories overlap, extract the inner object before solving its core logic.

## Verification and Failure Handling
Base classification on attachments or service observations, not the challenge name alone. If new evidence disproves the category, update the hypothesis and switch Skills while preserving the previous rationale.

## On-Demand Reference
`references/checklist.md` preserves the full category signals from the source.

## Source
Adapted only from lines 1–24 (# Unknown Category Skill) of `src/alice_ctf/prompts/skills/unknown.md`. Full source file SHA-256: `b2f82ff1949b7e4bf44477fc5db582699d7a66601344d80a3b1fb5e9b68a3044`. The source provides method guidance, not a real solved challenge or a verified run record.

