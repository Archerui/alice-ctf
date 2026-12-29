---
name: forensics
description: "Identify archives, pcaps, disk and memory images, media, and documents while preserving originals and tracing each extraction and decoding step."
metadata:
  category: "forensics"
  keywords: "[\"forensics\",\"evidence\",\"pcap\",\"archive\",\"PNG\",\"LSB\",\"disk\",\"memory\",\"stego\",\"audio\",\"steganography\"]"
  source: "{\"path\":\"src/alice_ctf/prompts/skills/forensics.md\",\"section\":\"# Forensics Skill\",\"start_line\":1,\"end_line\":70,\"sha256\":\"0c79bf358141c860073ce5f3dce74e5edea83b7976e0e8ad7cac778bcad19d4a\"}"
  resources: "[\"references/checklist.md\"]"
---

# Forensic Extraction and Provenance

## Prerequisites
Use for disk or memory images, pcaps, logs, archives, images or audio, documents, core dumps, Docker layers, or files to be recovered.

## Workflow
1. Save file hashes and inspect magic bytes, sizes, metadata, archive listings, and relevant strings. Work in `extract/` and preserve the originals.
2. List archive contents before extracting, and save the result of each layer. Look for password clues in the prompt, filenames, comments, and strings.
3. Choose the reference branch by format: image channels/LSB/trailing data, pcap sessions/stream reconstruction, disk/memory traces, PDF/Office objects, audio signals, or Git/Docker history.
4. If a tool is unavailable, use a lightweight alternative from the original text, such as tcpdump, strings, or Python. Record each extraction's input, parameters, output, and artifact in a script.
5. If an extracted object is ciphertext, an executable, or Web source code, switch to the corresponding core Skill.

## Verification and Failure Handling
Confirm results by parsing file formats, checking reconstruction order, and repeating extraction. Keep the provenance chain, not just the final string. If nothing is found, try another evidence-supported channel or format hypothesis without damaging the original.

## On-Demand Reference
`references/checklist.md` preserves the original format branches and tool alternatives.

## Source
Adapted only from lines 1–70 (# Forensics Skill) of `src/alice_ctf/prompts/skills/forensics.md`. Full source file SHA-256: `0c79bf358141c860073ce5f3dce74e5edea83b7976e0e8ad7cac778bcad19d4a`. The source provides method guidance, not a real solved challenge or a verified run record.

