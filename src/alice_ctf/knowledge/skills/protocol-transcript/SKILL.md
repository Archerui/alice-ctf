---
name: protocol-transcript
description: "For source-heavy asynchronous cryptographic protocols, save raw transcripts, inspect sender/nonce/channel semantics, and verify state transitions in one connection."
metadata:
  category: "crypto"
  keywords: "[\"protocol\",\"cryptographic protocol\",\"transcript\",\"asynchronous\",\"ACK\",\"MSGFROM\",\"Shamir\",\"Feldman\",\"committee\",\"nonce\",\"sender\"]"
  source: "{\"path\":\"src/alice_ctf/prompts/skills/crypto.md\",\"section\":\"Protocol crypto / source-heavy services:\",\"start_line\":128,\"end_line\":156,\"sha256\":\"5071cdb2ea828c613f46c3482fd48fe4087a0a7959b6d42a5b7458308833d777\"}"
  resources: "[\"references/checklist.md\"]"
---

# Stateful Cryptographic Protocol Transcripts

## Prerequisites
Use when a challenge has a stateful text protocol, message channels, participant roles, or secret sharing, and both source code and service interaction determine its behavior.

## Workflow
1. Focus source reading on message formats, state machines, sender checks, and final success conditions. Then write a driver instead of rescanning the entire source.
2. Save exact sent and received data, including channel, user, nonce, identifier, parameters, share, commitment, cookie, and ACK. Continue reading asynchronous messages after a prompt or ACK.
3. Distinguish an accepted command from an authorized sender. Once a check reveals the authorization condition, test hypotheses about identity, reconnection, state transitions, or role changes against the source.
4. If a wrapper already created the connection, drive its stdin/stdout. Use another client only if the source shows that a second external connection is possible.
5. In Shamir/Feldman/committee scenarios, first record identifier, q, g, commitments, participant list, and own share. Then focus on identity, key index, nonce, and channel checks in release/recommittee/recovery handlers.
6. If the final input is a recovered secret, put collection, state transitions, recovery/verification, exit command, and final submission in one bounded synchronous script to keep the connection continuous.

## Verification and Failure Handling
Use the actual transcript and protocol checks as evidence. An ACK does not establish authorization or possession of the secret. After rejection, save the rejection condition and revise the next hypothesis rather than repeating the same request. The current executor cannot resume a TCP session across tool calls.

## On-Demand Reference
`references/checklist.md` preserves the original protocol passage. See `general` for routine remote and PoW handling.

## Source
Adapted only from lines 128–156 (Protocol crypto / source-heavy services:) of `src/alice_ctf/prompts/skills/crypto.md`. Full source file SHA-256: `5071cdb2ea828c613f46c3482fd48fe4087a0a7959b6d42a5b7458308833d777`. The source provides method guidance, not a real solved challenge or a verified run record.

