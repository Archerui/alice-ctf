---
name: prng-analysis
description: "Analyze LCG, MT19937, time seeds, and linear states from consecutive or truncated outputs after confirming the generator and output conditions."
metadata:
  category: "crypto"
  keywords: "[\"PRNG\",\"random numbers\",\"LCG\",\"MT19937\",\"624\",\"seed\",\"time seed\",\"z3\",\"xorshift\",\"LFSR\"]"
  source: "{\"path\":\"src/alice_ctf/prompts/skills/crypto.md\",\"section\":\"PRNG checklist:\",\"start_line\":113,\"end_line\":119,\"sha256\":\"5071cdb2ea828c613f46c3482fd48fe4087a0a7959b6d42a5b7458308833d777\"}"
  resources: "[\"references/checklist.md\"]"
---

# PRNG State and Constraint Analysis

## Prerequisites
Use when a program has a reproducible pseudorandom generator and exposes outputs, a seed range, partial bits, or related state clues.

## Workflow
1. Establish the exact generator, output width, order, truncation method, and whether samples belong to the same state sequence from source code and collection method.
2. Consecutive LCG outputs may reveal modulus, multiplier, and increment. A full set of 624 MT19937 outputs can reconstruct its state; do not extend that conclusion directly to truncated outputs.
3. Enumerate time seeds only within a reasonable window supplied by the challenge. Model Python random, C rand, Java Random, xorshift, LFSR, and middle-square according to their respective implementations.
4. For partial-bit or truncated outputs, build z3 modular equations only for bit-linear/small-width generators; for truncated linear recurrences over $\mathbb{Z}/m\mathbb{Z}$ (including unknown modulus/coefficients) or 128/256-bit self-XOR / bit-rotated power-of-2 LCGs, Z3/SMT times out — load `lattice-cryptanalysis` (`references/truncated-recurrence.md` or `references/lcg-2adic-lattice.md`) instead.

## Verification and Failure Handling
Check predictions against real outputs withheld from recovery. Check for skipped draws, resets, or session changes. If predictions fail, revisit the model and sampling; fitting known samples alone is not validation.

## On-Demand Reference
`references/checklist.md` contains only the existing PRNG passage. Write recovery scripts for the current challenge; the library contains no verified instance.

## Source
Adapted only from lines 113–119 (PRNG checklist:) of `src/alice_ctf/prompts/skills/crypto.md`. Full source file SHA-256: `5071cdb2ea828c613f46c3482fd48fe4087a0a7959b6d42a5b7458308833d777`. The source provides method guidance, not a real solved challenge or a verified run record.

