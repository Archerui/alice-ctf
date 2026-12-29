# Source Checklist

Source: `src/alice_ctf/prompts/skills/crypto.md`; full source file SHA-256: `5071cdb2ea828c613f46c3482fd48fe4087a0a7959b6d42a5b7458308833d777`.

The passages below come from existing project documents and are for on-demand reference. Evidence from the current challenge and the executor constraints in SKILL.md take precedence.

## Original lines 113–119

PRNG checklist:
- LCG: recover modulus/multiplier/increment from successive outputs.
- MT19937: 624 full outputs can reconstruct state.
- Time seed: brute force timestamps around challenge creation.
- Python `random`, C `rand`, Java `Random`, xorshift, LFSR, and middle-square
  often have small state or linear structure.
- Use z3 for truncated outputs, partial bits, and modular equations.

