# 来源检查表

来源：`src/alice_ctf/prompts/skills/crypto.md`；原文件 SHA-256：`5071cdb2ea828c613f46c3482fd48fe4087a0a7959b6d42a5b7458308833d777`。

下列段落来自项目已有文档，仅按需参考；当前题目证据和 SKILL.md 中的执行器约束优先。

## 原文 113–119 行

PRNG checklist:
- LCG: recover modulus/multiplier/increment from successive outputs.
- MT19937: 624 full outputs can reconstruct state.
- Time seed: brute force timestamps around challenge creation.
- Python `random`, C `rand`, Java `Random`, xorshift, LFSR, and middle-square
  often have small state or linear structure.
- Use z3 for truncated outputs, partial bits, and modular equations.

