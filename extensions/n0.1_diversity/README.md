# N0.1 — Structural exploration vs reward design

Canonical (letter-artifact-free) structure counts per prompt among all /
answer-correct / verified-correct samples; distinct-4-gram lexical proxy.
Run: `python run.py`. Outputs: `results/diversity_tables.csv`, `summary.json`.
Result: teachers distinct structures 30.5 (base) → 13.1 (outcome) → ~10 (process):
process supervision prunes exploration ~25% beyond RLVR's known collapse.
Caveat (code review): `distinct_correct` ≈ extra-step variation only — the gold DAG
admits one valid derivation structure by construction; do not read it as "diversity
of genuinely different valid derivations".
