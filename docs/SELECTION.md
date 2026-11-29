# Selections made on validation

Every choice here uses the validation split only (50 passages, 21 with at least one requirement),
as fixed in `PREREGISTRATION.md`. The test and held-out splits have not been used by any system
chosen here. Table: `uv run python -m rail_extract.tune_table`.

## LoRA configuration: C2

C2 (r=16, learning rate 1e-4, 4 epochs, attention layers) had the highest validation F1 of C1 to C8
at seed 1: 0.639. The configurations ranged from 0.56 to 0.64. No interval has been computed for
these gaps, and with this few passages they should not be read as real differences.

## L*: L1 (unconstrained)

| Seed | L1 F1 | L2 F1 |
|---|---|---|
| 1 | 0.639 | 0.595 |
| 2 | 0.650 | 0.586 |
| 3 | 0.702 | 0.631 |
| Mean | 0.663 | 0.604 |

The pre-registered rule is the higher three-seed mean, so L* = L1.

**Caveat for the report.** L1 and L2 produce different text on only 1 or 2 of the 50 passages per
seed. In all three seeds, one of them is `tsi-prm:Appendix M §M.2 CHARACTERISTICS#1`, whose gold
answer is empty. L1 writes invalid JSON there, which scores as an empty prediction (the
pre-registered rule) and so counts as correct. L2 forces valid JSON and returns 9 to 11
requirements, all counted as false positives. Part of L1's lead therefore comes from failing in a
way that happens to score well. The rule is applied unchanged; the report must show this.
