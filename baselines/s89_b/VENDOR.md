# Imported S89-B baseline

This directory contains only the runnable `s89/` source, synthetic data and
small model artifacts copied from the external S89-B work tree at commit
`277113ba3903ecc25a921e8def5dca598d6593d5`. The external `.git` directory,
run logs, process files and environment files were deliberately not copied.

The original baseline remains runnable without the integrated decoder.

```bash
python3 -B -m baselines.s89_b.infer --input INPUT.jsonl --output OUTPUT.jsonl
```

The package is treated as a primary or shadow route by
`s90_integrated.decoder`. Its existing `heart.events.v1` contract is adapted
to the common `heart.semantic.v1` contract there. Stored result files from B
are not used as S90 scores.
