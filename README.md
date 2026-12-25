# SemiSL_Cls_Dash

<!-- registry:begin (Physical AI Model Taxonomy & Registry v1.3, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `perception.observed_attribute` |
| Learning paradigm (method) | semi_supervised |
| weights_origin | workshop (trained here) |
| evidence_level | smoke |
| S verdict | **pass**, seed repeats 4/4 pass (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 3).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | trained here (short fixed budget) |
| Data | Crop36, 10 % labelled |
| Verdict | **pass** - converged, above the supervised-only reference |
| Metric | test top-1 (36 classes) = **0.8986** (reference: chance / trivial baseline = 0.8574) |
| Training loss, first 10 % → last 10 % | 0.78698 → 0.08494 |
| Compute | 0.039 GPU-h on one RTX 4090, seed 777 |
| Seed repeats (778-781) | 4/4 pass |

![training loss](results/curve.png)

## Notes

Dash (Xu et al. 2021): FixMatch whose unlabelled samples are selected by a dynamic loss threshold rho_t = C gamma^-(t-1) rho_hat (C 1.0001, gamma 1.27, t = stage of 1/10 of the steps, rho_hat = mean labelled loss after warm-up); 4000 steps; seed 777

## Method and Workshop deviations

See the docstring at the top of `code/semisl_b.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/semisl_b.py --model dash
python - <<'EOF'
import json; print(json.load(open("runs/semib_dash/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
