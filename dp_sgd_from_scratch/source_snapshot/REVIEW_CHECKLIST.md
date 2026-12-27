# Review request — correctness first, then utility

Please review the latest K4 implementation first, not every historical snapshot. Can you identify a bug, design mismatch or plausible optimization issue explaining the large gap between clipped control and noisy training? Please cite filename/function/line and suggest a small reproducible test or change. Distinguish confirmed defects from hypotheses.

## P0: DP mechanism correctness

- `dp_optimizer.py::sample_poisson`: independent Bernoulli inclusion, no duplicate or forced nonempty resampling; fixed q even under add/remove-one-scan adjacency.
- `private_step` / `clip_scan_gradient`: gradient of one scan only, joint norm across parameters; unused parameters zeroed before clipping and still noised. Check all trainable parameters are covered; no cross-record state.
- `noisy_average`: independent Gaussian coordinates, SD sigma*C before division by fixed denominator; no division by realized batch size; noise on empty steps; accountant records one update per logical step with matching q and sigma. Review finite-precision and PRNG limitations; standard seed-based RNG is not an audited secure Gaussian implementation.
- `multipatch.py::mean_scan_loss`: average the *scalar patch losses* within one scan, then differentiate and clip once; not four independently clipped records. Compare K1 and K4 tests.
- `train_dp.py::check_model` and upstream `model_utils.py` / `train.py`: inspect InstanceNorm behavior, absence of cross-record operations/state, correct loss reduction, class handling, augmentation and padding. Fixed normalization differs from original data-dependent cohort statistics.
- `run_steps` and real-data entry point: verify optimizer LR/momentum/Nesterov/weight decay, fixed q, C and denominator, fixed update schedule and accountant history. Inspect whether noise amplification or weight scale is a utility issue rather than a DP-accounting bug.
- `train_dp_multipatch.py`: verify independent sampling/augmentation/noise streams, calibration and per-run accounting (actual steps, not the historical eps8 label). Check RDP order-range warning; use a wider order grid for verification if needed, without changing executed history. Inspect whether model/data checks or errors could leak via release decisions.
- `scaling_protocol.py`, `multipatch_protocol.py`: verify frozen partitions, scan-level (not patient-level) disjointness, file hashes, parent binding. Review data-dependent selection/validation separately from mechanism. Do not infer end-to-end DP from unit tests.

## P1: Utility failure investigation

- Compare gradient/noise units and SGD update magnitude against the clipped zero-noise control; check gradient flow and actual parameter updates, loss on foreground, label mapping, prediction logits. Prefer isolated tests on synthetic or approved independent public data before accessing sensitive statistics.
- `D1_gradient_diagnostic_v1/diagnose.py`: check the definition of directional SNR, coherence (norm of clipped sum / sum of clipped norms), clipping frequency, foreground fraction, and treatment of empty batches. These are static snapshots, not a causal analysis; no actual noise draw or training update in this diagnostic. The hypothetical noise scale is also used on the control snapshot. Restricted metrics can be inspected only in the approved environment.
- The observed failure persists across batch size, LR, momentum, dataset expansion and K4. Check whether the reduction in C might lower absolute noise while also lowering the signal/effective step size. Proposed C=.25 / .10 matched control + DP experiments are **not run yet**. Any tuning based on non-DP diagnostics is exploratory and outside the single-run privacy guarantee.
- Consider a synthetic noise-dose experiment, fixed clipping sweep, larger batch at N200 with recalibrated sigma, or independent public pretraining with verified disjointness. Do not initialize a purported private model from a non-private model trained on the protected scans.

## P2: Final evaluation / release

- Confirm exact upstream code version on HPC; review preprocessing and patient grouping. The archive alone is insufficient for this check.
- Freeze configuration; account for adaptive choices and composition before release. Standard RNG and numerical security need independent review.
- Check model compatibility with existing MIA pipeline. Evaluate privacy and utility together; a low MIA AUC for an unusable model is not a successful mitigation. Do not tune on reserved 41 non-members.
- Report negative findings and outstanding risks. D1.1 early stopping and D2 release minimization are separate mitigations; not part of this DP code package.

## Suggested feedback

File/function | issue | severity | evidence | minimal regression test or fix | effect on privacy assumptions / utility.
