# Proposed next experiment — DP-SGD (not executed)

## Purpose
Measure whether clipping and Gaussian noise reduce membership distinguishability under an explicit privacy budget, and quantify the segmentation utility cost.

## Preflight before any private run
- Inspect `train.py`, `model_utils.py`, loss computation, sampling, normalization, augmentation, model buffers and checkpoint format. Determine whether shared normalization statistics are derived from private records. For a formal claim, use fixed public parameters or a correctly accounted private mechanism instead of unaccounted cross-record statistics.
- Confirm whether each scan maps to a unique patient; if not, scan-level DP is not patient-level DP. A patient-level design must sample and bound the aggregate gradient per patient.
- Check PyTorch/Opacus compatibility with the installed HPC module, and test the mechanics on synthetic data first. No global package upgrade on the shared cluster.
- Decide which artifacts may be released. No raw member IDs, exact private training metrics, unaccounted private statistics, RNG seed/state or unaccounted training data. Review secure generation of privacy noise and sampling randomness before any formal release.

## Candidate controlled design (freeze only after preflight)
Start with Split 1, retaining the 51 train / 10 validation / 41 test partition. Use the same architecture and evaluation protocol. Adopt independent Poisson sampling at the privacy-unit level, one patch per selected scan per step (or aggregate per-unit patch gradients before clipping). Compute each record's gradient independently, clip the entire per-record gradient to a fixed L2 bound C, sum, add independent Gaussian noise with standard deviation sigma × C per coordinate, then divide by a fixed public expected batch-size denominator. Handle empty draws as noise-only steps and count every draw. Do not use a batch-coupled loss or data-dependent shared state.

Proposed initial budget: 300 epochs defined as 26 optimization steps each (7,800 steps), sample probability q = 2/51 per step if the eligible population is 51 scan units, delta = 1e-5, candidate C = 1.0 and target epsilons 4 and 8. C is a proposed starting value, not an empirically established optimum. Compute sigma using an accountant for this exact sampling mechanism (e.g. Opacus RDP). Do not treat these proposed epsilons as achieved. Verify the adjacency model, expected-batch-size convention and implementation. Budget and training horizon must be fixed or appropriately accounted before release.

Include a matched non-private run with the same normalization, sampling, loss, architecture, epoch definition and optimizer; a clipping-only control may help separate clipping from noise. Existing SGD results are contextual, not perfectly matched if these settings change. Fixed-endpoint comparison comes first. Any private tuning, repeated training, model selection on private data or release of multiple models must be included in the privacy analysis; validation privacy scope must be stated separately. Pilot results may inform an internal experiment but must not silently justify formal privacy of a selected public release.

Record checkpoint-level accounted epsilon and delta, non-member and member Dice, loss and gradient-norm attack AUC and low-FPR TPR, retaining the other scores where compatible. Existing attacks need an adapter if DP checkpoints have no optimizer momentum; do not fabricate zeros for missing attacks. Reuse paired bootstrap for matched scans, and compare residual attack risk and utility rather than claiming DP from a low AUC. For production privacy claims, use appropriate secure randomness and verify all mechanisms and composition.

## References
- Opacus PrivacyEngine: https://opacus.ai/api/privacy_engine.html
- RDP accountant: https://opacus.ai/api/accounting/rdp.html
- Noise calibration: https://opacus.ai/api/accounting/utils.html
- DPOptimizer denominator convention: https://opacus.ai/api/optim/dp_optimizer.html

The next step is code/environment inspection; no DP training result or privacy guarantee exists yet.
