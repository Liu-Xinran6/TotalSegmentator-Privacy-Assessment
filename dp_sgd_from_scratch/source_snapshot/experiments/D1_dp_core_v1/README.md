# D1 DP-SGD core prototype v1

Synthetic-data development package only. Run from this directory:

```bash
python -m unittest discover -s tests -v
```

Locally verified on PyTorch 2.10.0 CPU; HPC PyTorch 2.1.2 and real 3D model integration are not yet tested. RecordingAccountant is a test double, not an RDP accountant. The production experiment must pass an actual Opacus RDPAccountant. No patient data, trained model or private RNG state is included.

Proposed configuration (not a frozen production protocol): add/remove-one-preprocessed-scan adjacency, fixed public reference cohort size 51, q=2/51 independent Bernoulli scan sampling, fixed denominator 2, one independently augmented patch per selected scan, 26 logical steps per nominal epoch, 300 epochs (7800 steps), global per-scan L2 clipping C=1, delta=1e-5. User's HPC Opacus 1.4.0 calibration: sigma=4.091796875 gives epsilon=3.997541960700578; sigma=2.33154296875 gives epsilon=7.999867123909761. A sigma=0 clipped non-DP control uses the same data transform, sampling and gradient normalization; it isolates the addition of noise conditional on clipping. It has no finite accounted privacy guarantee. Original SGD differs in additional ways and is a contextual comparison only.

Candidate fixed transform for input known to be HU: clip to [-1024,2000], subtract midpoint 488, divide by half-range 1512. These are constants derived from the range in common.py, not population estimates. Verify NPZ intensity meaning and upstream per-record preprocessing before applying. Do not claim patient-level or end-to-end DP without checking record linkage, cohort construction, preprocessing, and all releases. A fixed denominator and sampling rate must remain constant under the chosen neighboring relation. No data-dependent training length or hyperparameter changes on private data without accounting. The numerical budget applies to the specified ideal Gaussian mechanism, not an audited implementation. Ordinary NumPy/PyTorch RNGs are research-only; use independent private randomness, never publish noise or sampling seeds, and review secure RNG and floating-point noise generation before any formal deployment claim. Fixed seeds in tests are synthetic only. Do not release raw train losses, samples, membership lists, per-record gradients, RNG states, failed run artifacts or non-private normalization statistics. Joint release of several independently trained DP models requires composition; empirical MIA results are separate from theoretical accounting and are not DP-certified releases.

Next: integrate the core into a separate trainer with fixed public schedule, verify full-precision 3D forward/backward and no cross-record model state, use real accountant on every logical step (including empty batches), verify checkpoint format and run a short synthetic integration test before actual private training. No modification of existing trainer is included.
