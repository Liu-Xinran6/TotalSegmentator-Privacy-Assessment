# D1 DP-SGD integration gate v1 (synthetic data only)

Independent extension of the already tested D1_dp_core_v1. No changes to historical code or results. The core is copied with one integration fix: unused parameters receive zero data gradient before joint clipping, and remain in the Gaussian-noised vector. Test coverage expands from 9 to 10 tests. The original attack implementation explicitly anticipates unused decoder heads. No private scans, split files, or model weights are included.

## Run on wICE

Use the existing nnU-Net module and dp_sgd_v1 virtual environment (PyTorch 2.1.2, Opacus 1.4.0). Verify the source hashes in the existing split1 protocol before running. From the extracted directory:

```bash
python -m unittest discover -s tests -v
python -u train_dp.py --root "$D1" --device cpu --patch 16 --output "$D1/results/dp_synthetic_cpu_v1"
```

The entry point imports the actual existing `common.py`, `train.py` and `model_utils.py` in `$D1/code_torch21`. It uses PlainConvUNet (features=8, 11 classes), original patch sampler, augmentation and Dice+CE loss. The foreground sampling flag is now independently drawn for each scan. No private training data are loaded; all 51 arrays are generated in the script. All computations are FP32. The first two forced steps explicitly exercise nonempty and empty batches on synthetic data. Their accountant history is used only to check call count; a forced selection is not a Poisson mechanism. A fresh model then runs four actual Poisson steps with fixed q=2/51, C=1, denominator=2, sigma=2.33154296875. An actual RDPAccountant records these steps. The checkpoint is reloaded, its momentum layout and synthetic sliding-window inference are checked. This is a schema check, not an end-to-end attack execution. `current_epoch=0` for the four-step synthetic run because no full 26-step nominal epoch was completed. Do not interpret the smoke-test epsilon as the planned 7800-step experiment budget.

Only after CPU success, run the same entry point with `--device cuda --patch 48` and a new output directory on an allocated GPU. GPU memory is recorded. Do not use login nodes for substantial computation; use an approved short CPU allocation if local policy requires it. CPU patch=16 is only a small integration check, not a final performance configuration.

## Limits and pending decisions

Local verification: 10 unit tests on PyTorch 2.10.0 CPU, and Python syntax validation. The original dynamic-network-architectures and Opacus packages are not available locally; real network integration and accounting must be verified on HPC. No real-data CLI is provided yet. The reusable training loop handles the fixed schedule, but the next version must validate the frozen membership partition, confirm scan/patient uniqueness and preprocessing provenance, use independent non-public randomness, assess secure noise generation and floating-point concerns, and fix the release scope. Fixed synthetic seeds must not be reused for real DP training. Do not claim end-to-end or patient-level DP. Any real-data pilot and tuning need separate privacy analysis, and joint releases require composition. No raw loss, membership, RNG state, timing information or private gradients should be made public. Calibration values are conditional on the ideal mechanism and fixed add/remove-one-record adjacency. A sigma=0 matched clipped control is non-DP. Full experiments not yet authorized by the integration test.
