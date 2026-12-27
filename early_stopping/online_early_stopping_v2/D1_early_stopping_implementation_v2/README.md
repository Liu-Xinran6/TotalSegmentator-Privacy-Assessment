# D1: Online early stopping implementation (v1)

This extension is for the team's lightweight TotalSegmentator-style PoC, not the official production trainer. It preserves the 600-epoch polynomial learning-rate horizon and the frozen validation-based rule: check every 25 epochs, accept improvement only when Dice > accepted best + 0.005, stop after three consecutive unsuccessful checks. The selected checkpoint is not necessarily the absolute maximum Dice checkpoint. No MIA test scan may be used for selection within the split.

## Contents
- `early_stopping.py`: stateful decision rule and protocol validation.
- `prepare_online_trainer.py`: creates `code_early_stopping_v1/train_early_stopping.py` and its helper from the existing `code_torch21/train.py`. It checks required source fragments and compiles generated source before writing. Existing training code and result directories are not overwritten.
- `tests/test_early_stopping.py`: eight standard-library unittest tests for stopping logic and three historical validation trajectories (one test with three subtests).
- `tests/fixtures/`: six aggregate files copied from the user's HPC archive `d1_600ep_aggregate_review_v1.zip` (SHA-256 `7881dacb7f5fd164623fbcf007179f53c92b6a70dad3a701e1d7fd5a8ca0536e`). These are not patient-level data and contain no scan IDs.

## Test on HPC (no GPU required)
From this package directory, run `python -m unittest discover -s tests -v`. These tests only validate control logic and historical replay, not membership privacy or test-time utility. The suite is compatible with pytest discovery if the team uses pytest, but the upstream project's test framework and integration have not been verified.

## Generate the new trainer (no GPU required)
Preserve the existing code and verify its frozen hashes from the experiment root. Run `python prepare_online_trainer.py --root "$VSC_DATA/d1_training_privacy"`. The generated trainer uses the original PoC's `common` and `model_utils` in the sibling `code_torch21` directory, and requires its environment. It accepts `--validation_protocol` pointing to the frozen protocol JSON. It requires a fresh run, all training members, the 600-epoch protocol, and disables original `--eval` and `--resume` modes. Checkpoints are saved at the frozen validation interval regardless of `--save_at`. It creates a separate `selected_checkpoint.pth` alongside interval checkpoints and a selection JSON distinguishing the selected epoch from the actual completed epoch. All generated model artifacts and protocol/membership records must remain private.

## Status and limitations
The unit tests and source generation/syntax check were run locally against the supplied aggregate validation curves and numbered trainer source. The new trainer has not been executed on HPC or the actual segmentation network. Results may vary on retraining. A real online run is still needed. Automated privacy-risk and utility acceptance tests, with a documented risk policy and explicit thresholds, are a separate next step. Passing the stopping-logic tests does not imply that the membership leakage issue is fixed. Do not use retrospectively chosen cutoffs as evidence of prospective privacy acceptance. Early stopping does not provide differential privacy.
