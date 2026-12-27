# PIA update — D1 training data membership leakage

**Risk:** An attacker with access to a released segmentation model and a candidate scan may infer training-set membership. With labels and differentiable access, gradient-norm attacks are especially strong in this proof-of-concept. Disclosure of membership could reveal participation in a sensitive medical dataset depending on the dataset context. It does not necessarily reveal a diagnosis or reconstruct an image.

**Evidence:** Across three overlapping splits of a 102-scan dataset, epoch-600 gradient-norm AUC is 0.9603–0.9895, and reported TPR at 5% FPR is 92.2–96.1%. The selected early checkpoints reduce gradient-norm AUC by 0.1301–0.1487, and loss AUC by 0.0435–0.0775. All six individual paired 95% bootstrap intervals exclude zero.

**Mitigation:** Validation-only early stopping with a fixed improvement threshold and patience is a candidate control. Compare non-member Dice and attack metrics before adopting it; utility loss ranges from 0.0054 to 0.0311 in the present experiment. Keep raw scan data, memberships and per-scan attack scores access-controlled. Release only inference-essential model artifacts if authorized, avoiding optimizer state and internal metadata. This removal does not prevent attacks using the weights.

**Residual risk:** Selected-checkpoint gradient-norm AUC remains 0.8116–0.8580, and low-FPR TPR remains 31.4–49.0%. Early stopping is empirical, not formal differential privacy. It does not consistently reduce momentum-cosine distinguishability. Do not claim the risk is eliminated, or transfer numerical estimates directly to the production model. No clinical utility threshold or final risk rating was supplied.

**Next action:** Evaluate scan-level DP-SGD and verify whether the scan unit corresponds to patient identity. Record privacy accounting assumptions, utility and membership attack outcomes. Formal privacy claims require validation of the whole released mechanism, including normalization, hyperparameter selection, randomness, and composition.
