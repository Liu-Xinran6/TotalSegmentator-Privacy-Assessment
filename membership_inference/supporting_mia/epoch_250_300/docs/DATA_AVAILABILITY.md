# Data availability and restricted artifacts

**This public-facing package contains aggregate numerical results only.** It does not include CT images, segmentation labels, preprocessed scans, patient or scan identifiers, split membership records, model checkpoints, individual MIA scores or internal HPC logs.

The original restricted study artifacts remain in the authorized research computing environment subject to their applicable access controls and data-use agreements. The fact that this repository includes reconstructed analysis code **does not grant permission** to access or redistribute underlying patient-level medical data or third-party model code.

Because the original samples and model weights are withheld, external readers can:

1. Inspect the methodology used for checkpoint validation and paired-bootstrap analysis.
2. Reproduce the **aggregate descriptive plots** from released CSV tables.
3. Cross-check internal consistency of the public summary tables.

They **cannot** independently recreate training, run label-aware white-box membership inference or verify patient-level provenance using this repository alone. Requests for data access should follow institutional and dataset-provider approval processes, not public issue comments containing patient information.
