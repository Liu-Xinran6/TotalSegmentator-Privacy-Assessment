# D1 historical 300-epoch membership inference comparison

[Original 17 November archive](epoch_250_300/README.md).
This supports the group's research history, not every number in Section 4.2.
Each of the three internal splits used 51 members, 10 validation, and 41 held-out
non-members. The same 102-scan pool is reused across splits. This comparison of
epochs 250 and 300 is different from the pooled 51-member/51-nonmember initial
MIA baseline and the subsequent 600-epoch early stopping mitigation evaluation.
In the 300-epoch runs the predefined stopping rule never triggered and selected
epoch 300. Do not treat this result as a successful prospective mitigation.

The archive contains source methods and four aggregate plots; no original
checkpoints, per-scan scores or private data. Its two private-analysis scripts
are byte-identical to the already archived [reconstructed HPC analysis scripts](reconstructed_analysis/README.md).
This is intentional historical provenance; no duplicate ZIP imported.

## Aggregate-only check

From this supporting_mia directory, copy the folder to a disposable directory outside Git and run:

    cp -a epoch_250_300 /tmp/xinran_mia_300_verify
    cd /tmp/xinran_mia_300_verify
    sha256sum -c MANIFEST_SHA256.txt
    python -m pip install -r requirements.txt
    python analysis/check_public_results.py
    python analysis/make_figures.py --out-dir reproduced_figures

Local check on 22 December 2026 passed: 36 validation checkpoint rows, 6 E250/E300
rows, 18 E300 attack rows, 11 paired-bootstrap summary rows, and 3 early-stopping
summary rows. All four figures regenerated in a separate folder. This is aggregate
internal consistency, not a fresh training run or recomputation from raw scan-level
data. Original files and historical conclusions remain unchanged.
