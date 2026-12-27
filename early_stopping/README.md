# Early stopping — Section 5.2 / Appendix D.3

## Included evidence

- [Original review README](replay_600_epochs/README.md)
- [Aggregate replay and plotting script](replay_600_epochs/analysis/summarize_and_plot.py)
- [Original analysis scripts](replay_600_epochs/source/analysis_code/)
- [Privacy–utility results](replay_600_epochs/results/privacy_utility_tradeoff.csv)
- [Paired bootstrap results](replay_600_epochs/results/paired_bootstrap_summary.csv)
- [Source validation / attack aggregates](replay_600_epochs/source/results/)

Each of three 600-epoch baseline runs used 51 training, 10 validation and 41 held-out
non-member scans. Check every 25 epochs, accept improvements strictly greater than
0.005, stop after three checks without sufficient improvement; MIA not used for
selection. Selected epochs 450/350/275; stop triggers 525/425/350. Estimated savings
12.5%/29.2%/41.7%. The report states that Split 1 was separately reproduced online;
the original v2 online implementation and its automated tests are now included.
The original online-run result JSON/approved aggregate log evidence is still missing.
Do not treat the replay script or local unit tests as an online GPU run.

The source code and aggregate CSV confirm percentile 95% paired bootstrap intervals,
3,000 repetitions for attack AUC and 5,000 for Dice. All six primary AUC reductions
exclude zero; these are individual, unadjusted intervals on overlapping experimental
splits, not a simultaneous significance claim.

## Run aggregate reproduction (no CTs, checkpoints or GPU)

From this early_stopping directory, make a **disposable copy** of the replay folder outside Git, because the
analysis regenerates figures and CSVs and could change original checksum bytes.

    cp -a replay_600_epochs /tmp/xinran_replay_verify
    cd /tmp/xinran_replay_verify
    sha256sum -c MANIFEST_SHA256.txt
    python -m pip install -r requirements.txt
    python analysis/summarize_and_plot.py

Expected final status: Aggregate consistency and early-stopping replay: PASS;
selected and trigger epochs match the three splits above. It checks aggregate
consistency and replays stopping; it does not rerun training or recompute bootstrap
intervals from per-scan observations.

## Online implementation and test reproduction

See [online v2 implementation](online_early_stopping_v2/README.md).
Run from this early_stopping directory:

    cd online_early_stopping_v2/D1_early_stopping_implementation_v2
    python -m unittest discover -s tests -v

Locally re-executed on 22 December: **9 PASS** (eight stopping-rule/replay tests
and one log-integration test). See [actual test output](online_early_stopping_v2/verification/local_online_tests.txt).
One additional log-integration test distinguishes the v2 suite from the eight rule
tests described in the historical README. Regeneration from the supplied upstream
trainer also produced byte-identical output. No online segmentation training was
rerun in this environment.

## Needed from HPC

Only the original Split 1 online-run selection JSON and approved aggregate evidence
remain to substantiate the report's online-execution result. See the [outstanding evidence checklist](../provenance/OUTSTANDING.md).
