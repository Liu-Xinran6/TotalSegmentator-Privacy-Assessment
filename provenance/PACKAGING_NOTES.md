# Consolidated snapshot — 27 December 2026

This snapshot combines the supplied Xinran reproducibility ZIP and the newly provided inference-stage materials. It is structured by report component rather than by individual branches; the original research repository is not replaced.

## Source preservation

- Verified all 276 entries in the prior Xinran package checksum manifest. The prior 277 files are preserved byte-for-byte, mapped to their new repository paths by [ORIGINAL_PATH_MAP.json](ORIGINAL_PATH_MAP.json). The original README and ignore rules remain archival records (not the active root README/ignore rules). The [original manifest](ORIGINAL_PACKAGE_SHA256.txt) records paths relative to the old `reproducibility/xinran/` root. Use the root integrity script to check it through the path map.
- The previous [source verification](SOURCE_VERIFICATION.md) and [outstanding evidence](OUTSTANDING.md) are historical records. Their private-repository scope and incomplete-module assessments reflected the previous package. Current module READMEs and this note supersede their packaging-location advice; confirm permissions before public release.
- Four original inference source files (two patches, focused telemetry test, historical combined test) retained unchanged, with duplicate telemetry copy removed. One duplicate SVG was not imported twice.
- The exploration notebook was cleared of all prior outputs/metadata and amended to isolate the configuration and disable telemetry. It no longer prints identifiers or counters from a real installation. It is an optional unverified demo, not a regression-test record. The original AI-generated codebase overview is identified as draft background. `generate_figures.py` was excluded because it renders hard-coded terminal transcripts and contains local user paths. It is not suitable as independent regression evidence.
- No raw scans, trained checkpoints, raw per-scan scores, patient-level records or original local configuration were intentionally added.

## Outstanding before submission/publication

| Item | Required action |
|---|---|
| Inference A/B | Obtain original upstream revision and real before/after logs; reproduce with the supplied patches and selected six tests. |
| Inference C | Final run-report mitigation and complete three-test suite/evidence. One historical path-only test is supplied. |
| Artifact audit | Original four-scenario code/results or permanent link. |
| Main MIA | Original pooled baseline code and aggregate evaluation (including augmentation and subgroup evidence). |
| Early stopping | Original Split 1 online-run record; replay and unit tests are different evidence. |
| DP-SGD | Reconcile clipping-threshold ablation C=0.25 with source/run evidence; frozen preprocessing and splits require authorized inputs. |
| DP transfer learning | Hannah's matched configuration, accounting and calibrated MIA evidence. |
| Federated learning | Original experiment, metrics and commands if included in the report. |
| All modules | Verify contributor approval, attribution, source links, licenses and staged files before making the repository public. |

This snapshot has not been pushed to GitHub. It is an organized starting point for the team, not a fully reproduced or complete final report release.


## Local packaging verification (27 December 2026)

- 276/276 historical checksum entries matched after relocation; 135 Python files parsed without syntax errors.
- Telemetry patch parsed with `git apply --stat`. The DICOM patch's last hunk advertises 6 old/22 new lines while the supplied hunk contains 5 old/21 new lines. `git apply --recount --stat` parses the supplied bytes. The instructions use `--recount --check` before applying to the confirmed upstream commit. Actual upstream application was not verified because that checkout was not supplied.
- Early-stopping v2: all nine unit/integration tests passed in this session ([test log](early_stopping_packaging_check.txt)). Aggregate replay passed with 72 validation records, 162 attack records, 24 paired comparisons and selected/trigger epochs 450/525, 350/425 and 275/350.
- Historical supporting MIA aggregate check passed (36 checkpoint Dice rows, six E250/E300 rows, 18 E300 attack rows, 11 paired-bootstrap summary rows, three early stopping rows).
- Original/minimal audit comparator was rerun on the supplied aggregate CSVs; both regenerated tables match the supplied tables after normalizing line endings. This is not a fresh audit of original weights.
- Basic text screening for obvious credential patterns, personal HPC accounts and Windows user paths found no matches in included text files. A basic scan cannot establish that publication is safe.
- No full GPU/CPU training, model inference, inference-stage before/after pytest, or DP mechanism pytest was rerun. Required data, upstream code and ML dependencies are not all available in this environment.

The root `.gitattributes` deliberately disables Git's automatic line-ending conversion to preserve the original source checksums across platforms. 
