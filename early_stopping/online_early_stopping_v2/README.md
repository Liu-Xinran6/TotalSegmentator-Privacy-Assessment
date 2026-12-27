# Online early stopping v2 and verified shared trainer dependencies

This directory preserves the final uploaded HPC source structure:
D1_early_stopping_implementation_v2/, code_early_stopping_v2/ and code_torch21/.
The first two directories must remain siblings, as required by the log-integration test.
The inner historical README labels the original package v1 and describes its state
before execution; its source and prose are retained verbatim. This is the v2 snapshot:
the source generator creates code_early_stopping_v2, the log-integration test is
present, and code_provenance.json matches both the base and generated files.

## Local verification, 22 December 2026

    cd D1_early_stopping_implementation_v2
    python -m unittest discover -s tests -v

Result: **9 tests passed** (8 stopping-rule/replay tests + 1 log-integration test).
See [test output](verification/local_online_tests.txt) and
[source generation](verification/source_generation_check.txt).

To regenerate the trainer safely: create a fresh temporary directory containing
only a copy of code_torch21/ and invoke the original prepare_online_trainer.py
with --root pointing to that directory. The generator rejects an existing output
directory. All generated files matched exactly in local verification. Do not
regenerate over the historical supplied snapshot.

The three code_torch21 Python files are also exactly the dependency files required
by the DP final-experiment MODEL_DEPENDENCIES_SHA256.txt. This does not supply
preprocess.py, attacks.py, data, frozen protocols, or the real training environment.

The online Split 1 run is described in the report but the original run selection
JSON and corresponding authorized aggregate log evidence were not provided in this
batch. The new local tests do not verify its training outcome.

Verify the newly created package checksum with:

    sha256sum -c MANIFEST_SHA256.txt

Source and tests have no patient-level records. Do not publish generated private
outputs or copy data/weights from HPC.
