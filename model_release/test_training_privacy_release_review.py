"""Independent regression checks for Hannah's training_privacy release workflow.

Place this file next to minimal_release.py and scan_artifacts.py.
Run: python -m pytest test_training_privacy_release_review.py -v

Tests 2-3 intentionally fail against the version reviewed on 2026-11-17.
Only synthetic data and identifiers are used; no medical images or patient records.
"""
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from minimal_release import build_minimal_release, verify
from scan_artifacts import iter_files, scan_file


def fake_model(source, *, embed_sensitive=False):
    trainer = source / 'SyntheticTrainer__SyntheticPlans__3d_fullres'
    fold = trainer / 'fold_0'
    fold.mkdir(parents=True)
    plans = {'configuration': 'synthetic'}
    dataset = {'labels': {'background': 0, 'organ': 1}}
    init_args = {'features': 8}
    if embed_sensitive:
        plans['debug_path'] = '/home/synthetic_internal_server/training'
        dataset['case_id'] = 's1234'
        init_args['training_path'] = '/home/synthetic_internal_server/training'
    (trainer / 'plans.json').write_text(json.dumps(plans))
    (trainer / 'dataset.json').write_text(json.dumps(dataset))
    (trainer / 'training_log_2026_11_17.txt').write_text('Synthetic patient s1234')
    torch.save({
        'network_weights': {'conv.weight': torch.tensor([1., 2.])},
        'init_args': init_args,
        'trainer_name': 'SyntheticTrainer',
        'inference_allowed_mirroring_axes': [0, 1],
        'optimizer_state': {'state': {0: {'momentum_buffer': torch.tensor([1.])}}},
        'train_losses': [0.1],
    }, fold / 'checkpoint_final.pth')
    return fold


def test_model_release_keeps_weights_but_drops_optimizer_and_logs(tmp_path):
    src = tmp_path / 'original'
    dst = tmp_path / 'released'
    fake_model(src)
    build_minimal_release(src, dst)
    released_ck = dst / 'SyntheticTrainer__SyntheticPlans__3d_fullres' / 'fold_0' / 'checkpoint_final.pth'
    checkpoint = torch.load(released_ck, weights_only=False, map_location='cpu')
    assert checkpoint['network_weights']['conv.weight'].tolist() == [1., 2.]
    assert 'optimizer_state' not in checkpoint
    assert 'train_losses' not in checkpoint
    assert not list(dst.rglob('training_log*.txt'))


def test_model_release_rejects_case_ids_or_internal_paths(tmp_path):
    src = tmp_path / "original"
    dst = tmp_path / "released"

    fake_model(src, embed_sensitive=True)

    with pytest.raises(ValueError, match="Release blocked"):
        build_minimal_release(src, dst)

    assert not dst.exists(), (
        "Blocked release must not leave an unsafe output folder"
    )


def test_verification_must_fail_when_segmentation_changes(tmp_path, monkeypatch):
    """Expected to fail: verify() currently only prints DIFFERENT without raising."""
    arrays = {
        'seg_original.nii.gz': np.array([[[0, 1]]], dtype=np.uint8),
        'seg_minimal.nii.gz': np.array([[[0, 0]]], dtype=np.uint8),
    }
    fake_nib = types.ModuleType('nibabel')
    fake_nib.load = lambda path: types.SimpleNamespace(dataobj=arrays[Path(path).name])
    monkeypatch.setitem(sys.modules, 'nibabel', fake_nib)
    import minimal_release
    monkeypatch.setattr(minimal_release, 'run_totalseg', lambda model_dir, ct, out_file, home: out_file)
    with pytest.raises(AssertionError, match='(differ|identical|segment)'):
        verify(tmp_path / 'original', tmp_path / 'released', tmp_path / 'fake_ct.nii.gz')


def test_audit_csv_example_does_not_expose_another_hosts_private_path():
    """Expected to fail: masking only covers the current computer's username/home."""
    row = scan_file(
        Path('synthetic_debug.json'),
        b'{"hostname": "synthetic-cluster", "path": "/home/other-team/private-train/s1234"}',
        n_cases=51,
    )
    assert '/home/other-team/' not in row['path_example'], row['path_example']
