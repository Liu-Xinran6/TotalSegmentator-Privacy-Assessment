"""Validation-only early stopping for the D1 segmentation proof-of-concept."""
from __future__ import annotations
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path


@dataclass
class EarlyStopping:
    min_delta: float = 0.005
    patience_checks: int = 3
    check_interval_epochs: int = 25
    selected_epoch: int | None = field(default=None, init=False)
    selected_dice: float = field(default=-math.inf, init=False)
    bad_checks: int = field(default=0, init=False)
    stop_trigger_epoch: int | None = field(default=None, init=False)
    last_epoch: int = field(default=0, init=False)

    def __post_init__(self):
        if not math.isfinite(self.min_delta) or self.min_delta < 0:
            raise ValueError('min_delta must be finite and nonnegative')
        if self.patience_checks < 1 or self.check_interval_epochs < 1:
            raise ValueError('patience and interval must be positive')

    def update(self, epoch, score):
        """Observe a completed validation check; return True at the first trigger."""
        if self.stop_trigger_epoch is not None:
            raise RuntimeError('Early stopping already triggered')
        if epoch != self.last_epoch + self.check_interval_epochs:
            raise ValueError('Unexpected validation epoch')
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('Invalid validation Dice')
        self.last_epoch = epoch
        if score > self.selected_dice + self.min_delta:
            self.selected_epoch = epoch
            self.selected_dice = score
            self.bad_checks = 0
        else:
            self.bad_checks += 1
        if self.bad_checks >= self.patience_checks:
            self.stop_trigger_epoch = epoch
        return self.stop_trigger_epoch is not None

    def result(self, planned_max_epochs):
        if self.selected_epoch is None:
            raise RuntimeError('No valid checkpoint selected')
        return {
            'selected_epoch': self.selected_epoch,
            'selected_validation_dice': self.selected_dice,
            'stop_trigger_epoch': self.stop_trigger_epoch,
            'actual_completed_epoch': self.last_epoch,
            'planned_max_epochs': planned_max_epochs,
            'mode': 'online',
        }


def load_validation_protocol(split_path, protocol_path, epochs):
    """Fail closed if the frozen D1 protocol or partitions do not match."""
    raw = Path(split_path).read_bytes()
    split = json.loads(raw)
    protocol = json.loads(Path(protocol_path).read_text())
    if hashlib.sha256(raw).hexdigest() != protocol['source_sha256']:
        raise ValueError('Split hash mismatch')
    members, val, test = map(set, (split['members'], protocol['validation_ids'],
                                   protocol['mia_test_nonmember_ids']))
    if (len(split['members']), len(protocol['validation_ids']),
        len(protocol['mia_test_nonmember_ids'])) != (51, 10, 41):
        raise ValueError('Unexpected partition sizes')
    if (len(members), len(val), len(test)) != (51, 10, 41):
        raise ValueError('Duplicate IDs')
    if members & (val | test) or val & test or val | test != set(split['non_members']):
        raise ValueError('Partition overlap or mismatch')
    if len(split['non_members']) != 51:
        raise ValueError('Unexpected non-member partition size')
    r = protocol['early_stop_rule']
    if (r['min_delta'], r['patience_checks'], r['check_interval_epochs']) != (0.005, 3, 25):
        raise ValueError('Early stopping rule does not match the frozen protocol')
    if epochs != 600 or protocol['checkpoint_epochs'] != list(range(25, 601, 25)):
        raise ValueError('Expected the frozen 600-epoch protocol')
    return split, list(protocol['validation_ids']), list(protocol['checkpoint_epochs'])
