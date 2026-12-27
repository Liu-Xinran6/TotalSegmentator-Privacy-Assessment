"""Aggregate-only binary liver segmentation metrics for validation."""
import numpy as np


def measure(pred, gt):
    """Counts only; each scan is evaluated without exposing identifiers."""
    pred = np.asarray(pred)
    gt = np.asarray(gt)
    if pred.ndim != 3 or gt.shape != pred.shape:
        raise ValueError('Incompatible prediction and ground truth')
    if not np.isin(gt, (0,1)).all() or not np.isin(pred, (0,1)).all():
        raise ValueError('Expected binary masks')
    tp = int(np.count_nonzero((pred == 1) & (gt == 1)))
    fp = int(np.count_nonzero((pred == 1) & (gt == 0)))
    fn = int(np.count_nonzero((pred == 0) & (gt == 1)))
    return tp, fp, fn, int(gt.size)


def aggregate(counts):
    if not counts:
        raise ValueError('No validation scans')
    tp, fp, fn, voxels = map(int, map(sum, zip(*counts)))
    present = [2*a/(2*a+b+c) for a,b,c,_ in counts if (a+c) > 0]
    if not present:
        raise ValueError('No liver in validation scans; cannot compute Dice')
    positives = len(present)
    return {'validation_liver_dice_positive_scan_mean': float(np.mean(present)),
            'validation_liver_dice_micro': float(2*tp / max(1,2*tp+fp+fn)),
            'validation_liver_recall': float(tp/max(1,tp+fn)),
            'validation_foreground_prediction_fraction': float((tp+fp)/voxels),
            'validation_foreground_gt_fraction': float((tp+fn)/voxels),
            'validation_positive_scans': positives,
            'validation_scans': len(counts)}
