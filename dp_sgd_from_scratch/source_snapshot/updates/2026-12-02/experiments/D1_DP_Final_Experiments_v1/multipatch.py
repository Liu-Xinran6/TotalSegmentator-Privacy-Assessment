"""Fixed within-scan mean loss; gradients are clipped only after aggregation."""
import torch

PATCHES_PER_SCAN = 4

def mean_scan_loss(single_patch_loss, k=PATCHES_PER_SCAN):
    if type(k) is not int or k < 1:
        raise ValueError('Expected a fixed positive integer patch count')
    def loss_for_scan(i):
        if k == 1:
            return single_patch_loss(i)
        losses = [single_patch_loss(i) for _ in range(k)]
        if any(loss.ndim != 0 for loss in losses):
            raise ValueError('Expected scalar per-patch losses')
        return torch.stack(losses).mean()
    return loss_for_scan
