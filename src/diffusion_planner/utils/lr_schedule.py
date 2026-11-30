from torch.optim import Optimizer
from torch.optim.lr_scheduler import LinearLR, MultiplicativeLR, SequentialLR


class _WarmupThenFixedLR(SequentialLR):
    """Keep SequentialLR checkpoint state without its deprecated step(0) call."""

    # SequentialLR intentionally narrows LRScheduler.step to a no-argument call.
    def step(self) -> None:  # type: ignore[override]
        if self.last_epoch + 1 == self._milestones[0]:
            self.last_epoch += 1
            fixed = self._schedulers[1]
            # SequentialLR initialization leaves this scheduler at last_epoch=-1.
            # Its first chainable step therefore reaches epoch 0 without changing LR.
            fixed.step()
            self._last_lr = fixed.get_last_lr()
        else:
            super().step()


def CosineAnnealingWarmUpRestarts(
    optimizer: Optimizer, epoch: int, warm_up_epoch: int, start_factor: float = 0.1
) -> SequentialLR:
    assert epoch >= warm_up_epoch
    warmup_scheduler = LinearLR(
        optimizer, start_factor=start_factor, total_iters=warm_up_epoch - 1
    )
    fixed_scheduler = MultiplicativeLR(optimizer, lr_lambda=lambda epoch: 1.0)
    return _WarmupThenFixedLR(
        optimizer,
        schedulers=[warmup_scheduler, fixed_scheduler],
        milestones=[warm_up_epoch],
    )
