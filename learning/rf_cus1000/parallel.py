"""Cus1000 training configuration for 11 GiB GPUs."""
import torch

from learning.rf_cvrp.parallel import Workers as BaseWorkers
from .fast_inputs import PrefetchedTrainer


class Workers(BaseWorkers):
    customers = 1000
    trainer_type = PrefetchedTrainer
    spill_mib = 8750

    def configure(self, trainer, args):
        # Match the paper's relative milestones (270/300 and 295/300).
        lr, decay, milestones = args.lr, .1, [900, 983]
        for group in trainer.runner.optimizer.param_groups:
            group.update(lr=lr, initial_lr=lr)
        trainer.scheduler = torch.optim.lr_scheduler.MultiStepLR(
            trainer.runner.optimizer, milestones=milestones, gamma=decay)
        trainer.runner.config.update(lr=lr)
        trainer.config.update(lr=lr, gamma=decay, scheduled_after_epochs=milestones,
                              activation_spill_mib=self.spill_mib, recompute_pointer=True)
        if not args.cpu:
            from .capacity import visit
            from .recompute import recompute_pointer
            trainer.runner.recompute = recompute_pointer
            trainer.runner.env.visit = visit
            # Empty scratch buffers are explicitly populated before use.
            torch.utils.deterministic.fill_uninitialized_memory = False
