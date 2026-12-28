"""Cus500 uses the native pointer and spills only long rollouts."""
from learning.campaign.pr import Trainer
from learning.rf_cvrp.parallel import Workers as BaseWorkers


class Workers(BaseWorkers):
    customers = 500
    trainer_type = Trainer
    spill_mib = 8448
