"""Cus1000 entry point and checkpoint helpers for offline run audits."""
from functools import partial

from learning.rf_cvrp import train
from .parallel import Workers

EPOCHS, VALIDATIONS = train.EPOCHS, train.VALIDATIONS
TRAIN_SIZE = 1000
write_table = train.write_table
run = partial(train.run, worker_type=Workers)


def finish_epoch(state, trainer, config):
    """Older offline audits supplied only the global batch size."""
    train.finish_epoch(state, trainer, {"train_count": TRAIN_SIZE, **config})
