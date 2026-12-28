"""Fetch or verify the frozen EVRPTW-D Cus500 train/val subset."""
from functools import partial

from learning.rf_cvrp import data

REVISION, INDEX_SHA256 = data.REVISION, data.INDEX_SHA256
PER_CITY = {"train": data.TRAIN_PER_CITY[500], "val": 30}
manifests = partial(data.manifests, customers=500)
download = partial(data.download, customers=500)


if __name__ == "__main__":
    data.main(500)
