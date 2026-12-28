"""Fetch or verify the frozen EVRPTW-D Cus1000 train/val subset."""
from functools import partial

from learning.rf_cvrp import data

REVISION, INDEX_SHA256 = data.REVISION, data.INDEX_SHA256
PER_CITY = {"train": data.TRAIN_PER_CITY[1000], "val": 30}
manifests = partial(data.manifests, customers=1000)
download = partial(data.download, customers=1000)


if __name__ == "__main__":
    data.main(1000)
