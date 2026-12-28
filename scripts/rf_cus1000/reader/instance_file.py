"""Size-specific entry point for the shared directed-road CVRP reader."""
from functools import partial

from learning.rf_cvrp.reader import read_instance as _read

read_instance = partial(_read, customers=1000)
