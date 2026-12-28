"""Check the RF-TE environment without reserving GPUs or reading training data."""
import hashlib
import importlib
import importlib.metadata
import os
from pathlib import Path
import sys


EXPECTED_SOURCES = {
    "routefinder": "6ad955084672faca5ab350f69f3144a02a1ef1659971289d746926c59227caa1",
    "rl4co": "07d7920fbc1b97607c4725f2517c530491285eb88eeb2bbcf4bfaa24951dfcd6",
}


def verify_sources(name, expected):
    folder = Path(importlib.import_module(name).__file__).resolve().parent
    if not folder.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError(f"{name} imported from outside the active environment: {folder}")
    fingerprint = hashlib.sha256()
    files = sorted(folder.rglob("*.py"))
    for source in files:
        fingerprint.update(source.relative_to(folder).as_posix().encode() + b"\0")
        fingerprint.update(hashlib.sha256(source.read_bytes()).digest())
    if fingerprint.hexdigest() != expected:
        raise RuntimeError(f"{name} source mismatch at {folder}: {fingerprint.hexdigest()}")
    print(f"{name} {importlib.metadata.version(name)}: {len(files)} Python sources verified at {folder}")


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["EVRPTWD_READER"] = str(Path(__file__).resolve().parent / "reader")
    import torch
    from learning.resources.rf_batch import RfRunner
    from runtime import READER

    if torch.__version__ != "2.7.0+cu126" or "sm_75" not in torch._C._cuda_getArchFlags().split():
        raise RuntimeError("Expected a PyTorch 2.7.0+cu126 build with sm_75 support")
    if importlib.metadata.version("triton") != "3.3.0":
        raise RuntimeError("Expected Triton 3.3.0 for the Cus1000 CUDA kernels")
    for name, expected in EXPECTED_SOURCES.items():
        verify_sources(name, expected)
    if not (READER / "instance_file.py").is_file():
        raise FileNotFoundError(READER / "instance_file.py")
    for customers in (500, 1000):
        verify_model(torch, RfRunner, customers)


def verify_model(torch, runner_cls, customers):
    torch.manual_seed(1234)
    runner = runner_cls(Path("."), "cvrp", "cpu", customers=customers, initialization="scratch")
    count = sum(parameter.numel() for parameter in runner.policy.parameters())
    if (runner.starts != customers or runner.checkpoint is not None or count != 1_677_824
            or not isinstance(runner.optimizer, torch.optim.Adam) or runner.optimizer.state
            or runner.optimizer.param_groups[0]["lr"] != 3e-4):
        raise RuntimeError("Unexpected RF model, initialization or optimizer")
    print(f"RF-TE: {count} parameters, {runner.starts} starts, new Adam, sm_75 available in PyTorch")


if __name__ == "__main__":
    main()
