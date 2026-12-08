"""Fetch the pinned neural baselines and the single-file instance reader."""

import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


# Empty paths select the full checkout. The legacy benchmark also contains datasets.
SOURCES = {
    "EVRPTW-D-HF": ("WaitDumplings/EVRPTW-D-HF", "f8fffc4e5d202c15a4e705656174e821eb4dfe74", ("stage2",)),
    "POMO": ("yd-kwon/POMO", "d7c3d6ea580499a53e874fe9e065f69e799a8551", ("NEW_py_ver/CVRP", "NEW_py_ver/utils")),
    "routefinder": ("ai4co/routefinder", "cc3ab078650e8db62c0562a60f421defe38d5ae3", ()),
    "real-routing-nco": ("ai4co/real-routing-nco", "823d510dadf4dd711730ec4fbf337c356a0de6ae", ()),
    "RADAR": ("yihang0410/RADAR", "a259579cd1cb34c786942defd24a36004aa301a6", ("RRNCO_radar", "Matnet_radar/acvrp", "Matnet_radar/utils")),
    "TERRAN": ("NanpengYu/TERRAN", "926665870d08e24b1acea33a57f1412c96376758", ()),
    "EVRPTW_DB_ICLR": (
        "WaitDumplings/EVRPTW_DB_ICLR", "09ffe9dba09f9c21c70be3590e721b0a605ffec4",
        ("EVRPTW_Benchmark/Reinforcement_Learning", "EVRPTW_Benchmark/MetaHeuristics",
         "EVRPTW_Core", "EVRPTW_Dataset_Generator/src", "EVRPTW_Benchmark/Exact/Gurobi_Solver"),
    ),
}


def fetch(root, name):
    repo, commit, paths = SOURCES[name]
    target = root / name
    if target.exists():
        head = subprocess.check_output(["git", "-C", target, "rev-parse", "HEAD"], text=True).strip()
        if head != commit:
            raise SystemExit(f"{target} is at {head}, expected {commit}. Choose another destination.")
        print(f"Reusing {target} at {commit}")
        return

    with TemporaryDirectory(dir=root) as tmp:
        work = Path(tmp) / "checkout"
        subprocess.run(["git", "init", "--quiet", work], check=True)
        git = ["git", "-C", work]
        url = f"git@github.com:{repo}.git" if repo.startswith("WaitDumplings/") else f"https://github.com/{repo}.git"
        subprocess.run([*git, "remote", "add", "origin", url], check=True)
        if paths:
            subprocess.run([*git, "sparse-checkout", "set", "--cone", *paths], check=True)
        subprocess.run([*git, "fetch", "--filter=blob:none", "--depth=1", "origin", commit], check=True)
        subprocess.run([*git, "checkout", "--quiet", "--detach", commit], check=True)
        work.rename(target)
    print(f"Fetched {target} at {commit}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("sources"))
    parser.add_argument("--only", nargs="+", choices=list(SOURCES), metavar="REPO")
    parser.add_argument("--list", action="store_true", help="list source names, repositories and commits")
    args = parser.parse_args()
    names = args.only or list(SOURCES)
    if args.list:
        for name in names:
            repo, commit, _ = SOURCES[name]
            print(f"{name}\t{repo}\t{commit}")
        return
    args.dest.mkdir(parents=True, exist_ok=True)
    for name in names:
        fetch(args.dest, name)


if __name__ == "__main__":
    main()
