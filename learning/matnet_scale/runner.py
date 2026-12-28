"""Portable MatNet+RADAR CVRP entry point; importing this module never imports CUDA."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import sqlite3
import subprocess
import sys
import tempfile
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "evb-matnet-scale-run-v1"
TRAIN_COUNTS = {100: 10000, 500: 2000, 1000: 1000}
REWARD_NOTE = "Negative native directed-road distance / instance maximum arc (dimensionless); no penalty. One native coordinate view."


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def object_hash(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".writing-", delete=False) as stream:
            tmp = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
        sync_directory(path.parent)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def dump(path, obj):
    atomic(path, (json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode())


def read(path):
    return json.loads(Path(path).read_text())


def verify_sources(deps, root=ROOT):
    """Check the twelve author files against the published Cus100 source freeze."""
    index_path = root / "releases/cus100-scratch-1k-v2/native-source-index.json"
    index = read(index_path)
    radar = index["sources"]["RADAR"]
    selected = {name: sha for name, sha in radar["files"].items() if name.startswith("Matnet_radar/")}
    if len(selected) != 12:
        raise ValueError("the frozen RADAR index must contain exactly twelve MatNet files")
    for name, expected in selected.items():
        actual = sha256_file(Path(deps) / "learning/RADAR" / name)
        if actual != expected:
            raise ValueError(f"native MatNet source hash differs: {name}")
    harness = ["learning/matnet_scale/__init__.py", "learning/matnet_scale/__main__.py",
               "learning/matnet_scale/runner.py", "learning/matnet_scale/data.py",
               "learning/campaign/road.py", "learning/campaign/road_recovery.py",
               "learning/resources/road.py", "learning/resources/road_matnet.py",
               "learning/road/run.py", "learning/scratch/curves.py", "adapters/paths.py",
               "runtime.py", "replay.py"]
    files = {name: sha256_file(root / name) for name in harness if (root / name).is_file()}
    reader = Path(os.environ.get("EVRPTWD_READER", Path(deps) / "learning/EVRPTW-D-HF")) / "instance_file.py"
    if not reader.is_file():
        raise FileNotFoundError(f"missing portable dataset reader: {reader}; set EVRPTWD_READER explicitly")
    reader_files = index["sources"]["EVRPTW-D-HF"]["files"]
    for name, expected in reader_files.items():
        if sha256_file(reader.parent / name) != expected:
            raise ValueError(f"dataset reader differs from frozen source: {name}")
        files["reader/" + name] = expected
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()
    dirty = git("status", "--porcelain", "--untracked-files=no", "--", *harness)
    if dirty:
        raise RuntimeError("commit tracked MatNet harness changes before starting a portable run")
    commit = git("rev-parse", "HEAD")
    return dict(native_source_commit=radar["commit"], native_files=selected,
                frozen_index_sha256=sha256_file(index_path), harness_files=files,
                source_commit=commit, source_branch=git("rev-parse", "--abbrev-ref", "HEAD"),
                source_tags=git("tag", "--points-at", "HEAD").splitlines(), tracked_harness_clean=True,
                reader_directory=str(reader.parent.resolve()),
                source_sha256=object_hash(dict(commit=commit, native=selected, harness=files)))


class OutputLock:
    """One writer, with an explicit opt-in to continue an existing run."""
    def __init__(self, folder, resume):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.stream = (self.folder / ".writer.lock").open("a")
        try:
            fcntl.flock(self.stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            entries = {p.name for p in self.folder.iterdir()} - {".writer.lock"}
            if resume:
                if not {"last.pt", "run.json", "events.sqlite"} <= entries:
                    raise ValueError("resume requires original last.pt, run.json and events.sqlite together")
            elif entries:
                raise FileExistsError("output is nonempty; choose a new --out or explicitly --resume this run")
        except BaseException:
            self.stream.close()
            raise

    def close(self):
        self.stream.close()


class Journal:
    """Durable receipts; last.pt identifies an exact, hashed prefix of this file."""
    def __init__(self, path):
        self.db = sqlite3.connect(path, timeout=30)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, kind TEXT NOT NULL, epoch INTEGER NOT NULL, payload TEXT NOT NULL)")
        self.db.commit()

    def add(self, kind, epoch, receipt):
        cursor = self.db.execute("INSERT INTO events(kind,epoch,payload) VALUES(?,?,?)", (kind, epoch, canonical(receipt)))
        self.db.commit()
        return cursor.lastrowid

    def rows(self, kind=None, epoch=None):
        query, params = "SELECT id,kind,epoch,payload FROM events", []
        conditions = []
        if kind is not None:
            conditions.append("kind=?")
            params.append(kind)
        if epoch is not None:
            conditions.append("epoch=?")
            params.append(epoch)
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        return [(i, k, e, json.loads(p)) for i, k, e, p in self.db.execute(query + " ORDER BY id", params)]

    def identity(self, cursor=None):
        if cursor is None:
            cursor = self.db.execute("SELECT coalesce(max(id),0) FROM events").fetchone()[0]
        rows = list(self.db.execute("SELECT id,kind,epoch,payload FROM events WHERE id<=? ORDER BY id", (cursor,)))
        if [row[0] for row in rows] != list(range(1, cursor + 1)):
            raise ValueError("original journal prefix is missing; restore the complete events.sqlite")
        return dict(cursor=cursor, sha256=object_hash(rows))

    def restore(self, expected, faults):
        if self.identity(expected["cursor"]) != expected:
            raise ValueError("original journal prefix differs from the checkpoint")
        extra = [dict(id=i, kind=k, epoch=e, payload=p) for i, k, e, p in self.rows() if i > expected["cursor"]]
        if extra:
            dump(Path(faults) / f"rollback-{time.time_ns()}.json", dict(restored=expected, discarded=extra))
            self.db.execute("DELETE FROM events WHERE id>?", (expected["cursor"],))
            self.db.commit()
        return extra

    def flush(self):
        # Keep the saved prefix in the main SQLite file, also when copying a paused run.
        self.db.execute("PRAGMA wal_checkpoint(FULL)")

    def close(self):
        self.db.close()


def capture_rng(torch, np):
    return dict(python=random.getstate(), numpy=np.random.get_state(), cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None)


def restore_rng(state, torch, np):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def seed_all(seed, torch, np):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_initialized():
        torch.cuda.manual_seed_all(seed)


@contextmanager
def validation_state(adapter, starts, torch, np):
    """Validation cannot consume training RNG or change starts, decoder or modes."""
    state = capture_rng(torch, np)
    original = (adapter.starts, adapter.runner.starts, adapter.decoder.forward, adapter.stage)
    modes = [(module, module.training) for module in adapter.runner.policy.modules()]
    try:
        adapter.starts = adapter.runner.starts = starts
        adapter.runner.policy.eval()
        yield
    finally:
        adapter.starts, adapter.runner.starts, adapter.decoder.forward, adapter.stage = original
        for module, mode in modes:
            module.training = mode
        restore_rng(state, torch, np)


def validation(adapter, rows, starts, torch, np):
    records = []
    with validation_state(adapter, starts, torch, np):
        with torch.no_grad():
            for ordinal, row in enumerate(rows):
                seed = 5678 + ordinal
                seed_all(seed, torch, np)
                result = adapter.validate(row, seed)
                if (result["instance_id"] != row["instance_id"] or result["starts"] != starts
                        or result["augmentations"] != 1):
                    raise ValueError("native validation identity, starts or single-view count differs")
                if result["feasible"]:
                    if result["distance_m"] is None or not math.isfinite(result["distance_m"]) or result["distance_m"] < 0:
                        raise ValueError("invalid replay-feasible validation distance")
                elif result["distance_m"] is not None:
                    raise ValueError("infeasible validation result cannot supply a selected distance")
                records.append(dict(result, seed=seed))
    feasible = [r["distance_m"] for r in records if r["feasible"]]
    return dict(val_count=len(records), feasible=len(feasible),
                mean_km=math.fsum(feasible) / len(feasible) / 1000 if feasible else None, rows=records)


def choose_best(history):
    counts = {epoch: sum(r["feasible"] for r in rows) for epoch, rows in history.items()}
    tied = sorted(epoch for epoch in counts if counts[epoch] == max(counts.values()))
    distances = {epoch: {r["instance_id"]: r["distance_m"] for r in history[epoch] if r["feasible"]} for epoch in tied}
    common = sorted(set.intersection(*(set(d) for d in distances.values())))
    means = {epoch: math.fsum(distances[epoch][i] for i in common) / len(common) if common else None for epoch in tied}
    best = min(tied, key=lambda epoch: (means[epoch], epoch)) if common else tied[0]
    return dict(epoch=best, max_feasible=max(counts.values()), tied_epochs=tied,
                common_count=len(common), common_ids=common, mean_distance_m_on_common=means)


def validate_receipt(receipt, rows, starts):
    count = len(rows)
    if (receipt["instance_ids"] != [r["instance_id"] for r in rows] or receipt["effective_batch"] != count
            or receipt["optimizer_steps"] != 1 or receipt["trajectories"] != count * starts
            or receipt["starts"] != starts or receipt.get("loss_weight", count) != count
            or receipt.get("reward_weight", count) != count
            or receipt["microbatch"] * receipt["accumulation"] != count):
        raise ValueError("native update identity, weighting or counts disagree with the effective batch")
    if not all(math.isfinite(receipt[key]) for key in ("reward", "loss", "learning_rate", "grad_norm", "parameter_delta")):
        raise FloatingPointError("nonfinite native update")
    if receipt["parameter_delta"] <= 0 or receipt["grad_norm"] <= 0:
        raise FloatingPointError("native update did not verify a positive parameter change and gradient")


def write_checkpoint(path, packet, torch):
    path = Path(path)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".checkpoint-", delete=False) as stream:
            tmp = Path(stream.name)
            torch.save(packet, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
        sync_directory(path.parent)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def immutable_checkpoint(source, destination):
    """Hard-link a saved inode once; later atomic last.pt replacements leave it intact."""
    expected = sha256_file(source)
    if destination.exists():
        if sha256_file(destination) != expected:
            raise ValueError(f"immutable scheduled checkpoint already differs: {destination}")
    else:
        os.link(source, destination)
        sync_directory(destination.parent)
    return expected


def runtime_info(torch, np):
    if torch.cuda.device_count() != 1:
        raise RuntimeError("train/probe require exactly one visible CUDA GPU; set CUDA_VISIBLE_DEVICES explicitly")
    torch.cuda.set_device(0)
    device = torch.cuda.get_device_properties(0)
    packages = {}
    for name in ("numpy", "pyarrow", "matplotlib", "rl4co", "torchrl", "tensordict"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return dict(python=platform.python_version(), executable=sys.executable, torch=str(torch.__version__),
                torch_cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), numpy=np.__version__,
                gpu_name=device.name, gpu_memory_bytes=device.total_memory,
                gpu_capability=[device.major, device.minor], gpu_uuid=str(getattr(device, "uuid", "unavailable")),
                cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), packages=packages,
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                float32_matmul_precision=torch.get_float32_matmul_precision(),
                cuda_matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                cudnn_tf32=torch.backends.cudnn.allow_tf32, cudnn_benchmark=torch.backends.cudnn.benchmark,
                cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"))


def run_config(args, manifest):
    return dict(schema=SCHEMA, mode=args.command, never_formal=args.command == "probe",
                model="matnet-radar", view="cvrp", initialization="scratch", customers=args.customers,
                starts=args.starts, val_starts=args.val_starts, microbatch=args.microbatch,
                batch_size=args.batch_size, epochs=args.epochs, seed=args.seed,
                shuffle_seed=args.seed, val_seed=5678, val_every=args.val_every,
                train_count=len(manifest["train"]), val_count=len(manifest["val"]),
                manifest_sha256=manifest["manifest_sha256"], manifest=str(args.manifest),
                data_root=str(args.data_root), deps=str(args.deps), reader=os.environ.get("EVRPTWD_READER"),
                optimizer="Adam", lr=4e-4, weight_decay=1e-6, precision="float32",
                milestones=[2001, 2101], gamma=0.1, training_augmentations=1, validation_augmentations=1,
                checkpoint_every_updates=args.checkpoint_every,
                probe_updates=args.probe_updates if args.command == "probe" else None,
                probe_val_count=args.probe_val_count if args.command == "probe" else None,
                reward_definition=REWARD_NOTE, trainer="ACVRPTrainer._train_one_batch")


class Worker:
    def __init__(self, args, manifest, sources, torch, np):
        self.args, self.torch, self.np = args, torch, np
        self.folder = args.out
        self.config = run_config(args, manifest)
        self.sources = sources
        self.lock = OutputLock(self.folder, args.resume)
        self.journal = None
        try:
            self._initialize(manifest)
        except BaseException:
            if self.journal is not None:
                self.journal.close()
            self.lock.close()
            raise

    def _initialize(self, manifest):
        args, torch, np = self.args, self.torch, self.np
        self._session_clock = time.perf_counter()
        self.runtime = runtime_info(torch, np)
        self.head = dict(schema=SCHEMA, config_sha256=object_hash(self.config), source_sha256=self.sources["source_sha256"],
                         manifest_sha256=self.config["manifest_sha256"], never_formal=self.config["never_formal"])
        self.last = self.folder / "last.pt"
        self.train, self.val = manifest["train"], manifest["val"]
        packet = None
        if args.resume:
            recorded = read(self.folder / "run.json")
            if recorded["config"] != self.config or recorded["sources"] != self.sources:
                raise ValueError("resume requires the exact original configuration, manifest and source files")
            packet = torch.load(self.last, map_location="cpu", weights_only=False)
            if packet.get("head") != self.head or packet["config"] != self.config or packet["sources"] != self.sources:
                raise ValueError("checkpoint configuration or source identity differs")
            # The hardware and numerical libraries are part of exact replay; paths/PID are session metadata.
            keys = ("python", "torch", "torch_cuda", "cudnn", "numpy", "gpu_name", "gpu_capability", "packages",
                    "deterministic_algorithms", "float32_matmul_precision", "cuda_matmul_tf32",
                    "cudnn_tf32", "cudnn_benchmark", "cublas_workspace")
            if any(packet["runtime"][key] != self.runtime[key] for key in keys):
                raise ValueError("exact resume requires the original numerical library versions and GPU model")
        for sub in ("checkpoints", "epochs", "validation", "faults", "sessions"):
            (self.folder / sub).mkdir(exist_ok=True)
        self.journal = Journal(self.folder / "events.sqlite")
        self.run_id = packet["run_id"] if packet else "matnet-scale-" + uuid.uuid4().hex
        self.state = dict(packet["state"]) if packet else dict(epoch=1, offset=0, step=0, phase="train", exposures=0, optimizer_steps=0)
        self._wall_prior = self.state.get("cumulative_wall_seconds", 0.0)
        from learning.campaign.road import Adapter
        seed_all(args.seed, torch, np)
        self.adapter = Adapter("matnet-radar", "cvrp", size=args.customers, starts=args.starts,
                               batch=args.microbatch, initialization="scratch", train_epochs=args.epochs)
        if (self.adapter.config["lr"] != 4e-4 or self.adapter.config["weight_decay"] != 1e-6
                or self.adapter.config["precision"] != "float32" or self.adapter.milestones != [2001, 2101]):
            raise ValueError("native scratch Adam/FP32/absolute epoch schedule differs")
        if packet:
            self.journal.restore(packet["journal"], self.folder / "faults")
            self.adapter.load_state_dict(packet["model_and_optimizer"])
            restore_rng(packet["rng"], torch, np)
            self.validate_cursor()
            self.materialize()
        else:
            dump(self.folder / "run.json", dict(**self.head, run_id=self.run_id, config=self.config,
                 sources=self.sources, runtime=self.runtime, adapter_config=self.adapter.config,
                 local_500_1000_gpu_validation_claim=False))
            self.save()
        self.session_start = time.time()
        dump(self.folder / "sessions" / f"{time.time_ns()}.json", dict(run_id=self.run_id, resumed=args.resume,
             runtime=self.runtime, pid=os.getpid(), started=self.session_start, restored_state=self.state))

    def validate_cursor(self):
        updates = self.journal.rows("update")
        if len(updates) != self.state["step"]:
            raise ValueError("checkpoint update cursor differs from the original journal")
        if (sum(len(r[3]["instance_ids"]) for r in updates) != self.state["exposures"]
                or self.state["optimizer_steps"] != self.state["step"]):
            raise ValueError("checkpoint exposure/optimizer cursor differs from the original journal")
        if not 0 <= self.state["offset"] <= len(self.train):
            raise ValueError("invalid checkpoint epoch offset")
        from .data import epoch_indices
        offsets = {}
        order_epoch, order = None, None
        for expected_step, (_, _, epoch, rec) in enumerate(updates):
            offset = offsets.get(epoch, 0)
            if order_epoch != epoch:
                order = epoch_indices(len(self.train), epoch, self.args.seed)
                order_epoch = epoch
            expected_ids = [self.train[i]["instance_id"] for i in order[offset:offset + self.args.batch_size]]
            if (rec["step"] != expected_step or rec["offset"] != offset or rec["epoch"] != epoch
                    or rec["instance_ids"] != expected_ids):
                raise ValueError("journal step, offset or source exposure sequence differs")
            offsets[epoch] = offset + len(expected_ids)
        if (any(offsets.get(epoch, 0) != len(self.train) for epoch in range(1, self.state["epoch"]))
                or offsets.get(self.state["epoch"], 0) != self.state["offset"]
                or any(epoch > self.state["epoch"] for epoch in offsets)):
            raise ValueError("checkpoint epoch/offset cursor disagrees with journal exposure sequence")

    def wall_seconds(self):
        return self._wall_prior + time.perf_counter() - self._session_clock

    def save(self):
        self.state["cumulative_wall_seconds"] = self.wall_seconds()
        self.journal.flush()
        packet = dict(head=self.head, config=self.config, sources=self.sources, runtime=self.runtime,
                      run_id=self.run_id, state=dict(self.state), journal=self.journal.identity(),
                      model_and_optimizer=self.adapter.state_dict(), rng=capture_rng(self.torch, self.np))
        write_checkpoint(self.last, packet, self.torch)
        dump(self.folder / "last.json", dict(**self.head, run_id=self.run_id, state=self.state,
             journal=packet["journal"], checkpoint_sha256=sha256_file(self.last)))

    def status(self, label, **extra):
        self.state["cumulative_wall_seconds"] = self.wall_seconds()
        dump(self.folder / "status.json", dict(**self.head, run_id=self.run_id, status=label,
             state=self.state, runtime=self.runtime, updated=time.time(), **extra))

    def materialize(self):
        """Regenerate derived receipts; quarantine any files beyond the restored prefix."""
        for kind, sub in (("epoch", "epochs"), ("validation", "validation")):
            records = {f"{epoch:04d}.json": rec for _, _, epoch, rec in self.journal.rows(kind)}
            for path in (self.folder / sub).glob("*.json"):
                if path.name not in records:
                    path.rename(self.folder / "faults" / f"orphan-{sub}-{time.time_ns()}-{path.name}")
            for name, rec in records.items():
                if kind == "epoch":
                    rec = dict(rec, **self.timing_totals(through_epoch=rec["epoch"]))
                    rec["cumulative_wall_seconds"] = max(rec["cumulative_wall_seconds"],
                        *(values[3] for epoch, values in self._timings.items() if epoch <= rec["epoch"]))
                dump(self.folder / sub / name, rec)
            if not records:
                prefix = "train" if kind == "epoch" else "val"
                for name in (f"{prefix}_curve.csv", f"{prefix}_curves.png"):
                    path = self.folder / name
                    if path.exists():
                        path.rename(self.folder / "faults" / f"orphan-curve-{time.time_ns()}-{name}")
        self.select_best()

    def timing_totals(self, through_epoch=None):
        # Parse each durable receipt once per process, including after a resume.
        if not hasattr(self, "_timing_cursor"):
            self._timing_cursor, self._timings = 0, {}
        for cursor, kind, epoch, payload in self.journal.db.execute(
                "SELECT id,kind,epoch,payload FROM events WHERE id>? ORDER BY id", (self._timing_cursor,)):
            rec = json.loads(payload)
            values = self._timings.setdefault(epoch, [0., 0., 0., 0.])
            if kind == "update":
                values[0] += rec["wall_seconds"]
                values[1] += rec["update_seconds"]
            elif kind == "validation":
                values[2] += rec["seconds"]
            values[3] = max(values[3], rec.get("cumulative_wall_seconds", 0.))
            self._timing_cursor = cursor
        selected = [values for epoch, values in self._timings.items() if through_epoch is None or epoch <= through_epoch]
        train, native, val = (math.fsum(values[i] for values in selected) for i in range(3))
        result = dict(train_wall_seconds=train, native_update_seconds=native,
                      validation_wall_seconds=val, train_gpu_hours=train / 3600, validation_gpu_hours=val / 3600,
                      gpu_hours=(train + val) / 3600,
                      timing_definition="train/validation GPU wall time includes input I/O and CPU replay; cumulative wall includes initialization, checkpoints and curves, excludes downtime")
        if through_epoch is not None:
            values = self._timings.get(through_epoch, [0., 0., 0., 0.])
            result.update(epoch_train_gpu_hours=values[0] / 3600, epoch_validation_gpu_hours=values[2] / 3600)
        return result

    def select_best(self):
        vals = self.journal.rows("validation")
        if self.config["never_formal"] or not vals:
            for name in ("best.pt", "best.json"):
                (self.folder / name).unlink(missing_ok=True)
            return
        history = {epoch: rec["rows"] for _, _, epoch, rec in vals}
        choice = choose_best(history)
        chosen = next(rec for _, _, epoch, rec in vals if epoch == choice["epoch"])
        source = self.folder / "checkpoints" / f"epoch-{choice['epoch']:04d}.pt"
        if sha256_file(source) != chosen["checkpoint_sha256"]:
            raise ValueError("selected immutable checkpoint hash differs from validation receipt")
        temp = self.folder / (".best-" + uuid.uuid4().hex)
        try:
            os.link(source, temp)
            os.replace(temp, self.folder / "best.pt")
            sync_directory(self.folder)
        finally:
            temp.unlink(missing_ok=True)
        dump(self.folder / "best.json", dict(**self.head, run_id=self.run_id, **choice,
             best_sha256=chosen["checkpoint_sha256"]))

    def train_epoch(self):
        from .data import epoch_indices
        from learning.scratch.curves import summarize_updates
        args, state = self.args, self.state
        epoch = state["epoch"]
        order = epoch_indices(len(self.train), epoch, args.seed)
        while state["offset"] < len(order):
            if args.command == "probe" and state["step"] >= args.probe_updates:
                return False
            offset = state["offset"]
            rows = [self.train[i] for i in order[offset:offset + args.batch_size]]
            started = time.perf_counter()
            receipt = self.adapter.update(rows, epoch, state["step"])
            self.torch.cuda.synchronize()
            validate_receipt(receipt, rows, args.starts)
            receipt.update(epoch=epoch, step=state["step"], offset=offset,
                           wall_seconds=time.perf_counter() - started)
            self.journal.add("update", epoch, receipt)
            state.update(offset=offset + len(rows), step=state["step"] + 1,
                         exposures=state["exposures"] + len(rows), optimizer_steps=state["optimizer_steps"] + 1)
            self.status("probing" if args.command == "probe" else "training", last_update=receipt)
            if state["step"] % args.checkpoint_every == 0:
                self.save()
        updates = [rec for _, _, _, rec in self.journal.rows("update", epoch)]
        sequence = [i for rec in updates for i in rec["instance_ids"]]
        if sequence != [self.train[i]["instance_id"] for i in order]:
            raise ValueError("epoch did not traverse every manifest row exactly once in the frozen order")
        native = self.adapter.end_epoch(epoch)
        summary = dict(epoch=epoch, run_id=self.run_id, **summarize_updates(updates),
                       cumulative_exposures=state["exposures"], cumulative_updates=state["optimizer_steps"],
                       train_order_sha256=object_hash(sequence), native_scheduler=native,
                       never_formal=self.config["never_formal"], cumulative_wall_seconds=self.wall_seconds(),
                       **self.timing_totals(through_epoch=epoch))
        self.journal.add("epoch", epoch, summary)
        state["phase"] = "epoch_complete"
        self.save()
        return True

    def validate_epoch(self):
        epoch = self.state["epoch"]
        checkpoint = self.folder / "checkpoints" / f"epoch-{epoch:04d}.pt"
        expected = immutable_checkpoint(self.last, checkpoint)
        started = time.perf_counter()
        self.status("validating")
        receipt = validation(self.adapter, self.val, self.args.val_starts, self.torch, self.np)
        receipt.update(epoch=epoch, run_id=self.run_id, checkpoint_sha256=expected,
                       seconds=time.perf_counter() - started, never_formal=False, cumulative_wall_seconds=self.wall_seconds())
        self.journal.add("validation", epoch, receipt)
        self.state["phase"] = "validated"
        self.save()

    def render(self):
        from learning.scratch.curves import render
        self.materialize()
        render(self.folder, f"matnet-radar-cvrp Cus{self.args.customers}", REWARD_NOTE)

    def finish(self):
        args, state = self.args, self.state
        expected_vals = list(range(args.val_every, args.epochs + 1, args.val_every))
        actual_vals = [epoch for _, _, epoch, _ in self.journal.rows("validation")]
        if (state["exposures"] != len(self.train) * args.epochs
                or len(self.journal.rows("epoch")) != args.epochs or actual_vals != expected_vals):
            raise ValueError("formal run counts or scheduled validations are incomplete")
        if state["phase"] != "complete":
            state["phase"] = "complete"
            self.save()
        dump(self.folder / "complete.json", dict(**self.head, run_id=self.run_id, state=dict(state),
             validation_epochs=actual_vals, checkpoint_sha256=sha256_file(self.last), runtime=self.runtime,
             cumulative_wall_seconds=self.wall_seconds(), **self.timing_totals()))
        self.status("complete")

    def run(self):
        args, state = self.args, self.state
        if state["phase"] == "complete":
            self.finish()
            self.render()
            return
        while state["epoch"] <= args.epochs:
            epoch = state["epoch"]
            if state["phase"] == "train" and not self.train_epoch():
                break
            if args.command == "train" and epoch % args.val_every == 0 and state["phase"] == "epoch_complete":
                self.validate_epoch()
            self.render()
            state.update(epoch=epoch + 1, offset=0, phase="train")
            self.save()
            if args.command == "probe" and state["step"] >= args.probe_updates:
                break
        if args.command == "probe":
            if state["step"] != args.probe_updates:
                raise ValueError("probe update budget exceeds configured epochs")
            self.save()
            summary = dict(**self.head, run_id=self.run_id, status="probe_complete", state=dict(state),
                           formal_training=False, runtime=self.runtime,
                           config=self.config, local_500_1000_gpu_validation_claim=False,
                           cumulative_wall_seconds=self.wall_seconds(), **self.timing_totals())
            updates = [rec for _, _, _, rec in self.journal.rows("update")]
            summary["updates"] = [dict(step=r["step"], epoch=r["epoch"], instances=len(r["instance_ids"]),
                wall_seconds=r["wall_seconds"], native_seconds=r["update_seconds"],
                instances_per_second=len(r["instance_ids"]) / r["wall_seconds"],
                peak_allocated_mib=r["peak_allocated_mib"], peak_reserved_mib=r["peak_reserved_mib"]) for r in updates]
            summary["instances_per_second"] = sum(len(r["instance_ids"]) for r in updates) / summary["train_wall_seconds"]
            summary["peak_allocated_mib"] = max(r["peak_allocated_mib"] for r in updates)
            summary["peak_reserved_mib"] = max(r["peak_reserved_mib"] for r in updates)
            if args.probe_val_count:
                validation_started = time.perf_counter()
                summary["probe_validation"] = validation(self.adapter, self.val[:args.probe_val_count],
                    args.val_starts, self.torch, self.np)
                summary["probe_validation"]["seconds"] = time.perf_counter() - validation_started
            summary["cumulative_wall_seconds"] = self.wall_seconds()
            summary["checkpoint_sha256"] = sha256_file(self.last)
            dump(self.folder / "probe.json", summary)
            self.status("probe_complete")
        else:
            self.finish()
        self.render()

    def close(self):
        try:
            self.journal.close()
        finally:
            self.lock.close()


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    sub = result.add_subparsers(dest="command", required=True)
    for command in ("prepare", "probe", "train"):
        p = sub.add_parser(command)
        p.add_argument("--customers", required=True, type=int, choices=tuple(TRAIN_COUNTS))
        p.add_argument("--data-root", required=True, type=Path)
        p.add_argument("--manifest", required=True, type=Path)
        if command == "prepare":
            p.add_argument("--workers", type=int, default=4)
            continue
        p.add_argument("--deps", required=True, type=Path)
        p.add_argument("--out", required=True, type=Path)
        p.add_argument("--microbatch", required=True, type=int)
        p.add_argument("--batch-size", type=int, default=64, help="effective examples per Adam update, including weighted tail")
        p.add_argument("--epochs", type=int, default=1000)
        p.add_argument("--seed", type=int, default=1234)
        p.add_argument("--starts", type=int, help="training POMO starts, defaults to customers; fewer is an explicit protocol change")
        p.add_argument("--val-starts", type=int, help="validation POMO starts, independently defaults to customers")
        p.add_argument("--val-every", type=int, default=50)
        p.add_argument("--checkpoint-every", type=int, default=24, help="durable resume checkpoint interval in Adam updates")
        p.add_argument("--resume", action="store_true")
        if command == "probe":
            p.add_argument("--probe-updates", type=int, default=1)
            p.add_argument("--probe-val-count", type=int, default=0, help="optional validation subset; remains never-formal")
    return result


def parse_args(argv=None):
    p = parser()
    args = p.parse_args(argv)
    for field in ("data_root", "manifest", "deps", "out"):
        if hasattr(args, field):
            setattr(args, field, getattr(args, field).expanduser().resolve())
    if args.command == "prepare":
        if args.workers <= 0:
            p.error("--workers must be positive")
        return args
    for protected in (args.data_root, args.deps, ROOT):
        if args.out == protected or args.out.is_relative_to(protected):
            p.error("--out must be outside the dataset, dependency bundle and source checkout")
    args.starts = args.customers if args.starts is None else args.starts
    args.val_starts = args.customers if args.val_starts is None else args.val_starts
    if any(getattr(args, key) <= 0 for key in ("microbatch", "batch_size", "epochs", "val_every", "checkpoint_every")):
        p.error("batch sizes, epochs, validation frequency and checkpoint interval must be positive")
    if not 2 <= args.starts <= args.customers or not 1 <= args.val_starts <= args.customers:
        p.error("training POMO starts must be 2..customers (one start gives zero advantage); validation starts must be 1..customers")
    if not 0 <= args.seed < 2**32:
        p.error("--seed must fit an unsigned 32-bit integer")
    if args.command == "probe":
        if not 0 < args.probe_updates <= math.ceil(TRAIN_COUNTS[args.customers] / args.batch_size) * args.epochs:
            p.error("--probe-updates must fit the configured full-epoch budget")
        if not 0 <= args.probe_val_count <= 300:
            p.error("--probe-val-count must be between 0 and 300")
    return args


def main(argv=None):
    args = parse_args(argv)
    from .data import load_manifest, prepare
    if args.command == "prepare":
        prepare(args.data_root, args.customers, args.manifest, workers=args.workers)
        print(canonical(dict(status="prepared", manifest=str(args.manifest), customers=args.customers)))
        return 0
    # This must happen before any adapter/runtime imports initialize adapters.paths.DEPS.
    os.environ["EVB_DEPS"] = str(args.deps)
    os.environ.setdefault("EVRPTWD_READER", str(args.deps / "learning/EVRPTW-D-HF"))
    previous = sys.modules.get("adapters.paths")
    if previous is not None and previous.DEPS != args.deps:
        raise RuntimeError("adapters.paths was already imported with another EVB_DEPS; start a fresh process")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    sources = verify_sources(args.deps)
    manifest = load_manifest(args.manifest, args.data_root, args.customers)
    if len(manifest["train"]) != TRAIN_COUNTS[args.customers] or len(manifest["val"]) != 300:
        raise ValueError("the manifest has the wrong complete train/validation counts")
    import numpy as np
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    worker = Worker(args, manifest, sources, torch, np)
    try:
        worker.run()
    except BaseException as error:
        dump(worker.folder / "faults" / f"fault-{time.time_ns()}.json", dict(run_id=worker.run_id,
             never_formal=args.command == "probe", error=repr(error), traceback=traceback.format_exc(), state=worker.state))
        worker.status("fault", error=repr(error))
        raise
    finally:
        worker.close()
    return 0
