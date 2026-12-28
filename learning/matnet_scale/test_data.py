"""CPU-only frozen-manifest, read-only scope and Parquet integrity checks."""
import copy
import hashlib
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from learning.matnet_scale import data


def fixture_document(customers=1000):
    splits = {}
    for split, count in (("train", data.TRAIN_PER_CITY[customers]), ("val", data.VAL_PER_CITY)):
        rows = []
        for city in data.CITIES:
            for i in range(count):
                identity = hashlib.sha256(f"{customers}/{city}/{split}/{i}".encode()).hexdigest()[:24]
                rows.append(dict(instance_id=identity, city=city, split=split, n=customers,
                                 cs_budget=data.CS_BUDGET[customers], bytes=1,
                                 path=f"instances/{city}/{split}/Cus{customers}/{identity}.parquet", sha256="1" * 64,
                                 content_sha256="2" * 64, solver_input_sha256="3" * 64))
        splits[split] = data._ordered_rows(list(reversed(rows)), split, customers)
    return data._document(customers, splits)


def write_index(root, doc):
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = []
    for split in ("train", "val"):
        for row in doc[split]:
            rows.append({**{k: v for k, v in row.items() if k not in ("ordinal", "seed", "relative_path")},
                         "path": row["relative_path"]})
    # This row must never enter the manifest or trigger a read of a test file.
    rows.append({**rows[0], "split": "test1", "instance_id": "0" * 24, "path": "FORBIDDEN-TEST-FILE"})
    pq.write_table(pa.Table.from_pylist(rows), root / "index.parquet")
    return data.sha256_file(root / "index.parquet")


class ManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs = {n: fixture_document(n) for n in (100, 500, 1000)}

    def test_all_scale_counts_city_interleave_validation_seeds_and_station_budgets(self):
        for n, doc in self.docs.items():
            with self.subTest(customers=n):
                data._validate_document(doc, n)
                self.assertEqual(len(doc["train"]), {100: 10000, 500: 2000, 1000: 1000}[n])
                self.assertEqual(len(doc["val"]), 300)
                self.assertEqual([r["city"] for r in doc["train"][:10]], list(data.CITIES))
                self.assertEqual([r["seed"] for r in doc["val"]], list(range(5678, 5978)))
                self.assertEqual([r["ordinal"] for r in doc["train"]], list(range(doc["train_count"])))
                self.assertEqual(doc["raw_node_count"], n + data.CS_BUDGET[n] + 1)
                city_rows = [r for r in doc["train"] if r["city"] == "chicago"]
                self.assertEqual(city_rows, sorted(city_rows, key=lambda r: hashlib.sha256(
                    ("evb-campaign-v1/" + r["instance_id"]).encode()).digest()))

    def test_absolute_epoch_shuffle_matches_legacy_and_preserves_global_rng(self):
        from learning.campaign.protocol import permutation
        before = random.getstate()
        for count in (1000, 2000, 10000):
            for epoch in (1, 19, 1000):
                self.assertEqual(data.epoch_indices(count, epoch), permutation(count, epoch))
                self.assertEqual(sorted(data.epoch_indices(count, epoch)), list(range(count)))
        self.assertEqual(before, random.getstate())
        self.assertNotEqual(data.epoch_indices(1000, 1), data.epoch_indices(1000, 2))
        expected = list(range(1000))
        random.Random("evb-v1/4321/4").shuffle(expected)
        self.assertEqual(data.epoch_indices(1000, 4, seed=4321), expected)
        for args in ((0, 1), (1, 0), (True, 1), (1, True), (1, 1, True)):
            with self.assertRaises(ValueError):
                data.epoch_indices(*args)

    def test_invalid_scope_counts_hashes_paths_ordinals_and_order_are_rejected(self):
        mutations = [lambda d: d["train"].pop(),
                     lambda d: d["train"].__setitem__(1, copy.deepcopy(d["train"][0])),
                     lambda d: d["val"][0].__setitem__("seed", 1),
                     lambda d: d["val"][0].__setitem__("seed", 5678.0),
                     lambda d: d["train"][0].__setitem__("ordinal", False),
                     lambda d: d["train"][0].__setitem__("split", "test1"),
                     lambda d: d["train"][0].__setitem__("relative_path", "../../outside.parquet"),
                     lambda d: d["train"][0].__setitem__("relative_path", "/outside.parquet"),
                     lambda d: d["train"][0].__setitem__("sha256", "x" * 64),
                     lambda d: d["train"][0].__setitem__("bytes", True),
                     lambda d: d["train"].reverse(),
                     lambda d: d.__setitem__("dataset_revision", "wrong"),
                     lambda d: d["train"][0].__setitem__("n", 500),
                     lambda d: d["train"][0].__setitem__("cs_budget", 30),
                     lambda d: d.__setitem__("customers", 500),
                     lambda d: d.__setitem__("test1", [])]
        for i, mutate in enumerate(mutations):
            with self.subTest(mutation=i):
                doc = copy.deepcopy(self.docs[1000])
                mutate(doc)
                with self.assertRaises(ValueError):
                    data._validate_document(doc)
        for n in (True, 0, 101, 500.0):
            with self.assertRaises(ValueError):
                data._customers(n)
        with self.assertRaises(ValueError):
            data._validate_document(self.docs[1000], 500)

    def test_city_counts_and_cross_split_id_overlap_are_rejected(self):
        doc = copy.deepcopy(self.docs[1000])
        row = doc["train"][0]
        row["city"] = "dallas"
        row["relative_path"] = row["relative_path"].replace("/chicago/", "/dallas/")
        with self.assertRaisesRegex(ValueError, "count"):
            data._validate_document(doc)
        doc = copy.deepcopy(self.docs[1000])
        row = doc["val"][0]
        identity = doc["train"][0]["instance_id"]
        row["relative_path"] = row["relative_path"].replace(row["instance_id"], identity)
        row["instance_id"] = identity
        doc["val"] = data._ordered_rows(doc["val"], "val", 1000)
        with self.assertRaisesRegex(ValueError, "overlap"):
            data._validate_document(doc)

    def test_loading_matches_real_index_rows_and_adds_only_runtime_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            doc = copy.deepcopy(self.docs[1000])
            expected = write_index(root, doc)
            doc["index_sha256"] = expected
            manifest = root / "manifest.json"
            raw = json.dumps(doc).encode()
            manifest.write_bytes(raw)
            sidecar = Path(str(manifest) + ".sha256")
            sidecar.write_text(f"{hashlib.sha256(raw).hexdigest()}  {manifest.name}\n")
            with patch.object(data, "INDEX_SHA256", expected), patch.object(data, "_verify_instance", side_effect=AssertionError("no instance reads at load")):
                loaded = data.load_manifest(manifest, root, 1000)
            self.assertEqual(loaded["manifest_sha256"], hashlib.sha256(raw).hexdigest())
            self.assertEqual(loaded["train"][0]["path"], str(root / doc["train"][0]["relative_path"]))
            self.assertNotIn("path", doc["train"][0])
            self.assertEqual(manifest.read_bytes(), raw)
            sidecar.write_text("0" * 64 + "  manifest.json\n")
            with patch.object(data, "INDEX_SHA256", expected):
                with self.assertRaisesRegex(ValueError, "sidecar"):
                    data.load_manifest(manifest, root)
            sidecar.unlink()
            forged = copy.deepcopy(doc)
            forged["train"][0]["sha256"] = "0" * 64
            manifest.write_text(json.dumps(forged))
            with patch.object(data, "INDEX_SHA256", expected):
                with self.assertRaisesRegex(ValueError, "fixed index"):
                    data.load_manifest(manifest, root)
            manifest.write_bytes(raw)
            (root / "index.parquet").write_bytes(b"changed")
            with patch.object(data, "INDEX_SHA256", expected):
                with self.assertRaisesRegex(ValueError, "index SHA"):
                    data.load_manifest(manifest, root)

    def test_paths_cannot_escape_by_symlink(self):
        with tempfile.TemporaryDirectory() as folder:
            parent = Path(folder)
            root = parent / "data"
            root.mkdir()
            (root / "instances").symlink_to(parent, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "escapes"):
                data._runtime_path(root, self.docs[1000]["train"][0]["relative_path"])

    def test_atomic_create_never_overwrites_files_or_broken_symlinks(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "manifest.json"
            data._write_new(path, b"original")
            with self.assertRaises(FileExistsError):
                data._write_new(path, b"overwrite")
            self.assertEqual(path.read_bytes(), b"original")
            link = root / "broken-link"
            link.symlink_to(root / "missing")
            with self.assertRaises(FileExistsError):
                data._write_new(link, b"overwrite")


class PreparationTests(unittest.TestCase):
    def test_preparation_artifacts_are_portable_create_only_and_data_read_only(self):
        with tempfile.TemporaryDirectory() as folder:
            parent = Path(folder)
            root = parent / "data"
            root.mkdir()
            (root / "index.parquet").write_bytes(b"fixed synthetic index")
            digest = data.sha256_file(root / "index.parquet")
            doc = fixture_document(1000)
            rows = {split: doc[split] for split in ("train", "val")}
            seen = []

            def verify(row, data_root):
                self.assertEqual(data_root, root)
                self.assertIn(row["split"], ("train", "val"))
                seen.append(row["instance_id"])
                return dict(instance_id=row["instance_id"], relative_path=row["relative_path"], city=row["city"],
                            split=row["split"], bytes=row["bytes"], schema=data.INSTANCE_SCHEMA)

            manifest = parent / "out" / "cus1000.json"
            with patch.object(data, "INDEX_SHA256", digest), patch.object(data, "_index_rows", return_value=rows), patch.object(data, "_verify_instance", side_effect=verify):
                report = data.prepare(root, 1000, manifest, workers=2)
                self.assertEqual(report["status"], "passed")
                self.assertEqual(report["verified_files"], 1300)
                self.assertEqual(len(seen), 1300)
                self.assertEqual(data.sha256_file(manifest), report["manifest_sha256"])
                self.assertEqual(Path(str(manifest) + ".sha256").read_text(), f"{report['manifest_sha256']}  {manifest.name}\n")
                saved = json.loads(manifest.read_text())
                data._validate_document(saved, 1000)
                self.assertNotIn("path", saved["train"][0])
                self.assertEqual(json.loads(Path(str(manifest) + ".verification.json").read_text())["status"], "passed")
                with self.assertRaises(FileExistsError):
                    data.prepare(root, 1000, manifest)
                with self.assertRaisesRegex(ValueError, "outside"):
                    data.prepare(root, 1000, root / "forbidden.json")
            self.assertEqual(list(root.iterdir()), [root / "index.parquet"])
            self.assertEqual((root / "index.parquet").read_bytes(), b"fixed synthetic index")

    def test_failed_verification_creates_only_failure_report(self):
        with tempfile.TemporaryDirectory() as folder:
            parent = Path(folder)
            root = parent / "data"
            root.mkdir()
            (root / "index.parquet").write_bytes(b"fixed synthetic index")
            digest = data.sha256_file(root / "index.parquet")
            doc = fixture_document(1000)
            manifest = parent / "failed.json"
            with patch.object(data, "INDEX_SHA256", digest), patch.object(data, "_index_rows", return_value={s: doc[s] for s in ("train", "val")}), patch.object(data, "_verify_instance", side_effect=ValueError("fixture mismatch")):
                with self.assertRaisesRegex(ValueError, "1300 instance/index checks failed"):
                    data.prepare(root, 1000, manifest, workers=2)
            self.assertFalse(manifest.exists())
            self.assertFalse(Path(str(manifest) + ".sha256").exists())
            report_path = Path(str(manifest) + ".verification.json")
            report = json.loads(report_path.read_text())
            self.assertEqual(report["status"], "failed")
            self.assertEqual(report["missing_or_mismatched_files"], 1300)
            with patch.object(data, "_index_rows", side_effect=AssertionError("must refuse before reading")):
                with self.assertRaises(FileExistsError):
                    data.prepare(root, 1000, manifest)


class ParquetIntegrityTests(unittest.TestCase):
    def make(self, root, *, customers=100, schema_name=None, node_indices=None, node_types=None,
             matrix_width=None, station_metadata=None, matrix_type=None):
        import pyarrow as pa
        import pyarrow.parquet as pq

        identity = "f" * 24
        stations = data.CS_BUDGET[customers]
        n = customers + stations + 1
        matrix_width = n if matrix_width is None else matrix_width
        row = dict(instance_id=identity, city="chicago", split="train", n=customers, cs_budget=stations,
                   relative_path=f"instances/chicago/train/Cus{customers}/{identity}.parquet",
                   content_sha256="2" * 64, solver_input_sha256="3" * 64)
        columns = {"instance_id": [identity] * n,
                   "node_idx": pa.array(list(range(n)) if node_indices is None else node_indices, type=pa.int32()),
                   "location_id": ["node"] * n,
                   "type": node_types or ["depot"] + ["customer"] * customers + ["charging"] * stations}
        for name in ("lon", "lat", "demand_cm3", "ready_s", "due_s", "service_s", "charge_kw"):
            columns[name] = pa.array([0.] * n, type=pa.float64())
        for name in data.MATRIX_COLUMNS:
            columns[name] = pa.array([[0.] * matrix_width] * n, type=matrix_type or pa.list_(pa.float64()))
        info = dict(instance_id=identity, city="chicago", split="train", customer_count=customers,
                    station_count=stations if station_metadata is None else station_metadata, node_count=n)
        metadata = dict(schema=schema_name or data.INSTANCE_SCHEMA, content_sha256=row["content_sha256"],
                        payload=dict(instance=info))
        table = pa.table(columns).replace_schema_metadata({b"evrptwd.instance": json.dumps(metadata).encode()})
        path = root / row["relative_path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path, row_group_size=53)
        row.update(bytes=path.stat().st_size, sha256=data.sha256_file(path))
        return row, path

    def test_all_scale_v2_layouts_with_multiple_row_groups_are_accepted(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for n in (100, 500, 1000):
                with self.subTest(customers=n):
                    row, _ = self.make(root, customers=n)
                    result = data._verify_instance(row, root)
                    self.assertEqual(result["schema"], data.INSTANCE_SCHEMA)
                    self.assertEqual(result["node_count"], n + data.CS_BUDGET[n] + 1)

    def test_hash_bytes_content_and_schema_mismatches_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            row, _ = self.make(root)
            for field, value, message in (("sha256", "0" * 64, "SHA-256"), ("bytes", row["bytes"] + 1, "byte count"),
                                          ("content_sha256", "9" * 64, "content SHA")):
                with self.subTest(field=field):
                    with self.assertRaisesRegex(ValueError, message):
                        data._verify_instance({**row, field: value}, root)
            row, _ = self.make(root, schema_name="evrptwd_solver_instance_v1")
            with self.assertRaisesRegex(ValueError, "not evrptwd_solver_instance_v2"):
                data._verify_instance(row, root)
            row, _ = self.make(root, station_metadata=9)
            with self.assertRaisesRegex(ValueError, "station_count"):
                data._verify_instance(row, root)

    def test_wrong_nodes_types_and_matrix_footer_geometry_are_rejected(self):
        import pyarrow as pa
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            indices = list(range(111))
            indices[2] = 1
            row, _ = self.make(root, node_indices=indices)
            with self.assertRaisesRegex(ValueError, "node_idx"):
                data._verify_instance(row, root)
            types = ["customer", "depot"] + ["customer"] * 99 + ["charging"] * 10
            row, _ = self.make(root, node_types=types)
            with self.assertRaisesRegex(ValueError, "types/order"):
                data._verify_instance(row, root)
            row, _ = self.make(root, matrix_width=100)
            with self.assertRaisesRegex(ValueError, "matrix element count"):
                data._verify_instance(row, root)
            row, _ = self.make(root, matrix_type=pa.list_(pa.float32()))
            with self.assertRaisesRegex(ValueError, "matrix column type"):
                data._verify_instance(row, root)
            row, _ = self.make(root)
            row["split"] = "test1"
            with self.assertRaisesRegex(ValueError, "only train and val"):
                data._verify_instance(row, root)


if __name__ == "__main__":
    unittest.main()
