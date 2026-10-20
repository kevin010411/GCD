"""Collection checks use opaque bytes: the collector must never modify NIfTI data."""

import contextlib
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import collect_heatmaps as collector


class CollectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.input = self.root / "input"
        self.output = self.root / "output"

    def source(self, relative="run1/case1/method", method="hirescam@model.1.submodule.1.submodule.1.submodule"):
        folder = self.input / relative
        folder.mkdir(parents=True)
        (folder / "summary.json").write_text(json.dumps({
            "case": "case1", "method": method,
        }), encoding="utf-8")
        (folder.parent / "protocol.json").write_text(json.dumps({
            "model_config": {"path": "C:\\config\\modelA.py"},
            "class_id": 2, "layers": ["layer1", "layer2", "layer3"],
        }), encoding="utf-8")
        source = folder / "heatmap_original_space.nii.gz"
        source.write_bytes(relative.encode() * 100)
        return source

    def collect(self, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return collector.collect(self.input, self.output, show_progress=False, **kwargs)

    def test_hierarchy_names_bytes_resume_and_manifest(self):
        sources = [self.source(), self.source("run2/case1/method")]
        rows = self.collect(workers=4)
        filename = "case1_modelA_class2_xrescam_bottleneck.nii.gz"
        for index, row in enumerate(rows):
            target = self.output / f"run{index + 1}/case1" / filename
            self.assertEqual(Path(row["destination"]), target)
            self.assertEqual(target.read_bytes(), sources[index].read_bytes())
        manifest = json.loads((self.output / "heatmap_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest, rows)
        with patch.object(collector.shutil, "copy2", side_effect=AssertionError("resume copied")):
            self.assertEqual(self.collect(workers=1), rows)

    def test_dry_run_is_read_only_and_matches_serial_plan(self):
        self.source()
        serial = self.collect(dry_run=True, workers=1)
        self.assertEqual(self.collect(dry_run=True, workers=4), serial)
        self.assertFalse(self.output.exists())

    def test_flat_mode_and_collision_preflight(self):
        self.source()
        rows = self.collect(dry_run=True, flat=True)
        self.assertEqual(Path(rows[0]["destination"]).parent, self.output)
        self.source("run2/case1/method")
        with self.assertRaises(ValueError):
            self.collect(flat=True)
        self.assertFalse(self.output.exists())

    def test_conflict_blocks_all_copies(self):
        self.source()
        self.source("run2/case1/method")
        rows = self.collect(dry_run=True)
        target = Path(rows[-1]["destination"])
        target.parent.mkdir(parents=True)
        target.write_bytes(b"existing content")
        with patch.object(collector.shutil, "copy2") as copy:
            with self.assertRaises(ValueError):
                self.collect(workers=4)
            copy.assert_not_called()
        self.assertEqual(target.read_bytes(), b"existing content")
        self.assertFalse((self.output / "heatmap_manifest.json").exists())

    def test_root_input_and_nested_output_exclusion(self):
        source = self.source("method", "gradcam_L2")
        self.output = self.input / "collected"
        ignored = self.output / "heatmap_original_space.nii.gz"
        ignored.parent.mkdir(parents=True)
        ignored.write_bytes(b"ignore without summary")
        rows = self.collect(workers=2)
        self.assertEqual(len(rows), 1)
        target = self.output / "case1_modelA_class2_gradcam_layer2.nii.gz"
        self.assertEqual(target.read_bytes(), source.read_bytes())

    def test_invalid_workers(self):
        with self.assertRaises(ValueError):
            self.collect(workers=0)

    def test_parallel_executor_uses_multiple_threads(self):
        barrier = threading.Barrier(3, timeout=10)

        def task(value):
            barrier.wait()
            return threading.get_ident(), value

        results = collector.parallel_rows(task, [0, 1, 2], 3, "test", False)
        self.assertEqual([value for _, value in results], [0, 1, 2])
        self.assertEqual(len({thread for thread, _ in results}), 3)


if __name__ == "__main__":
    unittest.main()
