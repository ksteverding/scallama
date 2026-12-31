"""Run from the source tree with python3 -I tools/jacobian/test_convert.py."""

from collections import OrderedDict
import io
import os
from pathlib import Path
import pickle
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
import unittest
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
PUBLISHED = ROOT / "target/fetched/jlens.pt"
PUBLISHED_SHA256 = "aa26b68ed73cf903280dbd8d1806f4ed8580aad205f396a5c997ee19259c9b48"
WIDTH = 32


# Stand-ins for the names that PyTorch writes into an archive.
torch, utils = ModuleType("torch"), ModuleType("torch._utils")
exec("class HalfStorage: pass\nclass FloatStorage: pass", torch.__dict__)
exec("def _rebuild_tensor_v2(*_): pass", utils.__dict__)
sys.modules.update({"torch": torch, "torch._utils": utils})


class Stored:
    def __init__(self, key, count, kind):
        self.key, self.count, self.kind = key, count, kind


class Tensor:
    def __init__(self, key, strides=(WIDTH, 1), kind=torch.HalfStorage):
        self.storage, self.strides = Stored(str(key), WIDTH * WIDTH, kind), strides

    def __reduce__(self):
        return utils._rebuild_tensor_v2, (self.storage, 0, (WIDTH, WIDTH), self.strides, False, OrderedDict())


class Harmful:
    def __reduce__(self):
        return os.system, ("true",)


class Pickler(pickle.Pickler):
    def persistent_id(self, value):
        return ("storage", value.kind, value.key, "cpu", value.count) if isinstance(value, Stored) else None


def matrix(layer):
    return bytes((layer + place) % 251 for place in range(WIDTH * WIDTH * 2))


class ConvertTest(unittest.TestCase):
    def setUp(self):
        (ROOT / "target").mkdir(exist_ok=True)
        folder = TemporaryDirectory(dir=ROOT / "target")
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.output = self.folder / "lens.gguf"

    def archive(self, tensors, **more):
        path, described = self.folder / "lens.pt", io.BytesIO()
        Pickler(described, 2).dump({"J": tensors, "n_prompts": 12, "d_model": WIDTH, **more})
        with ZipFile(path, "w") as archive:
            archive.writestr("lens/data.pkl", described.getvalue())
            archive.writestr("lens/byteorder", "little")
            for layer in tensors:
                archive.writestr(f"lens/data/{layer}", matrix(layer))
        return path

    def convert(self, source, *options):
        return subprocess.run(["python3", "-I", "tools/jacobian/convert.py", source, self.output, *options],
                              cwd=ROOT, capture_output=True, text=True)

    def written(self):
        """The header fields and the bytes of every matrix in the converted file."""
        with self.output.open("rb") as gguf:
            def read(fmt):
                return struct.unpack(fmt, gguf.read(struct.calcsize(fmt)))

            def string():
                return gguf.read(read("<Q")[0]).decode()

            magic, version, tensors, fields = read("<4sIQQ")
            self.assertEqual((magic, version), (b"GGUF", 3))
            header = {string(): string() if read("<I")[0] == 8 else read("<I")[0] for _ in range(fields)}
            places = {string(): read("<IQQIQ") for _ in range(tensors)}
            start, matrices = (gguf.tell() + 31) // 32 * 32, {}
            for name, (rank, cols, rows, kind, offset) in places.items():
                self.assertEqual((rank, cols, kind, offset % 32), (2, rows, 1, 0))
                gguf.seek(start + offset)
                matrices[name] = gguf.read(rows * cols * 2)
            return header, matrices

    def refused(self, source, reason, *options):
        result = self.convert(source, *options)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(reason, result.stderr)
        self.assertFalse(self.output.exists())

    def test_every_matrix_arrives_at_its_layer(self):
        result = self.convert(self.archive({layer: Tensor(layer) for layer in (2, 0, 1)}), "--model", "some/model")
        self.assertEqual(result.returncode, 0, result.stderr)
        header, matrices = self.written()
        self.assertEqual(header["jlens.source_model"], "some/model")
        self.assertEqual((header["jlens.target_layer"], header["jlens.embedding_length"], header["jlens.n_prompts"]), (3, WIDTH, 12))
        self.assertEqual(matrices, {f"jlens.blk.{layer}.weight": matrix(layer) for layer in range(3)})

    def test_the_model_and_the_target(self):
        named = {"source_config": {"hf_model_name": "maker/model"}}
        result = self.convert(self.archive({0: Tensor(0)}, provenance=named), "--target", "7")
        self.assertEqual(result.returncode, 0, result.stderr)
        header, _ = self.written()
        self.assertEqual((header["jlens.source_model"], header["jlens.target_layer"]), ("maker/model", 7))

    def test_a_file_without_a_model_needs_one(self):
        self.refused(self.archive({0: Tensor(0)}), "--model")

    def test_a_file_that_names_other_code_is_refused(self):
        self.refused(self.archive({0: Tensor(0)}, more=Harmful()), "system", "--model", "m")

    def test_matrices_in_another_form_are_refused(self):
        self.refused(self.archive({0: Tensor(0, strides=(1, WIDTH))}), "layer 0", "--model", "m")
        self.refused(self.archive({0: Tensor(0, kind=torch.FloatStorage)}), "FloatStorage", "--model", "m")

    def test_something_else_is_refused(self):
        other = self.folder / "other.pt"
        other.write_bytes(b"damaged")
        self.refused(other, "zip")

    def test_an_existing_file_is_kept(self):
        self.output.write_bytes(b"existing")
        self.assertNotEqual(self.convert(self.archive({0: Tensor(0)}), "--model", "m").returncode, 0)
        self.assertEqual(self.output.read_bytes(), b"existing")

    @unittest.skipUnless(PUBLISHED.is_file(), "needs the published lens at target/fetched/jlens.pt")
    def test_the_published_lens(self):
        result = self.convert(PUBLISHED, "--model", "Qwen/Qwen3.5-0.8B")
        self.assertEqual(result.returncode, 0, result.stderr)
        header, matrices = self.written()
        self.assertEqual(header, {
            "general.architecture": "jlens", "general.name": "Jacobian lens of Qwen/Qwen3.5-0.8B",
            "jlens.source_model": "Qwen/Qwen3.5-0.8B", "jlens.source_sha256": PUBLISHED_SHA256,
            "jlens.target_layer": 23, "jlens.embedding_length": 1024, "jlens.n_prompts": 233,
        })
        with ZipFile(PUBLISHED) as archive:
            for layer in range(23):
                expected = archive.read(f"Qwen3.5-0.8B_jacobian_lens/data/{layer}")
                self.assertTrue(matrices[f"jlens.blk.{layer}.weight"] == expected, f"matrix of layer {layer}")


if __name__ == "__main__":
    unittest.main()
