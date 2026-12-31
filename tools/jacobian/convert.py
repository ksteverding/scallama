#!/usr/bin/env python3
"""Convert a published Jacobian lens (a PyTorch archive with one F16 matrix per layer) to GGUF v3."""

import argparse
from collections import OrderedDict, namedtuple
import hashlib
import io
from pathlib import Path
import pickle
from struct import pack
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile

Storage = namedtuple("Storage", "key count")
Matrix = namedtuple("Matrix", "storage offset shape strides")
F16 = "F16"
MOST_DESCRIPTORS = 1 << 20  # the published files describe their matrices in 2 to 5 KB


class Descriptors(pickle.Unpickler):
    """What an archive says about its matrices. A pickle can call whatever it can name, so it can name only
    what a lens needs, and that stands for plain values here. No code of the file or of PyTorch runs."""

    KNOWN = {
        ("collections", "OrderedDict"): OrderedDict,
        ("torch", "HalfStorage"): F16,
        ("torch._utils", "_rebuild_tensor_v2"):
            lambda storage, offset, shape, strides, *_: Matrix(storage, offset, shape, strides),
    }

    def find_class(self, module, name):
        if (module, name) not in self.KNOWN:
            raise ValueError(f"the file names {module}.{name}, which a lens of F16 matrices does not need")
        return self.KNOWN[module, name]

    def persistent_load(self, pid):
        kind, precision, key, _, count = pid
        if (kind, precision) != ("storage", F16):
            raise ValueError("the matrices are not stored as F16")
        return Storage(key, count)


def read(archive):
    """The folder in the archive, the width, the number of prompts, the model if named, and the matrices by layer."""
    pickled = [name for name in archive.namelist() if name.endswith("/data.pkl")]
    if len(pickled) != 1 or archive.getinfo(pickled[0]).file_size > MOST_DESCRIPTORS:
        raise ValueError("this is not a published lens: it has no short data.pkl")
    folder = pickled[0].removesuffix("/data.pkl")
    if archive.read(f"{folder}/byteorder") != b"little":
        raise ValueError("the matrices are not little-endian")
    lens = Descriptors(io.BytesIO(archive.read(pickled[0]))).load()
    width, layers = lens["d_model"], dict(sorted(lens["J"].items()))
    for layer, matrix in layers.items():
        whole = Matrix(Storage(matrix.storage.key, width * width), 0, (width, width), (width, 1))
        if matrix != whole or archive.getinfo(f"{folder}/data/{matrix.storage.key}").file_size != width * width * 2:
            raise ValueError(f"the matrix of layer {layer} is not {width} x {width} values row after row")
    model = lens.get("provenance", {}).get("source_config", {}).get("hf_model_name")
    return folder, width, lens["n_prompts"], model, layers


def string(value):
    data = value.encode("utf-8")
    return pack("<Q", len(data)) + data


def header(fields, width, layers):
    data = bytearray(pack("<4sIQQ", b"GGUF", 3, len(layers), len(fields)))
    for key, value in fields.items():
        data += string(key)
        data += pack("<I", 8) + string(value) if isinstance(value, str) else pack("<II", 4, value)
    for place, layer in enumerate(layers):
        data += string(f"jlens.blk.{layer}.weight") + pack("<IQQIQ", 2, width, width, 1, place * width * width * 2)
    data += bytes(-len(data) % 32)
    return data


def convert(source, destination, model=None, target=None):
    with source.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    with ZipFile(source) as archive:
        folder, width, prompts, named, layers = read(archive)
        if width * width * 2 % 32 != 0:
            raise ValueError(f"with a width of {width} the matrices would not begin at multiples of 32 bytes, as GGUF asks")
        if not (model or named):
            raise ValueError("the file does not name its model: say it with --model")
        # A lens leads to the state after the last layer, and has a matrix for each layer before it.
        fields = {
            "general.architecture": "jlens",
            "general.name": f"Jacobian lens of {model or named}",
            "jlens.source_model": model or named,
            "jlens.source_sha256": digest,
            "jlens.target_layer": max(layers) + 1 if target is None else target,
            "jlens.embedding_length": width,
            "jlens.n_prompts": prompts,
        }
        # Publish only a complete file. The link fails if the path already exists.
        out = NamedTemporaryFile(dir=destination.parent, delete=False)
        try:
            with out:
                out.write(header(fields, width, layers))
                for matrix in layers.values():
                    out.write(archive.read(f"{folder}/data/{matrix.storage.key}"))
            destination.hardlink_to(out.name)
        finally:
            Path(out.name).unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="the published .pt file")
    parser.add_argument("destination", type=Path, help="new GGUF file")
    parser.add_argument("--model", help="the model the lens was made for, where the file does not name it")
    parser.add_argument("--target", type=int, help="the layer the matrices lead to (default: the one after the last matrix)")
    args = parser.parse_args()
    try:
        convert(args.source, args.destination, args.model, args.target)
    except (OSError, ValueError, KeyError, BadZipFile, pickle.UnpicklingError) as error:
        parser.error(f"{args.source}: {error}")


if __name__ == "__main__":
    main()
