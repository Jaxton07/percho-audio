"""Conversion and runtime checks. The optional real model stays outside git."""

import io
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts.speech import prepare_xasr_rust as export


class RustPack(unittest.TestCase):
    def test_int4_groups_signed_scale_nibble_order_and_zero(self):
        levels = np.tile(np.arange(-8, 8, dtype=np.int8), 4)
        matrix = np.stack([levels * 12, levels * -9, levels * 0])
        packed, scales = export.grouped_i4(matrix, np.float32(1 / 8))
        self.assertEqual(packed.shape, (3, 32))
        self.assertEqual(scales.dtype, np.dtype("<f2"))
        self.assertEqual(packed[0, :2].tolist(), [0x10, 0x32])
        low_high = np.stack([packed & 15, packed >> 4], axis=-1)
        q = low_high.reshape(matrix.shape).astype(np.int8) - 8
        np.testing.assert_array_equal(q * scales[:, None], matrix / 8)

    def test_mixed_pack_keeps_outer_stacks_and_quantizes_embedding_per_row(self):
        self.assertFalse(export.use_i4("encoder.encoders.0.layers.0.weight", 192))
        self.assertFalse(export.use_i4("encoder.encoders.5.encoder.weight", 256))
        self.assertFalse(export.use_i4("encoder.encoders.2.encoder.weight", 48))
        self.assertFalse(export.use_i4("joiner.output_linear.weight", 512))
        matrix = np.zeros((2, 64), np.int8)
        embed = np.zeros((3, 16), np.float32)
        embed[:, 0] = [127, -254, 0]
        stream = io.BytesIO()
        key = "encoder.encoders.1.encoder.weight"
        export.write_pack(
            stream,
            {},
            {
                "decoder.embedding.weight": (embed, None),
                key: (matrix, np.float32(0.125)),
            },
            [],
            mixed=True,
        )
        blob = stream.getvalue()
        self.assertTrue(blob.startswith(b"PXA2"))
        off = blob.index(b"decoder.embedding.weight") + len("decoder.embedding.weight")
        self.assertEqual(
            struct.unpack_from("<BBIIBIB", blob, off), (1, 2, 3, 16, 8, 16, 0)
        )
        off = (off + 16 + 3) & ~3
        self.assertEqual(
            struct.unpack_from("<b15xb15xb15x3f", blob, off), (127, -127, 0, 1, 2, 1)
        )
        off = blob.index(key.encode()) + len(key)
        self.assertEqual(
            struct.unpack_from("<BBIIBIB", blob, off), (1, 2, 2, 64, 4, 64, 1)
        )
        off = (off + 16 + 3) & ~3
        self.assertEqual(blob[off:], bytes([0x88]) * 64 + bytes(8))

    def test_preserves_transposed_int8_codes_and_f32_scale(self):
        matrix = np.arange(-16, 16, dtype=np.int8).reshape(16, 2)
        packed = io.BytesIO()
        export.write_pack(
            packed, {}, {"w": (matrix.T, np.float32(0.0625))}, ["中", " test"]
        )
        packed.seek(0)

        def unpack(fmt):
            return struct.unpack("<" + fmt, packed.read(struct.calcsize("<" + fmt)))

        def string():
            return packed.read(unpack("H")[0]).decode()

        self.assertEqual(packed.read(4), b"PXA1")
        self.assertEqual(unpack("II"), (0, 1))
        self.assertEqual([string(), string()], ["lang.0", "zh-en"])
        self.assertEqual(unpack("I"), (1,))
        self.assertEqual(string(), "w")
        self.assertEqual(unpack("BBIIBIB"), (1, 2, 2, 16, 8, 16, 0))
        packed.read(-packed.tell() % 4)
        self.assertEqual(packed.read(32), matrix.T.tobytes())
        self.assertEqual(unpack("ffI"), (0.0625, 0.0625, 2))
        self.assertEqual([string(), string()], ["中", " test"])
        self.assertFalse(packed.read())

    def test_refuses_wrong_source_and_existing_target(self):
        with tempfile.TemporaryDirectory() as root:
            src = Path(root)
            (src / export.ENCODER).write_bytes(b"wrong version")
            target = src / "pack"
            with self.assertRaises(ValueError):
                export.prepare(src, target)
            self.assertFalse(target.exists())
            target.mkdir()
            with self.assertRaises(FileExistsError):
                export.prepare(src, target)

    def test_failure_leaves_no_partial_pack(self):
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(export, "verify"),
            patch.object(
                export, "parameters", return_value=({}, {"bad": (np.ones(3), None)}, [])
            ),
        ):
            with self.assertRaises(ValueError):
                export.prepare(Path(root), Path(root) / "out")
            self.assertEqual(list(Path(root).iterdir()), [])
