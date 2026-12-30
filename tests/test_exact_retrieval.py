"""Run from the project root with python3 tests/test_exact_retrieval.py."""
import math
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path


class ExactRetrievalTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.cache = Path(folder.name)
        (self.cache / "split.txt").write_text(
            "i_a validation\nv_b validation\ni_c test\nv_d train\n"
        )
        self.targets = [f"{seq}/{j}" for seq in ("i_a", "v_b") for j in range(2, 7)]
        # Reverse manifest order to catch any assumption about HPatches row positions.
        ids = [f"{seq}/{j}" for seq in ("v_d", "i_c", "v_b", "i_a") for j in range(6, 0, -1)]
        ids += ["mirflickr/im1.jpg", "mirflickr/im2.jpg"]
        (self.cache / "images.tsv").write_text("".join(
            f"{name}\tunused\t100\t100\t{i}\t1\n" for i, name in enumerate(ids)
        ))
        (self.cache / "local.f32").write_bytes(bytes(len(ids) * 132 * 4))
        (self.cache / "vocab.f32").write_bytes(bytes(3 * 128 * 4))
        for representation, dim in (("bovw", 3), ("dino", 384)):
            with (self.cache / f"{representation}.f32").open("wb") as stream:
                for name in ids:
                    row = [0.0] * dim
                    # DINO uses its last dimension to distinguish the two queries.
                    if representation == "dino" and name in ("v_b/1", "v_b/6"):
                        row[-1] = -1.0
                    elif name in self.targets:
                        row[1] = 1.0
                    else:
                        row[0] = 1.0
                    stream.write(struct.pack(f"<{dim}f", *row))

    def invoke(self, representation, *extra):
        return subprocess.run([
            "./build/verify", "run", "-cache", str(self.cache),
            "-split", str(self.cache / "split.txt"), "-set", "validation",
            "-repr", representation, "-exact", "-D", "1",
            "-out", str(self.cache / representation), *extra,
        ], capture_output=True, text=True)

    def test_top_c_and_ties(self):
        for representation in ("bovw", "dino"):
            result = self.invoke(representation, "-C", "10")
            self.assertEqual(result.returncode, 0, result.stderr)
            expected = []
            for query in ("i_a/1", "v_b/1"):
                best = "v_b/6" if representation == "dino" and query == "v_b/1" else "mirflickr/im1.jpg"
                for rank, target in enumerate([best] + self.targets[:9], 1):
                    expected.append(f"{query}\t{target}\t{rank}")
            output = self.cache / representation / "pairs.tsv"
            self.assertEqual(output.read_text().splitlines(), expected)

    def test_invalid_inputs(self):
        self.assertNotEqual(self.invoke("bovw", "-C", "9").returncode, 0)
        path = self.cache / "dino.f32"
        data = path.read_bytes()
        for broken in (data[:-4], struct.pack("<f", math.nan) + data[4:]):
            path.write_bytes(broken)
            self.assertNotEqual(self.invoke("dino").returncode, 0)
            self.assertFalse((self.cache / "dino/pairs.tsv").exists())


if __name__ == "__main__":
    unittest.main()
