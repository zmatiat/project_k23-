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

    def invoke(self, representation, *extra, method="-exact", folder=None):
        return subprocess.run([
            "./build/verify", "run", "-cache", str(self.cache),
            "-split", str(self.cache / "split.txt"), "-set", "validation",
            "-repr", representation, method, "-D", "1",
            "-out", str(self.cache / (folder or representation)), *extra,
        ], capture_output=True, text=True)

    def check_metrics(self, folder, rows, exact):
        metrics = (self.cache / folder / "retrieval.tsv").read_text().splitlines()
        self.assertEqual(len(metrics), 2)
        for query, line in zip(("i_a/1", "v_b/1"), metrics):
            fields = line.split("\t")
            self.assertEqual(fields[0], query)
            targets = [r.split("\t")[1] for r in rows if r.startswith(query + "\t")]
            reference = {r.split("\t")[1] for r in exact if r.startswith(query + "\t")}
            ranks = [i for i, t in enumerate(targets, 1) if t.split("/")[0] == query.split("/")[0]]
            first_ten = [r for r in ranks if r <= 10]
            expected = [len(targets), len(ranks) / 5, len(reference.intersection(targets)) / len(reference), sum(r <= 5 for r in ranks) / 5, len(first_ten) / 5, sum(j / r for j, r in enumerate(first_ten, 1)) / 5]
            self.assertEqual(len(fields), 8)
            for value, actual in zip(expected, fields[1:7]):
                self.assertAlmostEqual(value, float(actual))
            self.assertGreaterEqual(float(fields[7]), 0)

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
            self.check_metrics(representation, expected, expected)

    def test_ann_methods(self):
        methods = {
            "-exact": [],
            "-lsh": ["-k", "2", "-L", "3", "-w", "0.1"],
            "-hypercube": ["-k", "3", "-w", "0.1", "-probes", "8", "-M", "11"],
            "-ivfflat": ["-kclusters", "2", "-nprobe", "2"],
            "-ivfpq": ["-kclusters", "2", "-nprobe", "2", "-m", "3", "-nbits", "2"],
        }
        for representation in ("bovw", "dino"):
            outputs = {}
            for method, flags in methods.items():
                with self.subTest(representation=representation, method=method):
                    folder = representation + method
                    result = self.invoke(representation, *flags, "-seed", "7",
                                         method=method, folder=folder)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    if method.startswith("-ivf"):
                        self.assertIn("IVF training images: 6", result.stdout)
                    rows = (self.cache / folder / "pairs.tsv").read_text().splitlines()
                    outputs[method] = rows
                    self.check_metrics(folder, rows, outputs["-exact"])
                    for query in ("i_a/1", "v_b/1"):
                        hits = [row.split("\t") for row in rows if row.startswith(query + "\t")]
                        targets = {hit[1] for hit in hits}
                        self.assertEqual(len(targets), len(hits))
                        self.assertTrue(targets.issubset(self.targets + ["mirflickr/im1.jpg"]))
                        self.assertEqual([int(h[2]) for h in hits], list(range(1, len(hits) + 1)))
                        if method != "-lsh":
                            self.assertEqual(len(hits), 11)
            # Probing every vertex or cluster must recover the exact ordering.
            self.assertEqual(outputs["-hypercube"], outputs["-exact"])
            self.assertEqual(outputs["-ivfflat"], outputs["-exact"])

    def test_empty_and_short_lists(self):
        # Train two distinct centers. Only the distractor shares the queries' center.
        path = self.cache / "bovw.f32"
        data = bytearray(path.read_bytes())
        struct.pack_into("<3f", data, 0, 0, 1, 0)
        exact = self.invoke("bovw", folder="reference")
        self.assertEqual(exact.returncode, 0, exact.stderr)
        reference = (self.cache / "reference/pairs.tsv").read_text().splitlines()
        for folder, count in (("short", 1), ("empty", 0)):
            if count == 0:
                # Move im1.jpg into the other cluster.
                struct.pack_into("<3f", data, len(data) - 24, 0, 1, 0)
            path.write_bytes(data)
            result = self.invoke("bovw", "-kclusters", "2", "-nprobe", "1",
                                 method="-ivfflat", folder=folder)
            self.assertEqual(result.returncode, 0, result.stderr)
            rows = (self.cache / folder / "pairs.tsv").read_text().splitlines()
            self.assertEqual(len(rows), 2 * count)
            self.check_metrics(folder, rows, reference)
            self.assertIn("Queries with fewer than C candidates: 2 / 2", result.stdout)

    def test_invalid_ann_parameters(self):
        # Six training images, eleven database images. Seven clusters or eight
        # PQ centroids would succeed if we accidentally trained on the database.
        for args in (
            "-lsh -k 2 -w 0.1",
            "-hypercube -k 2 -w 0.1 -M 10 -probes 0",
            "-ivfflat -kclusters 7 -nprobe 1",
            "-ivfflat -kclusters 2 -nprobe 3",
            "-ivfpq -kclusters 2 -nprobe 1 -m 2 -nbits 1",
            "-ivfpq -kclusters 2 -nprobe 1 -m 3 -nbits 3",
            "-exact -lsh",
        ):
            method, *flags = args.split()
            with self.subTest(args=args):
                result = self.invoke("bovw", *flags, method=method)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertFalse((self.cache / "bovw/pairs.tsv").exists())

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
