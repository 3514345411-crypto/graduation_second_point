"""Run with python -m unittest -v test_indoor."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

import indoor as v


class IndoorTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        torch.set_num_threads(2)

    def test_causal_sampling(self):
        times = np.array([0, .48, .51, 1, 1.49, 1.51, 2.0])
        grid, ids = v.windows(times, 4, .5, .1)
        np.testing.assert_allclose(grid, [[.5, 1, 1.5, 2]])
        np.testing.assert_array_equal(ids, [[1, 3, 4, 6]])
        self.assertTrue((times[ids] <= grid).all())

    def test_gap_and_order(self):
        with self.assertRaises(ValueError):
            v.windows(np.array([0, 1., 1.5, 2]), 4, .5, .1)
        with self.assertRaises(ValueError):
            v.windows(np.array([0., .5, .5, 1]), 2, .5, .1)

    def test_heads_use_upstream(self):
        from seqNet import seqNet
        net = v.Visual(10, 6, 4, 3)
        self.assertIsInstance(net.global_head, seqNet)
        x = torch.randn(3, 4, 10)
        g, l = net(x)
        self.assertEqual(l.shape, (3, 4, 6))
        torch.testing.assert_close(g, F.normalize(net.global_head(x)))
        torch.testing.assert_close(l, F.normalize(net.local_head(x.flatten(0, 1))).view(3, 4, 6))
        (g[..., 0].sum() + l[..., 0].sum()).backward()
        for p in net.parameters():
            self.assertGreater(p.grad.abs().sum().item(), 0)

    def test_alignment(self):
        x = np.eye(3)[[0, 0, 1, 2]]
        y = np.eye(3)[[0, 1, 2, 2]]
        c = np.linalg.norm(x[:, None] - y[None], axis=-1)[None]
        self.assertAlmostEqual(v.align(c, 0)[0], np.linalg.norm(x-y, axis=1).mean())
        self.assertEqual(v.align(c, 1, penalty=0)[0], 0)
        self.assertGreater(v.align(c, 1)[0], 0)

    def test_candidate_ids_and_rank(self):
        local = np.eye(3)[:, None]
        db = np.eye(3)[[1, 2, 0]]
        orders = v.retrieve(db, local, db[2], local[0], 3, 0)
        self.assertEqual(orders["global"][0], 2)
        self.assertEqual(orders["diagonal"][0], 0)
        np.testing.assert_array_equal(orders["diagonal"], orders["dtw"])

    def test_disjoint_runs(self):
        with self.assertRaises(ValueError):
            v.require_separate(["r1", "r2"], ["r2"])
        v.require_separate(["r1"], ["r3"])

    def test_reject_invalid_timestamps(self):
        with self.assertRaises(ValueError):
            v.windows(np.array([0, 500, 1000, 1500, 2000.]), 4, .5, .1)

    def test_import_cache(self):
        from indoor_frames import import_cache
        t = np.arange(5)*.5
        rows = np.c_[t, t, t]
        desc = np.eye(5)
        data = import_cache(rows, desc)
        np.testing.assert_equal(data["desc"], desc)
        np.testing.assert_equal(data["xy"], rows[:, 1:])
        with self.assertRaises(ValueError):
            import_cache(rows, desc[:-1])

    def test_netvlad_residuals(self):
        from indoor_frames import pool
        x = F.normalize(torch.randn(2, 6, 9), dim=1)
        a = torch.randn(2, 4, 9).softmax(1)
        centers = torch.randn(4, 6)
        expected = ((x[:, None] - centers[None, :, :, None])*a[:, :, None]).sum(-1)
        expected = F.normalize(F.normalize(expected, dim=2).flatten(1))
        torch.testing.assert_close(pool(x, a, centers), expected)

    def test_video_and_timestamps(self):
        import cv2
        from indoor_frames import extract
        with TemporaryDirectory(dir=".") as folder:
            video = str(Path(folder)/"test.avi")
            writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"MJPG"), 4, (64, 48))
            for i in range(25):
                writer.write(np.full((48, 64, 3), 10*i, np.uint8))
            writer.release()
            table = np.arange(25)[:, None] * np.array([[.25, .25, 0.]])
            def mean_rgb(frames):
                return frames.mean(axis=(1, 2))
            data = extract(video, table, mean_rgb, 3, .5)
            np.testing.assert_allclose(data["t"], np.arange(13)*.5)
            np.testing.assert_allclose(data["desc"][:, 0], np.arange(13)*20, atol=2)
            with self.assertRaises(ValueError):
                extract(video, table[:-1], mean_rgb, 3, .5)

    def test_pipeline(self):
        with TemporaryDirectory(dir=".") as folder:
            root = Path(folder)
            for run in ("ref", "train", "query"):
                t = np.arange(32)*.5
                np.savez(root/(run+".npz"), run=run, t=t, xy=np.c_[t, t*0],
                         desc=np.eye(len(t), dtype="float32"))
            ref, train, query = [str(root/(r+".npz")) for r in ("ref", "train", "query")]
            ckpt = str(root/"head.pt")
            export = str(root/"result")
            v.main(["train", ref, train, "--out", ckpt, "--epochs", "1", "--dim", "8"])
            report = v.main(["eval", ckpt, ref, query, "--out", export, "--k", "5"])
            self.assertEqual(report["dtw"]["R@1"], 1.)
            with np.load(root/"result"/"query.npz") as z:
                self.assertEqual(z["vl"].shape, (24, 8, 8))
                self.assertEqual(z["v"].shape, (24, 8))
                np.testing.assert_allclose(z["xy"][:, 0], z["t"])
                np.testing.assert_allclose(z["t"], z["grid"][:, -1])
            with self.assertRaises(ValueError):
                v.main(["eval", ckpt, ref, train, "--out", export])


if __name__ == "__main__":
    unittest.main()
