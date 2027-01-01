"""Regression tests for 2024–2025 SOTA RL trainers (SPO, HL-Gauss, SimBaV2, GRU, PQN-BTR, D4-TTA)."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from mfm.dataset.storage import Dataset
from mfm.env import MazeEnv
from mfm.env.wrappers import (
    D4_SYMMETRIES,
    FrameStackDictWrapper,
    compute_action_mask,
    transform_batch_d4_torch,
    transform_mask_d4,
    transform_obs_d4,
)
from mfm.evaluation.benchmark import benchmark_dataset, resolve_checkpoint
from mfm.models.advanced_extractors import SimBaV2CoordExtractor, SpectralDRCExtractor
from mfm.models.checkpoints import load_model
from mfm.training import pqn_btr, sota_rl


class SOTARLTests(unittest.TestCase):
    def test_hl_gauss_and_simbav2_hypersphere(self):
        hl = sota_rl.HLGaussSupport(num_bins=51)
        targets = torch.tensor([-25.0, -5.0, 0.0, 12.5, 40.0])
        logits = torch.zeros((5, 51), requires_grad=True)
        loss = hl.loss(logits, targets)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

        env = FrameStackDictWrapper(MazeEnv(dataset="maze_v1", scenario_id="L07_S0022"), n_stack=4)
        obs, _ = env.reset()
        t_obs = {
            "visual": torch.from_numpy(obs["visual"]).unsqueeze(0),
            "vector": torch.from_numpy(obs["vector"]).unsqueeze(0),
        }
        sv2 = SimBaV2CoordExtractor(env.observation_space, features_dim=128)
        out = sv2(t_obs)
        self.assertEqual(out.shape, (1, 128))
        norms = sv2.embed.weight.data.norm(dim=-1)
        self.assertTrue(torch.allclose(norms, torch.ones_like(norms), atol=1e-4))

        sdrc = SpectralDRCExtractor(env.observation_space, features_dim=128)
        self.assertEqual(sdrc(t_obs).shape, (1, 128))
        env.close()

    def test_d4_torch_matches_numpy_on_framestack(self):
        env = FrameStackDictWrapper(MazeEnv(dataset="maze_v1", scenario_id="L07_S0022"), n_stack=4)
        obs, _ = env.reset()
        obs, _, _, _, _ = env.step(3)
        mask = compute_action_mask(env)

        vis_b = torch.from_numpy(np.stack([obs["visual"]] * 8))
        vec_b = torch.from_numpy(np.stack([obs["vector"]] * 8))
        acts_b = torch.full((8,), 3, dtype=torch.long)
        masks_b = torch.from_numpy(np.stack([mask] * 8))
        sym_ids = torch.arange(8, dtype=torch.long)

        t_vis, t_vec, t_acts, t_masks = transform_batch_d4_torch(vis_b, vec_b, acts_b, masks_b, sym_ids)
        for s in range(8):
            np_obs = transform_obs_d4(obs, s)
            np_mask = transform_mask_d4(mask, s)
            self.assertTrue(np.allclose(t_vis[s].numpy(), np_obs["visual"]))
            self.assertTrue(np.allclose(t_vec[s].numpy(), np_obs["vector"]))
            self.assertEqual(int(t_acts[s].item()), D4_SYMMETRIES[s][2][3])
            self.assertTrue(np.array_equal(t_masks[s].numpy(), np_mask))
        env.close()

    def test_sota_spo_simbav2_and_gru_roundtrip_with_d4_tta(self):
        dummy_val = {
            "overall": {"win_rate": 0.5, "mean_spl": 0.4, "mean_return_raw": 1.0, "outcomes": {"win": 1}},
            "per_level": {str(i): {"win_rate": 0.5} for i in range(1, 10)},
        }
        with (
            TemporaryDirectory() as tmp,
            patch.object(sota_rl, "OUTPUTS", Path(tmp)),
            patch.object(sota_rl, "benchmark_dataset", return_value=dummy_val),
        ):
            # 1) Feedforward SimBaV2 + SPO + HL-Gauss
            ckpt1 = sota_rl.train_sota_spo(
                "smoke_spo_sv2",
                extractor="simbav2_coord",
                dataset="maze_v1",
                seed=0,
                device="cpu",
                total_timesteps=64,
                eval_every=64,
                n_envs=2,
                n_steps=32,
                batch_size=32,
                n_epochs=1,
                frame_stack=2,
                max_train_per_level=2,
            )
            self.assertTrue(ckpt1.is_file())
            meta1 = resolve_checkpoint(str(ckpt1.parent))
            self.assertEqual(meta1["model_type"], "SOTA_SPO")
            model1 = load_model(meta1["model_type"], meta1["path"])
            res1 = benchmark_dataset(
                model1,
                dataset="maze_v1",
                split="test",
                levels=[1],
                frame_stack=meta1["frame_stack"],
                action_mask=True,
                d4_tta=True,
            )
            self.assertEqual(res1["overall"]["n_maps"], 10)

            # 2) Recurrent DRC-GRU + SPO + HL-Gauss + D4-TTA
            ckpt2 = sota_rl.train_sota_spo(
                "smoke_spo_gru",
                extractor="drc_plan",
                dataset="maze_v1",
                seed=0,
                device="cpu",
                total_timesteps=64,
                eval_every=64,
                n_envs=2,
                n_steps=32,
                batch_size=32,
                n_epochs=1,
                frame_stack=1,
                recurrent_gru=True,
                max_train_per_level=2,
            )
            self.assertTrue(ckpt2.is_file())
            meta2 = resolve_checkpoint(str(ckpt2.parent))
            self.assertTrue(meta2["recurrent"])
            model2 = load_model(meta2["model_type"], meta2["path"])
            res2 = benchmark_dataset(
                model2,
                dataset="maze_v1",
                split="test",
                levels=[1],
                frame_stack=1,
                action_mask=True,
                recurrent=True,
                d4_tta=True,
            )
            self.assertEqual(res2["overall"]["n_maps"], 10)

    def test_sota_pqn_btr_roundtrip_with_d4_tta(self):
        dummy_val = {
            "overall": {"win_rate": 0.5, "mean_spl": 0.4, "mean_return_raw": 1.0, "outcomes": {"win": 1}},
            "per_level": {str(i): {"win_rate": 0.5} for i in range(1, 10)},
        }
        with (
            TemporaryDirectory() as tmp,
            patch.object(pqn_btr, "OUTPUTS", Path(tmp)),
            patch.object(pqn_btr, "benchmark_dataset", return_value=dummy_val),
        ):
            ckpt = pqn_btr.train_pqn_btr(
                "smoke_pqn",
                extractor="spectral_drc",
                dataset="maze_v1",
                seed=0,
                device="cpu",
                total_timesteps=64,
                eval_every=64,
                n_envs=4,
                n_steps=16,
                batch_size=32,
                n_epochs=1,
                frame_stack=2,
                max_train_per_level=2,
            )
            self.assertTrue(ckpt.is_file())
            meta = resolve_checkpoint(str(ckpt.parent))
            self.assertEqual(meta["model_type"], "SOTA_PQN")
            model = load_model(meta["model_type"], meta["path"])
            res = benchmark_dataset(
                model,
                dataset="maze_v1",
                split="test",
                levels=[1],
                frame_stack=2,
                action_mask=True,
                d4_tta=True,
            )
            self.assertEqual(res["overall"]["n_maps"], 10)


if __name__ == "__main__":
    unittest.main()
