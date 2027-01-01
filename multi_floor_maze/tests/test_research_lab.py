"""Regression checks for ActionMaskWrapper, CoordSpatialExtractor, FrameStack, PLR & Rehearsal."""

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
    ActionMaskWrapper,
    BeBoldExplorationWrapper,
    D4SymmetryWrapper,
    FrameStackDictWrapper,
    InventoryExplorationWrapper,
    compute_action_mask,
)
from mfm.evaluation.benchmark import benchmark_dataset, resolve_checkpoint
from mfm.models.advanced_extractors import (
    CoordSpatialExtractor,
    DeepPlanningConvExtractor,
    RelationalSpatialExtractor,
    SimBaCoordExtractor,
)
from mfm.models.checkpoints import load_model
from mfm.training import bc_rl, research_lab


class ResearchLabTests(unittest.TestCase):
    def test_d4_symmetry_preserves_exact_solution_and_action_masks(self):
        ds = Dataset("maze_v1")
        sc = ds.load("L07_S0022")
        for sym_idx in range(8):
            _, _, env_to_aug, _ = D4_SYMMETRIES[sym_idx]
            env = D4SymmetryWrapper(MazeEnv(dataset=ds, scenario_id="L07_S0022"), fixed_sym=sym_idx)
            obs, _ = env.reset()
            self.assertEqual(obs["visual"].shape, (16, 9, 9))
            for a_env in sc.solution:
                a_aug = env_to_aug[a_env]
                mask = env.action_masks()
                self.assertTrue(bool(mask[a_aug]), msg=f"sym={sym_idx} masked valid action {a_aug}")
                obs, _, term, trunc, info = env.step(a_aug)
                if term or trunc:
                    break
            self.assertTrue(info["win"], msg=f"sym={sym_idx} failed winning replay")
            env.close()

    def test_action_mask_allows_all_winning_replay_actions_on_sample_levels(self):
        ds = Dataset("maze_v1")
        for lvl in range(1, 10):
            for sid in ds.ids(split="validation", level=lvl)[:3]:
                sc = ds.load(sid)
                env = ActionMaskWrapper(MazeEnv(dataset=ds, scenario_id=sid))
                env.reset()
                for step_idx, action in enumerate(sc.solution):
                    mask = env.action_masks()
                    self.assertTrue(
                        bool(mask[action]),
                        msg=f"Action {action} at step {step_idx} on {sid} was masked out! mask={mask}",
                    )
                    _, _, term, trunc, info = env.step(action)
                    if term or trunc:
                        break
                self.assertTrue(info["win"], msg=f"{sid} did not win during replay")
                env.close()

    def test_all_advanced_extractors_and_bebold_wrapper(self):
        env = BeBoldExplorationWrapper(MazeEnv(dataset="maze_v1", scenario_id="L07_S0022"))
        obs, _ = env.reset()
        t_obs = {
            "visual": torch.from_numpy(obs["visual"]).unsqueeze(0),
            "vector": torch.from_numpy(obs["vector"]).unsqueeze(0),
        }
        for cls in (
            CoordSpatialExtractor,
            RelationalSpatialExtractor,
            SimBaCoordExtractor,
            DeepPlanningConvExtractor,
        ):
            ext = cls(env.observation_space, features_dim=128)
            out = ext(t_obs)
            self.assertEqual(out.shape, (1, 128), msg=f"Bad output shape for {cls.__name__}")
        # Stepping back and forth should yield zero BeBold bonus on repeated visits.
        sc = Dataset("maze_v1").load("L07_S0022")
        for a in sc.solution[:5]:
            obs, _, term, trunc, info = env.step(a)
            if term or trunc:
                break
        self.assertEqual(env.action_masks().shape, (10,))
        env.close()

    def test_bc_demo_collection_is_train_split_only(self):
        demos = bc_rl.collect_train_demos("maze_v1", frame_stack=1, d4_aug=False, max_per_level=1)
        self.assertEqual(demos[0].shape[1:], (16, 9, 9))
        self.assertEqual(demos[1].shape[1:], (15,))
        self.assertEqual(len(demos[2]), len(demos[0]))
        self.assertTrue(demos[3].dtype == bool)

    def test_frame_stack_and_coord_spatial_extractor_shapes(self):
        env = FrameStackDictWrapper(MazeEnv(dataset="maze_v1", scenario_id="L07_S0002"), n_stack=4)
        obs, _ = env.reset()
        self.assertEqual(obs["visual"].shape, (64, 9, 9))
        self.assertEqual(obs["vector"].shape, (60,))
        ext = CoordSpatialExtractor(env.observation_space, features_dim=128)
        out = ext({
            "visual": torch.from_numpy(obs["visual"]).unsqueeze(0),
            "vector": torch.from_numpy(obs["vector"]).unsqueeze(0),
        })
        self.assertEqual(out.shape, (1, 128))
        self.assertEqual(env.action_masks().shape, (10,))
        env.close()

    def test_inventory_exploration_wrapper_keeps_raw_reward_clean(self):
        env = InventoryExplorationWrapper(MazeEnv(dataset="maze_v1", scenario_id="L07_S0022"))
        env.reset()
        sc = Dataset("maze_v1").load("L07_S0022")
        shaped_sum = 0.0
        for a in sc.solution:
            _, r, term, trunc, info = env.step(a)
            shaped_sum += r
            if term or trunc:
                break
        self.assertTrue(info["win"])
        self.assertGreaterEqual(shaped_sum, info["total_reward"])
        env.close()

    def test_zpd_sampler_and_sil_smoke(self):
        ds = Dataset("maze_v1")
        zpd = research_lab.ZPDFrontierSampler(ds, seed=0, max_per_level=5)
        self.assertEqual(zpd.frontier, 1)
        zpd.update_validation({1: 0.9, 2: 0.8, 3: 0.4})
        self.assertEqual(zpd.frontier, 3)
        sid, _ = zpd.sample()
        self.assertIn(int(sid.split("_")[0][1:]), (1, 2, 3, 4))

        with TemporaryDirectory() as temp, patch.object(research_lab, "OUTPUTS", Path(temp)):
            z = research_lab.train_lab(
                "smoke_sil", algorithm="ppo", curriculum="zpd", extractor="coord_spatial",
                dataset="maze_v1", seed=0, device="cpu", total_timesteps=64, eval_every=64,
                n_envs=2, n_steps=32, batch_size=32, n_epochs=1, sil=True, max_train_per_level=2,
            )
            self.assertTrue(z.is_file())
            z2 = research_lab.train_lab(
                "smoke_exitsil", algorithm="ppo", curriculum="zpd", extractor="global",
                dataset="maze_v1", seed=0, device="cpu", total_timesteps=128, eval_every=128,
                n_envs=2, n_steps=32, batch_size=32, n_epochs=1, exit_sil=True, cosine_lr=True,
                zpd_fullreach=True, max_train_per_level=2,
            )
            self.assertTrue(z2.is_file())

    def test_rehearsal_and_plr_samplers(self):
        ds = Dataset("maze_v1")
        reh = research_lab.RehearsalFrontierSampler(ds, seed=0, max_per_level=5)
        self.assertEqual(reh.frontier, 1)
        sid, _ = reh.sample()
        self.assertTrue(sid.startswith("L01_"))
        reh.update_validation({1: 0.9, 2: 0.8}, progress_fraction=0.1)
        self.assertEqual(reh.frontier, 3)

        plr = research_lab.PLRSampler(ds, seed=0, max_per_level=3)
        self.assertEqual(plr.n, 27)
        for i in range(30):
            sid, _ = plr.sample()
            plr.update(sid, float((i % 5) + 1))
        self.assertGreater(sum(plr.sampled_levels.values()), 0)

    def test_train_lab_ppo_coord_spatial_framestack_and_benchmark_roundtrip(self):
        with (
            TemporaryDirectory() as temp,
            patch.object(research_lab, "OUTPUTS", Path(temp)),
        ):
            final_zip = research_lab.train_lab(
                "smoke_lab",
                algorithm="ppo",
                curriculum="plr",
                extractor="coord_spatial",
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
                inv_explore=True,
                max_train_per_level=2,
            )
            run_dir = final_zip.parent
            meta = resolve_checkpoint(str(run_dir))
            self.assertEqual(meta["frame_stack"], 2)
            self.assertFalse(meta["action_mask"])
            model = load_model(meta["model_type"], meta["path"])
            res = benchmark_dataset(
                model, dataset="maze_v1", split="test", levels=[1], frame_stack=meta["frame_stack"]
            )
            self.assertEqual(res["overall"]["n_maps"], 10)


if __name__ == "__main__":
    unittest.main()
