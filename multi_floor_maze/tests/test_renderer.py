"""Tests for the 2D pixel-art sprite bank, frame renderer, and low-FPS GIF writer."""

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from mfm.entities.enemies import SniperEnemy
from mfm.env import MazeEnv
from mfm.rendering.gifs import GIF_DURATION, save_gif
from mfm.rendering.renderer import BG_VOID, CELL, HUD_MIN_H, HUD_W, render_frame
from mfm.rendering.sprites import WALL_AUTOTILE_MAP, load_sprites


class RendererTests(unittest.TestCase):
    def test_sprite_bank_and_autotile_table(self):
        sp = load_sprites()
        self.assertEqual(len(WALL_AUTOTILE_MAP), 47)
        self.assertEqual(len(sp.walls), 47)
        self.assertEqual(sp.key.size, (CELL, CELL))
        self.assertEqual(len(sp.legend_icons), 12)

    def test_render_small_and_large_maps(self):
        for split, sid in (("train", "L01_S0000"), ("test", "L09_S0009")):
            env = MazeEnv(dataset="maze_v1", split=split, scenario_id=sid)
            try:
                env.reset(seed=0)
                h, w = env.floors[env.agent.floor].shape
                frame = render_frame(env, step_num=3, total_reward=1.5, model_name="M14 + D4-TTA")
                self.assertEqual(frame.size, (w * CELL + HUD_W, max(h * CELL, HUD_MIN_H)))
                if h * CELL < HUD_MIN_H:
                    self.assertEqual(frame.getpixel((4, HUD_MIN_H - 4)), BG_VOID)
            finally:
                env.close()

    def test_render_combat_states_and_gif_export(self):
        env = MazeEnv(dataset="maze_v1", split="test", scenario_id="L09_S0009")
        try:
            env.reset(seed=0)
            env.agent.keys = 1
            env.ballistics.fire(env.agent.x, env.agent.y, env.agent.floor, 1, 0, "agent", 0)
            for e in env.enemies:
                if isinstance(e, SniperEnemy):
                    e.floor = env.agent.floor
                    e.charging = True
                    e.charge = 2
                    e.laser_path = [(env.agent.x, env.agent.y)]
            f0 = render_frame(env, step_num=0, total_reward=0.0, model_name="TEST")
            env.agent.alive = False
            env.agent.hp = 0
            env.outcome = "death"
            f1 = render_frame(env, step_num=1, total_reward=-18.0, model_name="TEST")
            with tempfile.TemporaryDirectory() as tmp:
                gif_path = Path(tmp) / "out.gif"
                save_gif([f0, f1], gif_path, duration=GIF_DURATION, floors_seen=[2, 2])
                with Image.open(gif_path) as im:
                    self.assertEqual(im.n_frames, 2)
                    self.assertEqual(im.size, f0.size)
        finally:
            env.close()
