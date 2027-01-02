"""Record real observations and activations used by the architecture figures.

Every method plays the README Level 9 map with its ``best`` checkpoint and the
benchmark rollout loop. The encoder input of each decision is captured, then the
intermediate tensors drawn in the figures are recomputed from that input.

Run from ``multi_floor_maze`` with ``python -m mfm.evaluation.arch_samples``.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from mfm.env.maze_env import MazeEnv
from mfm.evaluation.benchmark import _wrap_eval_env, rollout_episode
from mfm.models.advanced_extractors import _l2_norm
from mfm.models.checkpoints import load_model, resolve_checkpoint
from mfm.paths import OUTPUTS
from mfm.rendering.renderer import CELL, render_frame

SCENARIO = "L09_S0009"
SAMPLES = OUTPUTS / "figure_samples" / "arch_samples.npz"
METHODS = ("m1", "m4", "m5", "m8", "m14", "m15", "m16", "m17")
CROP_PX = 24  # pixels per cell in stored local views


def _encoder(model):
    net = getattr(model, "net", None)
    if net is not None:
        return getattr(net, "pi_encoder", None) or net.encoder
    policy = model.policy
    return getattr(policy, "pi_features_extractor", None) or policy.features_extractor


def _crop_local(frame: Image.Image, base, radius: int = 4) -> np.ndarray:
    """Cut the agent's 9x9 window out of the rendered floor, padding with wall colour."""
    g = base.floors[base.agent.floor]
    h, w = g.shape
    size = (2 * radius + 1) * CELL
    canvas = Image.new("RGB", (size, size), (70, 80, 96))
    x0, y0 = (base.agent.x - radius) * CELL, (base.agent.y - radius) * CELL
    box = (max(0, x0), max(0, y0), min(w * CELL, x0 + size), min(h * CELL, y0 + size))
    canvas.paste(frame.crop(box), (box[0] - x0, box[1] - y0))
    side = (2 * radius + 1) * CROP_PX
    return np.asarray(canvas.resize((side, side), Image.Resampling.LANCZOS))


def play(method: str) -> dict:
    meta = resolve_checkpoint(method)
    model = load_model(meta["model_type"], meta["path"])
    env = _wrap_eval_env(
        MazeEnv(dataset="maze_v1", split="test", scenario_id=SCENARIO),
        frame_stack=meta.get("frame_stack", 1),
        action_mask=meta.get("action_mask", False),
        enemy_aware_shoot=meta.get("enemy_aware_shoot", False),
    )
    inputs, states, crops, floors, positions = [], [], [], [], []

    def grab(_module, args):
        obs = args[0]
        inputs.append({k: v.detach().cpu().clone() for k, v in obs.items()})

    hook = _encoder(model).register_forward_pre_hook(grab)
    predict = model.predict

    def recording_predict(*args, **kwargs):
        action, state = predict(*args, **kwargs)
        if state is not None:
            first = state[0]
            states.append(np.asarray(first.detach().cpu() if torch.is_tensor(first) else first).ravel())
        return action, state

    model.predict = recording_predict

    def on_frame(base, total, terminal):
        frame = render_frame(base, base.agent.steps, total, method.upper())
        positions.append((base.agent.x, base.agent.y, base.agent.floor))
        crops.append(_crop_local(frame, base))
        g = base.floors[base.agent.floor]
        floors.append(np.asarray(frame.crop((0, 0, g.shape[1] * CELL, g.shape[0] * CELL))))

    try:
        episode = rollout_episode(
            model, env, seed=0, rng=np.random.default_rng(0),
            action_mask=meta.get("action_mask", False),
            enemy_aware_shoot=meta.get("enemy_aware_shoot", False),
            recurrent=meta.get("recurrent", False), on_frame=on_frame,
        )
    finally:
        hook.remove()
        env.close()
    vis = torch.cat([x["visual"] for x in inputs])
    vec = torch.cat([x["vector"] for x in inputs])
    steps = len(vis)
    out = {
        "visual": vis.numpy(), "vector": vec.numpy(), "outcome": episode["outcome"],
        "crops": np.stack(crops[:steps]), "positions": np.asarray(positions[:steps]),
    }
    if method == "m14":
        out["floors"] = np.stack(floors[:steps])
    if states:
        out["memory"] = np.stack(states[:steps])
    with torch.no_grad():
        out.update(_probe(method, model, _encoder(model), {"visual": vis, "vector": vec}))
    return out


def _coords(enc, vis):
    return enc.coord_grid.expand(vis.shape[0], -1, -1, -1).to(vis.dtype)


def _drc_ticks(enc, obs):
    vis = obs["visual"]
    x0 = enc.in_proj(torch.cat([vis, _coords(enc, vis)], 1))
    state, ticks = x0, [x0]
    for _ in range(enc.n_ticks):
        inp = torch.cat([state, x0], 1)
        state = state + torch.sigmoid(enc.gate(inp)) * enc.plan_cell(inp)
        ticks.append(state)
    return torch.stack(ticks, 1)  # (T, ticks, C, H, W)


def _probe(method, model, enc, obs):
    vis = obs["visual"]
    if method == "m1":
        stem = enc.stem(torch.cat([vis, _coords(enc, vis)], 1))
        return {
            "stem": stem.numpy(),
            "spatial": enc.spatial_head[:3](stem).numpy(),
            "center": stem[:, :, 3:6, 3:6].numpy(),
            "maxpool": stem.amax((2, 3)).numpy(),
            "probs": model.policy.get_distribution(obs).distribution.probs.numpy(),
        }
    if method == "m4":
        x = enc.conv(torch.cat([vis, _coords(enc, vis)], 1)).flatten(2).transpose(1, 2)
        x = torch.cat([enc.vec_token(obs["vector"]).unsqueeze(1), x], 1)
        maps = []
        for layer in enc.transformer.layers:
            xn = layer.norm1(x)
            _, w = layer.self_attn(xn, xn, xn, need_weights=True, average_attn_weights=False)
            maps.append(w[:, :, 0, 1:].reshape(len(vis), -1, 9, 9))
            x = layer(x)
        return {
            "attention": torch.stack(maps, 1).numpy(),  # (T, layers, heads, 9, 9)
            "probs": model.policy.get_distribution(obs).distribution.probs.numpy(),
        }
    if method == "m5":
        z = enc.base(obs)
        norms = [z.norm(dim=-1)]
        for blk in enc.simba[:2]:
            z = blk(z)
            norms.append(z.norm(dim=-1))
        return {"norms": torch.stack(norms, 1).numpy(), "latent": z.numpy()}
    if method == "m15":
        z = enc.base(obs)
        norms = [z.norm(dim=-1)]
        h = _l2_norm(enc.embed(z))
        for blk in enc.blocks:
            h = blk(h)
            norms.append(h.norm(dim=-1))
        return {"norms": torch.stack(norms, 1).numpy(), "latent": h.numpy()}
    if method == "m16":
        logits, q = model.net(obs)
        return {"q_probs": F.softmax(logits, -1).numpy(), "q_values": q.numpy(), "ticks": _tick_norms(enc, obs)}
    if method in ("m14", "m17"):
        net = model.net
        out = {"ticks": _tick_norms(enc, obs)}
        if not net.recurrent_gru:
            policy_logits, value_logits, _ = net.forward_step(obs)
            out["value_probs"] = F.softmax(value_logits, -1).numpy()
            out["value_support"] = net.hl_gauss.centers.numpy()
            out["policy_logits"] = policy_logits.numpy()
        return out
    return {}


def _tick_norms(enc, obs):
    """Per-cell L2 norm of the planning state after every tick, (T, ticks, 9, 9)."""
    return torch.relu(_drc_ticks(enc, obs)).norm(dim=2).numpy()


def _floor_image(base) -> np.ndarray:
    g = base.floors[base.agent.floor]
    frame = render_frame(base, base.agent.steps, 0.0, "")
    return np.asarray(frame.crop((0, 0, g.shape[1] * CELL, g.shape[0] * CELL)))


def demo_and_maps(n_maps: int = 16) -> dict:
    """Replay one train-split solution (the BC demonstrations) and render train maps."""
    from mfm.dataset.storage import Dataset

    ds = Dataset("maze_v1")
    ids = ds.ids(split="train")
    by_level = {}
    for sid in ids:
        by_level.setdefault(int(sid[1:3]), []).append(sid)
    demo_id = by_level[9][0]
    env = MazeEnv(dataset=ds, scenario_id=demo_id)
    env.reset()
    start_floor = env.agent.floor
    frames, path = [_floor_image(env)], [(env.agent.x, env.agent.y, env.agent.floor)]
    for action in ds.load(demo_id).solution:
        env.step(int(action))
        path.append((env.agent.x, env.agent.y, env.agent.floor))
    env.close()
    maps, levels = [], []
    picks = [by_level[lv][k] for k in range(2) for lv in range(1, 10)][:n_maps]
    for sid in picks:
        env = MazeEnv(dataset=ds, scenario_id=sid)
        env.reset()
        img = Image.fromarray(_floor_image(env)).resize((156, 156), Image.Resampling.LANCZOS)
        maps.append(np.asarray(img))
        levels.append(int(sid[1:3]))
        env.close()
    return {
        "demo/floor": frames[0], "demo/path": np.asarray(path), "demo/start_floor": start_floor,
        "train/maps": np.stack(maps), "train/levels": np.asarray(levels),
    }


def collect(methods=METHODS, path=SAMPLES):
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = demo_and_maps()
    for method in methods:
        result = play(method)
        print(f"{method}: {result['outcome']} in {len(result['visual'])} decisions")
        for key, value in result.items():
            arrays[f"{method}/{key}"] = np.asarray(value)
    np.savez_compressed(path, **arrays)
    return path


def load(path=SAMPLES):
    if not path.is_file():
        collect(path=path)
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


if __name__ == "__main__":
    print(collect())
