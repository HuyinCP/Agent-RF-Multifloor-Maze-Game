"""Checkpoint discovery, experiment aliases and CPU loading."""

import json
import logging
from pathlib import Path

from mfm.config.experiments import EXPERIMENTS
from mfm.paths import OUTPUTS, ROOT

logger = logging.getLogger(__name__)

ALGORITHMS = {
    "ppo": "PPO",
    "a2c": "A2C",
    "dqn": "DQN",
    "maskable_ppo": "MaskablePPO",
    "recurrent_ppo": "RecurrentPPO",
    "sota_spo": "SOTA_SPO",
    "sota_pqn": "SOTA_PQN",
}


def read_run_summary(run_dir):
    summary = run_dir / "summary.json"
    return json.loads(summary.read_text(encoding="utf-8")) if summary.is_file() else {}


def resolve_checkpoint(spec):
    """Resolve a benchmark model alias, explicit file, or training run directory."""
    if spec == "random":
        return {"label": "random", "model_type": None, "path": None, "run_status": "baseline"}

    path = Path(spec)
    if not path.exists() and path.name == str(spec):
        alias = OUTPUTS / "checkpoints" / path / "best"
        if alias.is_dir():
            path = alias
    if path.is_dir():
        summary = read_run_summary(path)
        label = path.resolve().name if path.is_symlink() else path.name
        config = summary.get("config", {})
        algorithm = config.get("algorithm")
        model_type = ALGORITHMS.get(algorithm.lower(), algorithm.upper()) if algorithm else model_type_for(label)
        levels = summary.get("levels", [])
        mastered = max((row["level"] for row in levels if row.get("mastered")), default=0)
        final_pt = path / "final.pt"
        final_zip = path / "final.zip"
        if final_pt.is_file():
            checkpoint, tag = final_pt, "final"
        elif final_zip.is_file():
            checkpoint, tag = final_zip, "final"
        elif levels:
            level = mastered or max(row["level"] for row in levels)
            checkpoint = path / f"level_{level}" / "best.zip"
            tag = f"level_{level}_best" + ("_mastered" if mastered else "")
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Missing checkpoint {checkpoint}. This run may contain summaries only.")
        else:
            candidates = sorted((*path.glob("*.pt"), *path.glob("*.zip")))
            if not candidates:
                raise FileNotFoundError(f"No checkpoints found in {path}")
            checkpoint = candidates[-1]
            tag = checkpoint.stem
        return {
            "label": label,
            "model_type": model_type,
            "path": checkpoint,
            "run_status": summary.get("status", "unknown"),
            "checkpoint_tag": tag,
            "seed": config.get("seed"),
            "algorithm": algorithm,
            "frame_stack": int(summary.get("frame_stack", 1)),
            "action_mask": bool(summary.get("action_mask", model_type == "MaskablePPO")),
            "enemy_aware_shoot": bool(summary.get("enemy_aware_shoot", False)),
            "recurrent": bool(summary.get("recurrent", model_type == "RecurrentPPO")),
            "highest_mastered_level": mastered,
        }
    if path.is_file() and path.suffix in (".zip", ".pt"):
        if path.name in ("final.zip", "final.pt") and (path.parent / "summary.json").is_file():
            return {**resolve_checkpoint(path.parent), "path": path}
        return {
            "label": path.stem,
            "model_type": model_type_for(path.name),
            "path": path,
            "run_status": "checkpoint",
            "checkpoint_tag": path.stem,
        }
    raise FileNotFoundError(f"Cannot resolve model specification: {spec}")


def model_type_for(name):
    low = name.lower()
    if "sota_pqn" in low or "pqn" in low:
        return "SOTA_PQN"
    if "sota_spo" in low or "spo" in low or low.endswith(".pt"):
        return "SOTA_SPO"
    if "maskable" in low:
        return "MaskablePPO"
    if "recurrent" in low or "lstm" in low:
        return "RecurrentPPO"
    if "a2c" in low:
        return "A2C"
    return "PPO"


def experiment_paths(name):
    """Support the flat training output and archived per-experiment directories."""
    filename = f"{name}_final.zip"
    yield OUTPUTS / name / filename
    yield OUTPUTS / filename
    if name == "exp3_ppo_gamma095":
        # Historical archive used gamma096 for the directory only.
        yield OUTPUTS / "exp3_ppo_gamma096" / filename


def resolve_model(model_arg):
    """Resolve a demo model ID or explicit checkpoint path."""
    path = Path(model_arg)
    if path.suffix == ".zip":
        candidates = [ROOT / path, OUTPUTS / path.name]
        name = path.name
    else:
        name = model_arg.strip()
        candidates = experiment_paths(name)
    for candidate in candidates:
        if candidate.is_file():
            return candidate, model_type_for(name)
    raise FileNotFoundError(f"Không tìm thấy model: {model_arg}")


def list_available_models():
    if not OUTPUTS.is_dir():
        return []
    names = set(EXPERIMENTS)
    names.update(d.name for d in OUTPUTS.glob("exp*") if d.is_dir())
    return sorted(
        name for name in names if any(p.is_file() for p in experiment_paths(name))
    )


def load_model(model_type, path):
    """Import the RL stack only when a checkpoint is requested."""
    path = Path(path)
    if path.suffix == ".pt" or model_type in ("SOTA_SPO", "SOTA_PQN"):
        import torch

        payload = torch.load(path, map_location="cpu", weights_only=False)
        kind = payload.get("kind") or model_type
        if kind == "SOTA_PQN":
            from mfm.training.pqn_btr import load_sota_pqn_checkpoint

            return load_sota_pqn_checkpoint(path, device="cpu")
        from mfm.training.sota_rl import load_sota_spo_checkpoint

        return load_sota_spo_checkpoint(path, device="cpu")

    from stable_baselines3 import A2C, DQN, PPO

    from mfm.models.advanced_extractors import (
        CoordSpatialExtractor,
        DeepPlanningConvExtractor,
        RelationalSpatialExtractor,
        SimBaCoordExtractor,
        SimBaV2CoordExtractor,
        SpectralDRCExtractor,
    )
    from mfm.models.extractors import (
        SmallDictExtractor,
        SmallDictExtractor64,
        SpatialDictExtractor,
    )

    custom = {
        "SmallDictExtractor": SmallDictExtractor,
        "SmallDictExtractor64": SmallDictExtractor64,
        "SpatialDictExtractor": SpatialDictExtractor,
        "CoordSpatialExtractor": CoordSpatialExtractor,
        "RelationalSpatialExtractor": RelationalSpatialExtractor,
        "SimBaCoordExtractor": SimBaCoordExtractor,
        "SimBaV2CoordExtractor": SimBaV2CoordExtractor,
        "DeepPlanningConvExtractor": DeepPlanningConvExtractor,
        "SpectralDRCExtractor": SpectralDRCExtractor,
    }
    loaders = {"PPO": PPO, "A2C": A2C, "DQN": DQN}
    if model_type in ("RecurrentPPO", "MaskablePPO"):
        from sb3_contrib import MaskablePPO, RecurrentPPO

        loaders["RecurrentPPO"] = RecurrentPPO
        loaders["MaskablePPO"] = MaskablePPO
    if model_type not in loaders:
        raise ValueError(f"Unknown model type: {model_type}")
    return loaders[model_type].load(str(path), device="cpu", custom_objects=custom)


def load_experiment(exp_id):
    """Evaluation uses the final checkpoint written by the training command."""
    path = OUTPUTS / f"{exp_id}_final.zip"
    if not path.is_file():
        return None
    try:
        return load_model(model_type_for(exp_id), path)
    except Exception:
        logger.warning("Retrying %s with the legacy PPO loader", path, exc_info=True)
        return load_model("PPO", path)
