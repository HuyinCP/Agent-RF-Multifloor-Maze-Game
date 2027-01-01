"""Checkpoint discovery, experiment aliases and CPU loading."""

import logging
from pathlib import Path

from mfm.config.experiments import EXPERIMENTS
from mfm.paths import OUTPUTS, ROOT

logger = logging.getLogger(__name__)


def model_type_for(name):
    return "A2C" if "a2c" in name.lower() else "PPO"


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
    from stable_baselines3 import A2C, DQN, PPO

    from mfm.models.extractors import SmallDictExtractor, SmallDictExtractor64

    custom = {
        "SmallDictExtractor": SmallDictExtractor,
        "SmallDictExtractor64": SmallDictExtractor64,
    }
    loaders = {"PPO": PPO, "A2C": A2C, "DQN": DQN}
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
