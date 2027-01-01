"""Track per-episode rewards and wins across vector environments."""

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from mfm.config.training import LOG_INTERVAL


class LogCallback(BaseCallback):
    """Report the most recent 100 completed episodes."""

    def __init__(self, log_interval=LOG_INTERVAL, verbose=0):
        super().__init__(verbose)
        self.log_interval = log_interval
        self.ep_rewards = []
        self.ep_wins = []
        self._running_rewards = None

    def _on_training_start(self):
        self._running_rewards = np.zeros(self.training_env.num_envs)

    def _on_step(self):
        self._running_rewards += self.locals["rewards"]
        for i, done in enumerate(self.locals["dones"]):
            if done:
                self.ep_rewards.append(float(self._running_rewards[i]))
                self._running_rewards[i] = 0.0
                infos = self.locals.get("infos", [])
                if i < len(infos) and "win" in infos[i]:
                    self.ep_wins.append(1.0 if infos[i]["win"] else 0.0)
        if self.n_calls % self.log_interval == 0 and self.ep_rewards:
            recent_r = self.ep_rewards[-100:]
            recent_w = self.ep_wins[-100:]
            print(
                f"  step={self.num_timesteps:>8d} | mean_r={np.mean(recent_r):>7.2f} | win={np.mean(recent_w) if recent_w else 0:.2%}"
            )
        return True
