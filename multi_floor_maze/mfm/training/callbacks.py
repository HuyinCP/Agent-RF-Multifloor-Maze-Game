"""Record raw episode outcomes alongside the returns seen by the optimizer."""

import json
from collections import Counter, deque

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from mfm.config.training import LOG_INTERVAL


def episode_metrics(info):
    return {
        "scenario_id": info["scenario_id"],
        "outcome": info["outcome"],
        "steps": info["steps"],
        "episode_return_raw": info["total_reward"],
        "visited_tiles": info["explored"],
        "keys_collected": info["keys_collected"],
        "doors_opened": info["doors_opened"],
        "floor_changes": info["floor_changes"],
    }


class LogCallback(BaseCallback):
    def __init__(self, log_interval=LOG_INTERVAL, verbose=0, *, stream=None, level=None):
        super().__init__(verbose)
        self.log_interval = log_interval
        self.stream = stream
        self.level = level
        self.recent = deque(maxlen=100)
        self.running = None
        self.next_log = None

    def _on_training_start(self):
        # Consecutive learn() calls on one level may split an episode.
        if self.running is None:
            self.running = np.zeros(self.training_env.num_envs)
            self.next_log = self.num_timesteps + self.log_interval

    def _on_step(self):
        self.running += self.locals["rewards"]
        for i, done in enumerate(self.locals["dones"]):
            if done:
                record = episode_metrics(self.locals["infos"][i])
                record.update(level=self.level, timestep=self.num_timesteps,
                              episode_return_normalized=float(self.running[i]))
                self.running[i] = 0
                self.recent.append(record)
                if self.stream is not None:
                    self.stream.write(json.dumps(record) + "\n")
        if self.num_timesteps >= self.next_log and self.recent:
            self.next_log = self.num_timesteps + self.log_interval
            outcomes = Counter(row["outcome"] for row in self.recent)
            raw = np.mean([row["episode_return_raw"] for row in self.recent])
            normalized = np.mean([row["episode_return_normalized"] for row in self.recent])
            print(f"  step={self.num_timesteps} raw={raw:.2f} normalized={normalized:.2f} "
                  f"outcomes={dict(outcomes)}")
        return True

    def _on_rollout_end(self):
        if self.stream is not None:
            self.stream.flush()
