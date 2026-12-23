"""Log what `envs.surgery_env.SurgeryEnv` saw and did during the rollouts.

Per window of `window` timesteps:

  surgery/trigger_rate   trigger states per step
  surgery/forced_share   of trigger states, the share whose seed move was forced
  surgery/adoption       of UNFORCED trigger states, the share where the policy
                         chose the seed move itself -- the number that says
                         whether the forcing is being learned
  surgery/episodes_with_trigger, curved and straight separately
  episode/final_quality_{curved,straight}  mean Laplacian min shape quality of
                         the final state of episodes that ended all-quad
  episode/all_quad_{curved,straight}       share of episodes ending all-quad
"""

from collections import defaultdict

from stable_baselines3.common.callbacks import BaseCallback


class SurgeryStatsCallback(BaseCallback):
    def __init__(self, window=20000, verbose=0):
        super().__init__(verbose)
        self.window = window
        self._last_log = 0
        self._reset()

    def _reset(self):
        self.steps = 0
        self.triggers = 0
        self.forced = 0
        self.adopted = 0
        self.episodes = defaultdict(int)
        self.with_trigger = defaultdict(int)
        self.all_quad = defaultdict(int)
        self.quality = defaultdict(float)

    def _on_step(self):
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        for info, done in zip(infos, dones):
            self.steps += 1
            if info.get("surgery_trigger"):
                self.triggers += 1
                if info.get("surgery_forced"):
                    self.forced += 1
                elif info.get("surgery_adopted"):
                    self.adopted += 1
            if done and "curved" in info:
                kind = "curved" if info["curved"] else "straight"
                self.episodes[kind] += 1
                self.with_trigger[kind] += int(info.get("surgery_episode_triggers", 0) > 0)
                if "final_quality" in info:
                    self.all_quad[kind] += 1
                    self.quality[kind] += info["final_quality"]
        if self.num_timesteps - self._last_log < self.window or self.steps == 0:
            return True
        self._last_log = self.num_timesteps
        record = self.logger.record
        record("surgery/trigger_rate", self.triggers / self.steps)
        if self.triggers:
            record("surgery/forced_share", self.forced / self.triggers)
            unforced = self.triggers - self.forced
            if unforced:
                record("surgery/adoption", self.adopted / unforced)
        for kind, n in self.episodes.items():
            record(f"surgery/episodes_with_trigger_{kind}", self.with_trigger[kind] / n)
            record(f"episode/all_quad_{kind}", self.all_quad[kind] / n)
            if self.all_quad[kind]:
                record(f"episode/final_quality_{kind}", self.quality[kind] / self.all_quad[kind])
        self._reset()
        return True
