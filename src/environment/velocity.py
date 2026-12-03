from collections import deque
import math

class VelocityEstimator:
    def __init__(self, window_frames: int = 4):
        self.samples = deque(maxlen=window_frames + 1)

    def reset(self) -> None:
        self.samples.clear()

    def update(
        self,
        tick: int,
        vertical: float,
        horizontal: float,
    ) -> tuple[float, float, float]:
        self.samples.append((tick, vertical, horizontal))

        if len(self.samples) < 2:
            return 0.0, 0.0, 0.0

        old_tick, old_v, old_h = self.samples[0]
        new_tick, new_v, new_h = self.samples[-1]

        dt = new_tick - old_tick
        if dt <= 0:
            return 0.0, 0.0, 0.0

        velocity_v = (new_v - old_v) / dt
        velocity_h = (new_h - old_h) / dt
        speed = math.hypot(velocity_v, velocity_h)

        return velocity_v, velocity_h, speed