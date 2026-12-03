"""Explicit live smoke run; never saves states or writes game memory.

Run from repository root: python -m tools.run_outbreak_env --help
"""
import argparse
import json

from src.environment.outbreak_env import OutbreakEnv
from src.environment.pcsx2_backend import Pcsx2Backend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--live", action="store_true", help="Allow reset-state loading and controller input")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--action", type=float, nargs='+', default=None,
                        metavar="VALUE", help="direction then Cross Square Circle Triangle L1 R1 L2 R2")
    args = parser.parse_args()
    if not args.live:
        parser.error("Live control requires explicit --live consent")
    if args.steps < 1:
        parser.error("--steps must be positive")
    with open(args.config, encoding="utf-8") as stream:
        config = json.load(stream)
    if config.get('schema') in ('outbreak.telemetry.v2','outbreak.telemetry.v3'):
        from src.environment.telemetry_backend import TelemetryBackend
        backend=TelemetryBackend(config)
    else:backend = Pcsx2Backend(config)
    try:
        env = OutbreakEnv(backend, **config.get("env", {}))
    except Exception:
        backend.close()
        raise
    try:
        action=args.action
        if action is None:action=[0]*(10 if config.get('action_mode')=='modern' else 9)
        from src.environment.actions import validate
        action=validate(action,config.get('action_mode','tank'))
        import numpy as np
        action=np.asarray(action,dtype=np.float32 if config.get('action_mode')=='modern' else np.int64)
        if not env.action_space.contains(action):
            parser.error("Invalid action")
        _, info = env.reset()
        print(json.dumps({"reset": info}))
        for step in range(args.steps):
            _, reward, terminated, truncated, info = env.step(action)
            print(json.dumps(dict(step=step, reward=reward, terminated=terminated,
                                  truncated=truncated, info=info)))
            if terminated or truncated:
                break
    finally:
        env.close()


if __name__ == "__main__":
    main()
