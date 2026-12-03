"""Windows PINE reads/save-state loading plus explicit virtual-pad input.

No memory write or save-state overwrite command is exposed. PINE's load reply
is only a queued-request acknowledgement, so reset checks configured anchors.
"""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import socket
import struct
import time

import numpy as np

from src.environment.outbreak_env import Snapshot
from tools.enemy_lifecycle import body_removal_state


@dataclass(frozen=True)
class Field:
    name: str
    address: int
    kind: str


FORMATS = {"u8": (0, "B"), "u16": (1, "H"), "i16": (1, "h"),
           "u32": (2, "I"), "f32": (2, "f")}


class PineClient:
    def __init__(self, port=28011, timeout=3.0):
        self.socket = socket.create_connection(("127.0.0.1", port), timeout=timeout)
        self.socket.settimeout(timeout)

    def _receive(self, size):
        result = bytearray()
        while len(result) < size:
            chunk = self.socket.recv(size - len(result))
            if not chunk:
                raise ConnectionError("PCSX2 disconnected")
            result.extend(chunk)
        return bytes(result)

    def _request(self, payload):
        self.socket.sendall(struct.pack("<I", len(payload) + 4) + payload)
        size = struct.unpack("<I", self._receive(4))[0]
        if not 5 <= size <= 450000:
            raise RuntimeError("Invalid PINE packet size")
        response = self._receive(size - 4)
        if response[0] != 0:
            raise RuntimeError("PINE rejected request; check game and PINE settings")
        return response[1:]

    def game_id(self):
        response = self._request(bytes([12]))
        if len(response) < 4:
            raise RuntimeError("Malformed PINE game ID")
        size = struct.unpack_from("<I", response)[0]
        if size + 4 != len(response):
            raise RuntimeError("Malformed PINE game ID length")
        return response[4:].rstrip(b"\0").decode("ascii")

    def read(self, fields):
        payload = bytearray([15])
        for field in fields:
            op, fmt = FORMATS[field.kind]
            if not 0 <= field.address <= 0x02000000 - struct.calcsize(fmt):
                raise ValueError("Field outside EE RAM")
            payload.extend(struct.pack("<BI", op, field.address))
        response = self._request(payload)
        expected = 4 + sum(struct.calcsize(FORMATS[f.kind][1]) for f in fields)
        if len(response) != expected:
            raise RuntimeError("Malformed PINE memory response")
        status = struct.unpack_from("<I", response)[0]
        if status != 0:
            raise RuntimeError("PCSX2 must be running (not paused or shut down)")
        values = {}
        offset = 4
        for field in fields:
            fmt = FORMATS[field.kind][1]
            values[field.name] = struct.unpack_from("<" + fmt, response, offset)[0]
            offset += struct.calcsize(fmt)
        return values

    def load_slot(self, slot):
        if not isinstance(slot, int) or isinstance(slot, bool) or not 1 <= slot <= 10:
            raise ValueError("Set an explicit save-state slot 1..10")
        if self._request(bytes([10, slot])):
            raise RuntimeError("Unexpected load-state response")

    def close(self):
        self.socket.close()


class XboxController:
    def __init__(self):
        import vgamepad as vg
        from src.environment.virtual_controller import attach_virtual_pad
        self.vg = vg
        self.pad = attach_virtual_pad(vg.VX360Gamepad)
        try:
            from src.environment.virtual_controller import ensure_neutral
            self.user_index=ensure_neutral(self.pad)
        except BaseException:
            self.close()
            raise

    def release(self):
        if self.pad is not None:
            self.pad.reset()
            self.pad.update()

    def apply(self, action):
        self.pad.reset()
        names = [None, "DPAD_UP", "DPAD_DOWN", "DPAD_LEFT", "DPAD_RIGHT"]
        if action[0]:
            self.pad.press_button(button=getattr(self.vg.XUSB_BUTTON, "XUSB_GAMEPAD_" + names[action[0]]))
        names = ["A", "X", "B", "Y", "LEFT_SHOULDER", "RIGHT_SHOULDER"]
        for bit, name in zip(action[1:7], names):
            if bit:
                self.pad.press_button(button=getattr(self.vg.XUSB_BUTTON, "XUSB_GAMEPAD_" + name))
        self.pad.left_trigger(value=255 if action[7] else 0)
        self.pad.right_trigger(value=255 if action[8] else 0)
        self.pad.update()

    def close(self):
        self.release()
        self.pad = None


def condition_field(name, condition):
    address = condition["address"]
    return Field(name, int(address, 0) if isinstance(address, str) else address, condition["type"])


def matches(value, condition):
    if condition.get("mask") is not None:
        mask = condition["mask"]
        value = int(value) & (int(mask, 0) if isinstance(mask, str) else mask)
    return value == condition["equals"]


def verify_state_hash(reset):
    if not reset.get('state_sha256'):return
    digest=hashlib.sha256()
    with Path(reset['state_file']).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):digest.update(chunk)
    if digest.hexdigest()!=reset['state_sha256']:raise ValueError('Reset save changed since anchors were prepared')


class Pcsx2Backend:
    def __init__(self, config, *, client=None, controller=None):
        self.config = config
        reset = config["reset"]
        if (not isinstance(reset.get("slot"), int) or isinstance(reset["slot"], bool)
                or not 1 <= reset["slot"] <= 10):
            raise ValueError("Configure reset.slot before live use")
        if not reset.get("state_file") or not Path(reset["state_file"]).is_file():
            raise ValueError("Configure reset.state_file to the existing file for that slot")
        if not reset.get("expected"):
            raise ValueError("Configure reset.expected memory anchors to verify state loading")
        verify_state_hash(reset)
        timing = [reset.get("settle_seconds", 0.2), reset.get("timeout_seconds", 10.0)]
        if not np.isfinite(timing).all() or timing[0] < 0 or timing[1] <= 0:
            raise ValueError("Invalid reset timing")
        for spec in reset["expected"].values():
            if (not np.isfinite([spec["value"], spec.get("tolerance", 0)]).all()
                    or spec.get("tolerance", 0) < 0):
                raise ValueError("Reset anchors need finite values and nonnegative tolerances")
        score_mode=config.get('env',{}).get('reward_mode','game_score')=='game_score'
        from src.environment.episode_signals import profile_verified
        if not config.get("results_ready") and not profile_verified(config,'results') and score_mode:
            raise ValueError("Configure a verified results_ready condition before using score reward")
        self.fields = [Field("tick_start", 0x830D08, "f32"),
                       Field("position_a", 0x4C5E48, "f32"), Field("position_b", 0x4C5E50, "f32"),
                       Field("rotation", 0x4C5EA0, "f32"), Field("health", 0x4C6350, "u16"),
                       Field("virus", 0x4C69D4, "u32")]
        self.groups = {"player": ["position_a", "position_b", "rotation", "health", "virus"]}
        for i in range(4):
            self.fields.append(Field(f"status_{i}", 0x4C69C8 + i, "u8"))
            self.groups["player"].append(f"status_{i}")
        self.groups["inventory"] = []
        for i in range(9):
            self.fields.append(Field(f"inventory_{i}", 0x4C6AA4 + i, "u8"))
            self.groups["inventory"].append(f"inventory_{i}")
        self.fields.append(Field("equipped", 0x4C6A9C, "u8"))
        self.groups["inventory"].append("equipped")
        bases = [int(v, 0) if isinstance(v, str) else v for v in config["enemy_bases"]]
        self.enemy_bases = bases
        self.groups["enemies"] = []
        for i, base in enumerate(bases):
            for label, offset in (("allocated_start",0x40),("type_start",0x43),
                                  ("action_category_start",0x48),("action_id_start",0x49)):
                self.fields.append(Field(f"enemy_{i}_{label}",base+offset,"u8"))
            for label, offset, kind in (("a", 0x78, "f32"), ("b", 0x80, "f32"),
                                        ("health", 0x580, "i16"), ("type", 0x43, "u8")):
                name = f"enemy_{i}_{label}"
                self.fields.append(Field(name, base + offset, kind))
                self.groups["enemies"].append(name)
            for label, offset in (("action_category",0x48),("action_id",0x49),("allocated",0x40)):
                self.fields.append(Field(f"enemy_{i}_{label}",base+offset,"u8"))
        count = config.get("item_count", 0)
        if not isinstance(count, int) or isinstance(count, bool) or not 0 <= count <= 512:
            raise ValueError("item_count must be an explicit count 0..512")
        self.groups["items"] = []
        for i in range(count):
            for label, offset, kind in (("a", 4, "f32"), ("b", 12, "f32"), ("entry", 0, "u8"),
                                        ("model", 2, "u16"), ("uses", 0x20, "u8"), ("collected_raw", 0x24, "u8")):
                name = f"item_{i}_{label}"
                self.fields.append(Field(name, 0x3E1C60 + i * 0x3C + offset, kind))
                self.groups["items"].append(name)
        self.groups["door_health"] = []
        for i in range(4):
            self.fields.append(Field(f"door_health_{i}", 0x4C1800 + i * 2, "u16"))
            self.groups["door_health"].append(f"door_health_{i}")
        self.groups["door_locks_raw"] = []
        for i, address in enumerate((0x4DA318, 0x4DA30C, 0x4DA324)):
            self.fields.append(Field(f"door_lock_{i}", address, "u8"))
            self.groups["door_locks_raw"].append(f"door_lock_{i}")
        self.fields.extend([Field("success_raw", 0x3D4EF6, "u8"),
                            Field("failure_candidate_raw", 0x4DB437, "u8"),
                            Field("score", 0x3D4EB4, "u32"),
                            condition_field("results_ready_raw", config.get("results_ready") or {'address':0x3D4EB4,'type':'u32','equals':-1})])
        if config.get("failure_condition"):
            self.fields.append(condition_field("failure_raw", config["failure_condition"]))
        self.fields.append(Field("tick", 0x830D08, "f32"))
        known = {f.name for f in self.fields}
        known.update(f.name for f in getattr(self,'rich_fields',[]))
        if set(reset["expected"]) - known:
            raise ValueError("Unknown reset anchor name")
        self.observation_shapes = {name: (len(fields),) for name, fields in self.groups.items()}
        self.observation_shapes.update(enemies=(len(bases), 4), items=(count, 6))
        self.observation_shapes["enemy_mask"] = (len(bases),)

        for field in self.fields:
            if not 0 <= field.address <= 0x02000000 - struct.calcsize(FORMATS[field.kind][1]):
                raise ValueError("Field outside EE RAM")
        self.client = client or PineClient(config.get("port", 28011))
        try:
            if self.client.game_id() != "SLUS-20984":
                raise RuntimeError("Memory layout only supports SLUS-20984")
            if controller:self.controller=controller
            elif config.get('input_backend')=='local_shared':
                from src.environment.local_controller import LocalController
                self.controller=LocalController(config['local_pad'])
            else:self.controller=XboxController()
        except Exception:
            self.client.close()
            raise

    def release(self):
        self.controller.release()

    def apply(self, action):
        self.controller.apply(action)

    def _snapshot(self, values):
        observation = {name: np.asarray([values[f] for f in fields], dtype=np.float32).reshape(self.observation_shapes[name])
                       for name, fields in self.groups.items()}
        mask = np.zeros(len(self.enemy_bases), dtype=np.float32)
        removed = []
        for i in range(len(self.enemy_bases)):
            prefix=f"enemy_{i}_"
            stable=all(values[prefix+name]==values[prefix+name+"_start"]
                       for name in ("allocated","type","action_category","action_id"))
            removing=stable and body_removal_state(values[prefix+"type"],
                values[prefix+"action_category"],values[prefix+"action_id"])
            if removing: removed.append(i)
            if stable and values[prefix+"allocated"] and not removing:
                mask[i]=1
            else:
                observation["enemies"][i]=0
        observation["enemy_mask"]=mask
        failure = self.config.get("failure_condition")
        return Snapshot(observation, values["tick"], bool(values["success_raw"]),
                        bool(failure and matches(values["failure_raw"], failure)), values["score"],
                        bool(self.config.get('results_ready') and matches(values["results_ready_raw"], self.config['results_ready'])),
                        {"failure_candidate_raw": values["failure_candidate_raw"],
                         "failure_detection_enabled": bool(failure),
                         "snapshot_counter_span": values["tick"] - values["tick_start"],
                         "body_removal_enemy_rows": removed,
                         "enemy_records_are_fixed_slots": True})

    def read(self):
        return self._snapshot(self.client.read(self.fields))

    def reset(self):
        reset = self.config["reset"]
        verify_state_hash(reset)
        if self.client.game_id() != "SLUS-20984":
            raise RuntimeError("Wrong game loaded")
        self.release()
        if reset.get('verify_clock_reload'):
            from src.environment.reset_protocol import load_verified
            native=getattr(self,'native_boundary',False)
            values,proof=load_verified(self.client,reset,self.fields,
                advance=self.boundary_advance if native else None,after_load=self.controller.yield_boundary if native else None)
            if native:proof['native_poll_load_yield']=True
            snapshot=self._snapshot(values);snapshot.diagnostics=dict(snapshot.diagnostics or {},reset_reload=proof)
            return snapshot
        self.client.load_slot(reset["slot"])
        time.sleep(reset.get("settle_seconds", 0.2))
        deadline = time.monotonic() + reset.get("timeout_seconds", 10.0)
        while True:
            values = self.client.read(self.fields)
            okay = all(abs(values[name] - spec["value"]) <= spec.get("tolerance", 0)
                       for name, spec in reset["expected"].items())
            if okay:
                return self._snapshot(values)
            if time.monotonic() >= deadline:
                raise RuntimeError("Loaded memory never matched reset anchors; verify state file/slot")
            time.sleep(0.01)

    def close(self):
        try:
            self.controller.close()
        finally:
            self.client.close()
