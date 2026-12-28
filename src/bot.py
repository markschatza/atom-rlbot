"""Atom — RLBot v5 1v1 bot running a 551 KB INT8 Looped MLP + SwiGLU network in pure NumPy."""

from __future__ import annotations

import math
import os
import struct
import sys
from pathlib import Path
from typing import Optional

import numpy as np
from rlbot import flat
from rlbot.managers.bot import Bot
from rlbot_flatbuffers import AirState, MatchPhase

OBS_DIM = 195
ACT_DIM = 90
D_MODEL = 192
FFN_DIM = 576
K_LOOPS = 4
TICKS_PER_DECISION = 8
DECISION_DT = TICKS_PER_DECISION / 120.0

BALL_PRED_HORIZON_STEPS = (1, 8, 15, 30, 45, 60)
BIG_PAD_INVERT_X = np.array([1, 0, 3, 2, 5, 4], dtype=np.int64)
SMALL_PAD_INVERT_X = np.array([
    0, 2, 1, 4, 3, 5, 7, 6, 9, 8, 11, 10, 12, 14, 13, 15,
    17, 16, 19, 18, 21, 20, 22, 24, 23, 26, 25, 27,
], dtype=np.int64)

POS_COEF_X = 1.0 / 4096.0
POS_COEF_Y = 1.0 / 6000.0
POS_COEF_Z = 1.0 / 2044.0
VEL_COEF = 1.0 / 6000.0
ANG_VEL_COEF = 1.0 / 6.0
BOOST_COEF = 1.0 / 100.0
DEMO_COEF = 1.0 / 3.0
COOLDOWN_BIG_COEF = 1.0 / 10.0
COOLDOWN_SMALL_COEF = 1.0 / 4.0


def _resource_path(filename: str) -> Path:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS) / filename
    return Path(__file__).resolve().parent / filename


def _build_action_table_90() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    actions: list[tuple[float, ...]] = []
    for throttle in (-1.0, 0.0, 1.0):
        for steer in (-1.0, 0.0, 1.0):
            for boost in (False, True):
                for handbrake in (False, True):
                    if boost and throttle != 1.0:
                        continue
                    actions.append((throttle, steer, 0.0, steer, 0.0, 0.0, float(boost), float(handbrake)))
    num_ground = len(actions)

    for pitch in (-1.0, 0.0, 1.0):
        for yaw in (-1.0, 0.0, 1.0):
            for roll in (-1.0, 0.0, 1.0):
                for jump in (False, True):
                    for boost in (False, True):
                        if jump and yaw != 0.0:
                            continue
                        if pitch == 0.0 and roll == 0.0 and not jump:
                            continue
                        handbrake = jump and (pitch != 0.0 or yaw != 0.0 or roll != 0.0)
                        actions.append((
                            1.0 if boost else 0.0, yaw, pitch, yaw, roll,
                            float(jump), float(boost), float(handbrake),
                        ))

    table = np.asarray(actions, dtype=np.float32)
    ground_mask = np.zeros(ACT_DIM, dtype=bool)
    air_mask = np.zeros(ACT_DIM, dtype=bool)
    jump_mask = table[:, 5] > 0.5
    boost_mask = table[:, 6] > 0.5
    ground_mask[:num_ground] = True
    air_mask[num_ground:] = ~jump_mask[num_ground:]
    for i in range(num_ground):
        t, _s, _p, y, _r, _j, b, h = table[i]
        if t == (1.0 if b > 0.5 else 0.0) and ((y != 0.0) == (h > 0.5)):
            air_mask[i] = True
    return table, ground_mask, air_mask, jump_mask, boost_mask


ACTION_TABLE_90, GROUND_MASK_90, AIR_MASK_90, JUMP_MASK_90, BOOST_MASK_90 = _build_action_table_90()


def build_action_mask_90(car: np.ndarray) -> np.ndarray:
    boost = car[18]
    on_ground = car[19] > 0.5
    has_flip_or_jump = car[20] > 0.5
    is_turtled = (not on_ground) and (car[14] < -0.2) and (car[2] < 50.0)
    can_jump = has_flip_or_jump or is_turtled
    has_boost = boost > 0.0

    valid = GROUND_MASK_90.copy() if on_ground else AIR_MASK_90.copy()
    if not has_boost:
        valid &= ~BOOST_MASK_90
    if can_jump:
        valid |= JUMP_MASK_90
    return valid


def _write_pos(vec: np.ndarray, x_mult: float, y_mult: float) -> np.ndarray:
    return np.array(
        [vec[0] * x_mult * POS_COEF_X, vec[1] * y_mult * POS_COEF_Y, vec[2] * POS_COEF_Z],
        dtype=np.float32,
    )


def _write_vel(vec: np.ndarray, x_mult: float, y_mult: float) -> np.ndarray:
    return np.array(
        [vec[0] * x_mult * VEL_COEF, vec[1] * y_mult * VEL_COEF, vec[2] * VEL_COEF],
        dtype=np.float32,
    )


def _write_ang_vel(vec: np.ndarray, y_team: float, x_s: float) -> np.ndarray:
    return np.array(
        [vec[0] * y_team * ANG_VEL_COEF, vec[1] * (y_team * x_s) * ANG_VEL_COEF, vec[2] * x_s * ANG_VEL_COEF],
        dtype=np.float32,
    )


def _write_dir(vec: np.ndarray, x_mult: float, y_mult: float) -> np.ndarray:
    return np.array([vec[0] * x_mult, vec[1] * y_mult, vec[2]], dtype=np.float32)


def _write_right(vec: np.ndarray, y_team: float, x_s: float) -> np.ndarray:
    return np.array([vec[0] * y_team, vec[1] * (y_team * x_s), vec[2] * x_s], dtype=np.float32)


def build_obs_195(
    ball: np.ndarray,
    ball_pred: np.ndarray,
    pads_big: np.ndarray,
    pads_small: np.ndarray,
    cars: np.ndarray,
    agent_slot: int,
) -> tuple[np.ndarray, bool]:
    """Build exact 1v1 195-float observation vector and X-mirror flag."""
    inv_team = agent_slot == 1
    y_team = -1.0 if inv_team else 1.0
    agent = cars[agent_slot]
    opp = cars[1 - agent_slot]
    agent_pos = agent[0:3]
    agent_vel = agent[3:6]

    inv_x = bool((agent_pos[0] * y_team) < 0.0)
    x_s = -1.0 if inv_x else 1.0
    x_mult = y_team * x_s

    parts: list[np.ndarray] = [
        _write_pos(ball[0:3], x_mult, y_team),
        _write_pos(ball[0:3] - agent_pos, x_mult, y_team),
        _write_vel(ball[3:6], x_mult, y_team),
        _write_vel(ball[3:6] - agent_vel, x_mult, y_team),
        _write_ang_vel(ball[6:9], y_team, x_s),
    ]

    for k in range(len(BALL_PRED_HORIZON_STEPS)):
        bp = ball_pred[k]
        parts.extend((
            _write_pos(bp[0:3], x_mult, y_team),
            _write_pos(bp[0:3] - agent_pos, x_mult, y_team),
            _write_vel(bp[3:6], x_mult, y_team),
            _write_vel(bp[3:6] - agent_vel, x_mult, y_team),
            _write_ang_vel(bp[6:9], y_team, x_s),
        ))

    big_t = pads_big[::-1] if inv_team else pads_big
    small_t = pads_small[::-1] if inv_team else pads_small
    parts.append((big_t[BIG_PAD_INVERT_X] if inv_x else big_t) * COOLDOWN_BIG_COEF)
    parts.append((small_t[SMALL_PAD_INVERT_X] if inv_x else small_t) * COOLDOWN_SMALL_COEF)

    def _car_block(c: np.ndarray, is_agent: bool) -> np.ndarray:
        if c[25] > 0.5:
            arr = np.zeros(25 if is_agent else 31, dtype=np.float32)
            arr[-1] = c[24] * DEMO_COEF
            return arr
        blocks: list[np.ndarray] = [_write_pos(c[0:3], x_mult, y_team)]
        if not is_agent:
            blocks.append(_write_pos(c[0:3] - agent_pos, x_mult, y_team))
        blocks.extend((
            _write_dir(c[6:9], x_mult, y_team),
            _write_right(c[9:12], y_team, x_s),
            _write_dir(c[12:15], x_mult, y_team),
            _write_vel(c[3:6], x_mult, y_team),
        ))
        if not is_agent:
            blocks.append(_write_vel(c[3:6] - agent_vel, x_mult, y_team))
        blocks.extend((
            _write_ang_vel(c[15:18], y_team, x_s),
            np.array(
                [c[18] * BOOST_COEF, c[19], c[20], c[21], c[22], c[23], c[24] * DEMO_COEF],
                dtype=np.float32,
            ),
        ))
        return np.concatenate(blocks).astype(np.float32)

    parts.append(_car_block(agent, True))
    parts.append(_car_block(opp, False))
    return np.concatenate(parts).astype(np.float32), inv_x


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -88.0, 88.0)))


def _rmsnorm(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    inv = 1.0 / np.sqrt(np.mean(x * x, dtype=np.float32) + np.float32(eps))
    return x * inv * w


def _quant_i8_vec(x: np.ndarray) -> tuple[np.ndarray, float]:
    mx = float(max(1e-5, float(np.max(np.abs(x)))))
    q = np.clip(np.rint(x * (127.0 / mx)), -127.0, 127.0).astype(np.float32)
    return q, mx / 127.0


class AtomI8Actor:
    """Pure NumPy AI01 INT8 Looped MLP + SwiGLU forward pass (388,506 params, 551 KB)."""

    def __init__(self, path: Path | str) -> None:
        raw = Path(path).read_bytes()
        off = 0

        def take(n_bytes: int) -> bytes:
            nonlocal off
            if off + n_bytes > len(raw):
                raise ValueError(f"Truncated AI01 file: {path}")
            chunk = raw[off : off + n_bytes]
            off += n_bytes
            return chunk

        magic = take(4)
        if magic != b"AI01":
            raise ValueError(f"Expected AI01 magic in {path}, got {magic!r}")
        obs_d, act_d, dm, ffn, kl, _ = struct.unpack("<6I", take(24))
        if (obs_d, act_d, dm, ffn, kl) != (OBS_DIM, ACT_DIM, D_MODEL, FFN_DIM, K_LOOPS):
            raise ValueError(f"Shape mismatch in {path}: {(obs_d, act_d, dm, ffn, kl)}")

        def f32(shape: tuple[int, ...]) -> np.ndarray:
            return np.frombuffer(take(math.prod(shape) * 4), dtype=np.float32).reshape(shape).copy()

        def i8(shape: tuple[int, ...]) -> np.ndarray:
            return np.frombuffer(take(math.prod(shape)), dtype=np.int8).reshape(shape).astype(np.float32)

        self.in_w = f32((D_MODEL, OBS_DIM))
        self.in_b = f32((D_MODEL,))
        self.loop_norm = f32((K_LOOPS, D_MODEL))
        self.loop_scale = f32((K_LOOPS, D_MODEL))
        self.out_norm = f32((D_MODEL,))
        self.head_w = f32((ACT_DIM, D_MODEL))
        self.head_b = f32((ACT_DIM,))
        self.wg_s = f32((FFN_DIM,))
        self.wu_s = f32((FFN_DIM,))
        self.wo_s = f32((D_MODEL,))
        self.wg_q = i8((FFN_DIM, D_MODEL))
        self.wu_q = i8((FFN_DIM, D_MODEL))
        self.wo_q = i8((D_MODEL, FFN_DIM))
        if off != len(raw):
            raise ValueError(f"Trailing bytes in AI01 {path}: {len(raw) - off}")

    def forward(self, obs: np.ndarray) -> np.ndarray:
        x = _silu(self.in_w @ obs + self.in_b)
        for k in range(K_LOOPS):
            h = _rmsnorm(x, self.loop_norm[k])
            hq, hs = _quant_i8_vec(h)
            g = ((self.wg_q @ hq) * hs) * self.wg_s
            u = ((self.wu_q @ hq) * hs) * self.wu_s
            aq, a_s = _quant_i8_vec(_silu(g) * u)
            o = ((self.wo_q @ aq) * a_s) * self.wo_s
            x = x + o * self.loop_scale[k]
        return self.head_w @ _rmsnorm(x, self.out_norm) + self.head_b


def _car_rot_mat(pitch: float, yaw: float, roll: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cr, sr = math.cos(roll), math.sin(roll)
    fwd = np.array([cp * cy, cp * sy, sp], dtype=np.float32)
    up = np.array([-cr * cy * sp - sr * sy, -cr * sy * sp + sr * cy, cp * cr], dtype=np.float32)
    right = np.cross(up, fwd).astype(np.float32)
    return fwd, right, up


def _pad_orders(field_info: flat.FieldInfo) -> tuple[np.ndarray, np.ndarray]:
    big: list[tuple[float, float, int]] = []
    small: list[tuple[float, float, int]] = []
    for i, p in enumerate(field_info.boost_pads):
        item = (round(float(p.location.y) / 10.0), round(float(p.location.x) / 10.0), i)
        (big if p.is_full_boost else small).append(item)
    big.sort()
    small.sort()
    if len(big) != 6 or len(small) != 28:
        raise ValueError(f"Expected standard Soccar 6 big + 28 small pads, got {len(big)} + {len(small)}")
    return (
        np.array([x[2] for x in big], dtype=np.int64),
        np.array([x[2] for x in small], dtype=np.int64),
    )


def _extract_ball_pred(ball_prediction: flat.BallPrediction, current_time: float, ball9: np.ndarray) -> np.ndarray:
    bp = np.zeros((len(BALL_PRED_HORIZON_STEPS), 9), dtype=np.float32)
    slices = getattr(ball_prediction, "slices", None) if ball_prediction is not None else None
    if not slices:
        bp[:, 0:3] = ball9[0:3]
        return bp
    times = np.array([float(s.game_seconds) for s in slices], dtype=np.float64)
    for hi, h in enumerate(BALL_PRED_HORIZON_STEPS):
        target = current_time + float(h) * DECISION_DT
        idx = int(np.searchsorted(times, target, side="left"))
        if idx >= len(slices):
            idx = len(slices) - 1
        elif idx > 0 and abs(times[idx - 1] - target) < abs(times[idx] - target):
            idx -= 1
        phys = slices[idx].physics
        bp[hi] = (
            phys.location.x, phys.location.y, phys.location.z,
            phys.velocity.x, phys.velocity.y, phys.velocity.z,
            phys.angular_velocity.x, phys.angular_velocity.y, phys.angular_velocity.z,
        )
    return bp


def _action_to_controller(action_idx: int, invert_x: bool) -> flat.ControllerState:
    r = ACTION_TABLE_90[action_idx]
    x_s = -1.0 if invert_x else 1.0
    return flat.ControllerState(
        throttle=float(r[0]),
        steer=float(r[1] * x_s),
        pitch=float(r[2]),
        yaw=float(r[3] * x_s),
        roll=float(r[4] * x_s),
        jump=bool(r[5] > 0.5),
        boost=bool(r[6] > 0.5),
        handbrake=bool(r[7] > 0.5),
    )


class AtomBot(Bot):
    def initialize(self) -> None:
        ckpt = Path(os.environ["ATOM_CKPT"]) if os.environ.get("ATOM_CKPT") else _resource_path("atom.bin")
        self.temperature = float(os.environ.get("ATOM_TEMPERATURE", "0.0"))
        self.model = AtomI8Actor(ckpt)
        self.big_order, self.small_order = _pad_orders(self.field_info)
        self.rng = np.random.default_rng()
        self.last_frame: Optional[int] = None
        self.last_phase = None
        self.last_seconds: Optional[float] = None
        self.air_times: dict[int, float] = {}
        self.controls = flat.ControllerState()

    def _reset(self) -> None:
        self.last_frame = None
        self.last_seconds = None
        self.air_times.clear()
        self.controls = flat.ControllerState()

    def _update_air_times(self, packet: flat.GamePacket) -> None:
        secs = float(packet.match_info.seconds_elapsed)
        dt = 0.0 if self.last_seconds is None else max(0.0, min(secs - self.last_seconds, 0.25))
        self.last_seconds = secs
        for idx, p in enumerate(packet.players):
            demoed = float(p.demolished_timeout) >= 0.0
            if demoed or p.air_state in (AirState.OnGround, AirState.Jumping) or not p.has_jumped:
                self.air_times[idx] = 0.0
            else:
                at = self.air_times.get(idx, 0.0)
                if at == 0.0 and 0.0 < float(p.dodge_timeout) < 1.25:
                    self.air_times[idx] = max(0.0, 1.25 - float(p.dodge_timeout))
                else:
                    self.air_times[idx] = min(at + dt, 1.5)

    def _extract_car26(self, p, air_time: float) -> np.ndarray:
        phys = p.physics
        loc, vel, ang, rot = phys.location, phys.velocity, phys.angular_velocity, phys.rotation
        fwd, right, up = _car_rot_mat(float(rot.pitch), float(rot.yaw), float(rot.roll))
        demoed = float(p.demolished_timeout) >= 0.0
        on_ground = (not demoed) and (p.air_state == AirState.OnGround)
        if demoed or p.has_dodged or p.has_double_jumped:
            has_flip = False
        elif (not p.has_jumped) or p.air_state in (AirState.OnGround, AirState.Jumping):
            has_flip = True
        else:
            has_flip = float(p.dodge_timeout) > 0.0
        demo_timer = max(0.0, float(p.demolished_timeout)) if demoed else 0.0
        return np.array([
            loc.x, loc.y, loc.z,
            vel.x, vel.y, vel.z,
            fwd[0], fwd[1], fwd[2],
            right[0], right[1], right[2],
            up[0], up[1], up[2],
            ang.x, ang.y, ang.z,
            float(p.boost),
            float(on_ground),
            float(has_flip),
            0.0,
            float(air_time) if not demoed else 0.0,
            float(bool(p.last_input.handbrake)),
            demo_timer,
            float(demoed),
        ], dtype=np.float32)

    def get_output(self, packet: flat.GamePacket) -> flat.ControllerState:
        phase = packet.match_info.match_phase
        if phase not in (MatchPhase.Kickoff, MatchPhase.Active) or not packet.balls:
            self._reset()
            self.last_phase = phase
            return self.controls

        frame = int(packet.match_info.frame_num)
        if (phase == MatchPhase.Kickoff and self.last_phase != phase) or (
            self.last_frame is not None and frame < self.last_frame
        ):
            self._reset()
        self._update_air_times(packet)

        if self.last_frame is None or (frame - self.last_frame >= TICKS_PER_DECISION):
            players = packet.players
            ego = players[self.index]
            opp_idx = next((i for i, p in enumerate(players) if p.team != ego.team), None)
            agent_slot = 0 if ego.team == 0 else 1

            cars = np.zeros((2, 26), dtype=np.float32)
            cars[agent_slot] = self._extract_car26(ego, self.air_times.get(self.index, 0.0))
            if opp_idx is not None:
                cars[1 - agent_slot] = self._extract_car26(players[opp_idx], self.air_times.get(opp_idx, 0.0))
            else:
                cars[1 - agent_slot, 25] = 1.0

            bphys = packet.balls[0].physics
            ball9 = np.array([
                bphys.location.x, bphys.location.y, bphys.location.z,
                bphys.velocity.x, bphys.velocity.y, bphys.velocity.z,
                bphys.angular_velocity.x, bphys.angular_velocity.y, bphys.angular_velocity.z,
            ], dtype=np.float32)
            bp = _extract_ball_pred(self.ball_prediction, float(packet.match_info.seconds_elapsed), ball9)

            pads_big = np.array([
                0.0 if packet.boost_pads[int(i)].is_active else max(1e-3, float(packet.boost_pads[int(i)].timer))
                for i in self.big_order
            ], dtype=np.float32)
            pads_small = np.array([
                0.0 if packet.boost_pads[int(i)].is_active else max(1e-3, float(packet.boost_pads[int(i)].timer))
                for i in self.small_order
            ], dtype=np.float32)

            obs, inv_x = build_obs_195(ball9, bp, pads_big, pads_small, cars, agent_slot)
            mask = build_action_mask_90(cars[agent_slot])
            logits = np.where(mask, self.model.forward(obs), -1e9)
            if self.temperature <= 0.0:
                action_idx = int(np.argmax(logits))
            else:
                scaled = (logits - np.max(logits)) / self.temperature
                probs = np.exp(scaled)
                probs /= np.sum(probs)
                action_idx = int(self.rng.choice(ACT_DIM, p=probs))
            self.controls = _action_to_controller(action_idx, inv_x)
            self.last_frame = frame

        self.last_phase = phase
        return self.controls


if __name__ == "__main__":
    AtomBot("markschatza/atom/v1").run()
