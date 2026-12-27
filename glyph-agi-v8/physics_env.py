"""2D Newtonian orbital transfer simulator and blind-channel wrapper.

Separates unlabeled dynamics probing (`probe_dynamics`) from the frozen
downstream verifier (`evaluate`) so vocabulary learning and channel binding
never see task goals, target radii, or scores.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class TransferOutcome:
    score: float
    energy_err: float
    mom_err: float
    fuel_cost: float
    crashed: bool
    solved: bool
    final_r: float
    final_speed: float
    trace_sample: Tuple[Tuple[float, float], ...]


def simulate_orbit(
    dv1: float,
    angle1: float,
    coast: float,
    dv2: float,
    r_start: float = 1.0,
    r_target: float = 2.0,
    mu: float = 1.0,
    dt: float = 0.005,
    drag: float = 0.0,
    perturber: Tuple[float, float, float] | None = None,
) -> TransferOutcome:
    """2D Newtonian verifier: transfer from circular orbit r_start to r_target."""
    x, y = float(r_start), 0.0
    vx, vy = 0.0, math.sqrt(mu / r_start)

    # Apply Burn 1 at angle1 (radians from prograde +y)
    vx += dv1 * math.sin(angle1)
    vy += dv1 * math.cos(angle1)

    coast_pos = max(0.0, float(coast))
    steps = max(1, int(coast_pos / dt))
    trace: List[Tuple[float, float]] = [(round(x, 4), round(y, 4))]
    sample_stride = max(1, steps // 8)
    crash_r = 0.2 * r_start

    for step_idx in range(steps):
        r2 = x * x + y * y
        r = math.sqrt(r2)
        if r < crash_r:
            return TransferOutcome(
                score=-999.0,
                energy_err=999.0,
                mom_err=999.0,
                fuel_cost=abs(dv1) + abs(dv2),
                crashed=True,
                solved=False,
                final_r=r,
                final_speed=math.sqrt(vx * vx + vy * vy),
                trace_sample=tuple(trace),
            )
        ax = -mu * x / (r2 * r)
        ay = -mu * y / (r2 * r)
        if drag > 0.0:
            speed_now = math.sqrt(vx * vx + vy * vy)
            ax -= drag * speed_now * vx
            ay -= drag * speed_now * vy
        if perturber is not None:
            mu2, x2, y2 = perturber
            dx = x - x2
            dy = y - y2
            d2 = dx * dx + dy * dy + 1e-4
            d = math.sqrt(d2)
            if d < 0.15 * r_start:
                return TransferOutcome(
                    score=-999.0,
                    energy_err=999.0,
                    mom_err=999.0,
                    fuel_cost=abs(dv1) + abs(dv2),
                    crashed=True,
                    solved=False,
                    final_r=r,
                    final_speed=math.sqrt(vx * vx + vy * vy),
                    trace_sample=tuple(trace),
                )
            ax -= mu2 * dx / (d2 * d)
            ay -= mu2 * dy / (d2 * d)
        vx += ax * dt
        vy += ay * dt
        x += vx * dt
        y += vy * dt
        if (step_idx + 1) % sample_stride == 0:
            trace.append((round(x, 4), round(y, 4)))

    # Apply Burn 2 along current velocity vector (prograde)
    speed = math.sqrt(vx * vx + vy * vy) + 1e-9
    vx += dv2 * (vx / speed)
    vy += dv2 * (vy / speed)

    r = math.sqrt(x * x + y * y)
    v2 = vx * vx + vy * vy
    energy = 0.5 * v2 - mu / r
    ang_mom = x * vy - y * vx

    target_energy = -mu / (2.0 * r_target)
    target_ang_mom = math.sqrt(mu * r_target)

    energy_err = abs(energy - target_energy)
    mom_err = abs(ang_mom - target_ang_mom)
    fuel_cost = abs(dv1) + abs(dv2)
    score = -(10.0 * energy_err + 10.0 * mom_err + fuel_cost)
    solved = (energy_err < 0.12 * abs(target_energy)) and (mom_err < 0.036 * target_ang_mom)

    return TransferOutcome(
        score=score,
        energy_err=energy_err,
        mom_err=mom_err,
        fuel_cost=fuel_cost,
        crashed=False,
        solved=solved,
        final_r=r,
        final_speed=math.sqrt(v2),
        trace_sample=tuple(trace),
    )


def simulate_transfer(dv1: float, angle1: float, coast: float, dv2: float) -> float:
    """Canonical 2D Newtonian verifier: transfer from r=1.0 to circular orbit at r=2.0.
    Higher score is better (0.0 is theoretical perfection, minus fuel cost).
    """
    return simulate_orbit(dv1, angle1, coast, dv2, r_start=1.0, r_target=2.0, mu=1.0).score


class BlindPhysicsWorld:
    """Anonymous 4-channel wrapper over simulate_orbit.

    Hides which channel index is (dv1, angle1, coast, dv2) and flips signs
    randomly for burn/angle channels.
    """

    CANONICAL_NAMES = ("dv1", "angle1", "coast", "dv2")

    def __init__(
        self,
        r_start: float,
        r_target: float,
        mu: float,
        seed: int | None = None,
        perm: Sequence[int] | None = None,
        signs: Sequence[int] | None = None,
        dt: float = 0.005,
        drag: float = 0.0,
        perturber: Tuple[float, float, float] | None = None,
    ) -> None:
        self.r_start = float(r_start)
        self.r_target = float(r_target)
        self.mu = float(mu)
        self.dt = float(dt)
        self.drag = float(drag)
        self.perturber = perturber
        self.eval_count = 0
        self.probe_count = 0

        rng = random.Random(seed)
        if perm is None:
            p = [0, 1, 2, 3]
            rng.shuffle(p)
            self.perm = tuple(p)
        else:
            self.perm = tuple(int(i) for i in perm)

        # perm[canon_idx] = anonymous channel index
        if signs is None:
            self.signs = (
                rng.choice((-1, 1)),  # dv1
                rng.choice((-1, 1)),  # angle1
                1,                    # coast (non-negative magnitude)
                rng.choice((-1, 1)),  # dv2
            )
        else:
            self.signs = tuple(int(s) for s in signs)

    def decode(self, u: Sequence[float]) -> Tuple[float, float, float, float]:
        if len(u) != 4:
            raise ValueError(f"Expected 4 control channels, got {len(u)}")
        dv1 = float(u[self.perm[0]]) * self.signs[0]
        angle1 = float(u[self.perm[1]]) * self.signs[1]
        coast = abs(float(u[self.perm[2]]))
        dv2 = float(u[self.perm[3]]) * self.signs[3]
        return dv1, angle1, coast, dv2

    def encode(self, dv1: float, angle1: float, coast: float, dv2: float) -> Tuple[float, float, float, float]:
        out = [0.0, 0.0, 0.0, 0.0]
        out[self.perm[0]] = float(dv1) * self.signs[0]
        out[self.perm[1]] = float(angle1) * self.signs[1]
        out[self.perm[2]] = abs(float(coast))
        out[self.perm[3]] = float(dv2) * self.signs[3]
        return tuple(out)  # type: ignore[return-value]

    def probe_dynamics(self, u: Sequence[float]) -> Dict[str, object]:
        """Unlabeled kinematic probe. Never returns target, score, or solved status."""
        self.probe_count += 1
        dv1, angle1, coast, dv2 = self.decode(u)
        x, y = self.r_start, 0.0
        vx, vy = 0.0, math.sqrt(self.mu / self.r_start)
        r0 = math.sqrt(x * x + y * y)
        v0 = math.sqrt(vx * vx + vy * vy)
        ax0 = -self.mu * x / (r0 * r0 * r0)
        ay0 = -self.mu * y / (r0 * r0 * r0)

        vx += dv1 * math.sin(angle1)
        vy += dv1 * math.cos(angle1)
        pos_after_burn1 = (x, y)
        vel_after_burn1 = (vx, vy)

        steps = max(1, int(max(0.0, coast) / self.dt))
        crash_r = 0.2 * self.r_start
        crashed = False
        for _ in range(steps):
            r2 = x * x + y * y
            r = math.sqrt(r2)
            if r < crash_r:
                crashed = True
                break
            ax = -self.mu * x / (r2 * r)
            ay = -self.mu * y / (r2 * r)
            if self.drag > 0.0:
                sp = math.sqrt(vx * vx + vy * vy)
                ax -= self.drag * sp * vx
                ay -= self.drag * sp * vy
            if self.perturber is not None:
                mu2, x2, y2 = self.perturber
                dx = x - x2
                dy = y - y2
                d2 = dx * dx + dy * dy + 1e-4
                d = math.sqrt(d2)
                ax -= mu2 * dx / (d2 * d)
                ay -= mu2 * dy / (d2 * d)
            vx += ax * self.dt
            vy += ay * self.dt
            x += vx * self.dt
            y += vy * self.dt

        pos_after_coast = (x, y)
        vel_after_coast = (vx, vy)

        speed = math.sqrt(vx * vx + vy * vy) + 1e-9
        vx2 = vx + dv2 * (vx / speed)
        vy2 = vy + dv2 * (vy / speed)
        vel_after_burn2 = (vx2, vy2)

        return {
            "r0": r0,
            "v0": v0,
            "ax0": ax0,
            "ay0": ay0,
            "pos_after_burn1": pos_after_burn1,
            "vel_after_burn1": vel_after_burn1,
            "pos_after_coast": pos_after_coast,
            "vel_after_coast": vel_after_coast,
            "vel_after_burn2": vel_after_burn2,
            "crashed": crashed,
        }

    def evaluate(self, u: Sequence[float]) -> TransferOutcome:
        """Frozen downstream verifier. Counts against verifier budget."""
        self.eval_count += 1
        dv1, angle1, coast, dv2 = self.decode(u)
        return simulate_orbit(
            dv1,
            angle1,
            coast,
            dv2,
            r_start=self.r_start,
            r_target=self.r_target,
            mu=self.mu,
            dt=self.dt,
            drag=self.drag,
            perturber=self.perturber,
        )
