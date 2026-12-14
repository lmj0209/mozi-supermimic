"""Engine-agnostic BAM M6 HD1910M servo law (pure NumPy).

Ported from mozi_rl ``tools/sim2sim.py::BamM6Hd1910MController`` (upstream
commit db66e77, MIT). The physics law is identical; the difference is that
this class takes (q, dq) as arguments instead of reading them from a MuJoCo
data object, so either engine can drive it.

Friction modes
--------------
``exact``       Full load-dependent friction, needs the previous solver pass's
                generalized forces (only MuJoCo can supply these:
                qfrc_bias / qfrc_constraint / DOF friction constraint forces /
                qfrc_actuator).
``simplified``  Motor-side-only load friction, used on both engines for the
                primary comparison. External-load terms are dropped (they need
                the unreadable generalized forces). With friction_stribeck = 0
                and negligible stribeck/quad coefficients in hd1910M.json the
                result collapses to
                frictionloss ~= friction_base + load_motor * |tau_prev|.

The damping output is constant (friction_viscous) and can be baked into the
model once at load time.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ERROR_GAIN = 0.166          # HD1910M firmware dimensionless position-loop gain.
ERROR_GAIN_RATIO = 1.0
MAX_PWM = 0.97

VIN_NOMINAL = 7.7    # sim2sim.py nominal battery voltage (V).
VIN_DROP_GAIN = 0.12 # Voltage sag coefficient (V/Nm).
VIN_MIN = 7.0        # Minimum battery voltage (V).

# Graded firmware Kp from mozi_rl actuator_cfg.py (use_graded_kp=True):
# real-robot RAM play P-only gains (EEPROM D=0).
KP_LEG_TOKENS = ("hip_", "knee", "ankle_")


def graded_kp(joint_name: str) -> float:
    """Firmware position-loop gain for one joint by name (register units)."""
    if "hip_roll" in joint_name:
        return 20.0
    if "hip_pitch" in joint_name or "knee" in joint_name:
        return 16.0
    if "ankle" in joint_name or "hip_yaw" in joint_name:
        return 14.0
    if "head" in joint_name:
        return 8.0
    return 10.0  # arms (shoulder/elbow)


def graded_kp_tree(tree_joint_names) -> np.ndarray:
    return np.array([graded_kp(n) for n in tree_joint_names], dtype=np.float64)


class BamServoModel:
    """Stateful BAM servo update for 19 joints in tree order C."""

    def __init__(
        self,
        bam_params: dict,
        *,
        kp_fw: np.ndarray,
        vin: float = VIN_NOMINAL,
        vin_drop_gain: float = VIN_DROP_GAIN,
        vin_min: float = VIN_MIN,
        friction_mode: str = "simplified",
        friction_scale: float = 1.0,
    ) -> None:
        if friction_mode not in ("simplified", "exact"):
            raise ValueError(f"unknown friction_mode: {friction_mode}")
        p = bam_params
        self.kt = float(p["kt"])
        self.R = float(p["R"])
        self.max_velocity = float(p.get("max_velocity", 100.0))
        self.friction_base = float(p["friction_base"])
        self.friction_stribeck = float(p["friction_stribeck"])
        self.load_motor = float(p["load_friction_motor"])
        self.load_ext = float(p["load_friction_external"])
        self.load_motor_sb = float(p["load_friction_motor_stribeck"])
        self.load_ext_sb = float(p["load_friction_external_stribeck"])
        self.load_motor_q = float(p["load_friction_motor_quad"])
        self.load_ext_q = float(p["load_friction_external_quad"])
        self.dtheta_sb = float(p["dtheta_stribeck"])
        self.alpha = float(p["alpha"])
        self.friction_viscous = float(p["friction_viscous"])

        self.kp_fw = np.asarray(kp_fw, dtype=np.float64).copy()
        self.vin = float(vin)
        self.vin_drop_gain = float(vin_drop_gain)
        self.vin_min = float(vin_min)
        self.friction_mode = friction_mode
        self.friction_scale = float(friction_scale)

        self.n = len(self.kp_fw)
        self.q_target_smooth = np.zeros(self.n)
        self.prev_motor_torque = np.zeros(self.n)

    def reset(self, q_init: np.ndarray) -> None:
        q = np.asarray(q_init, dtype=np.float64)
        self.q_target_smooth[:] = q
        self.prev_motor_torque[:] = 0.0

    def update(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        q_target: np.ndarray,
        dt: float,
        *,
        ext_torque: np.ndarray | None = None,
        prev_act_torque: np.ndarray | None = None,
    ) -> dict:
        """Advance one physics substep of the servo law.

        ``ext_torque`` / ``prev_act_torque`` are required in ``exact`` mode
        (MuJoCo generalized forces from the previous solver pass). Returns the
        motor torque to write and the frictionloss to apply.
        """
        q = np.asarray(q, dtype=np.float64)
        dq = np.asarray(dq, dtype=np.float64)

        # Battery voltage sag under total motor load.
        load = float(np.sum(np.abs(self.prev_motor_torque)))
        vin_eff = max(self.vin_min, self.vin - self.vin_drop_gain * load)

        # Firmware position loop with target velocity limit.
        max_step = self.max_velocity * dt
        self.q_target_smooth = np.clip(
            q_target,
            self.q_target_smooth - max_step,
            self.q_target_smooth + max_step,
        )
        duty = np.clip(
            (self.q_target_smooth - q) * self.kp_fw * ERROR_GAIN * ERROR_GAIN_RATIO,
            -MAX_PWM,
            MAX_PWM,
        )
        volts = vin_eff * duty

        # DC motor equation including back EMF.
        motor_torque = (self.kt * volts - (self.kt**2) * dq) / self.R

        if self.friction_mode == "exact":
            if ext_torque is None or prev_act_torque is None:
                raise ValueError("exact friction mode needs ext_torque and prev_act_torque")
            ext = np.asarray(ext_torque, dtype=np.float64)
            prev_act = np.asarray(prev_act_torque, dtype=np.float64)
        else:
            ext = np.zeros(self.n)
            prev_act = self.prev_motor_torque

        stribeck = np.exp(-((np.abs(dq) / self.dtheta_sb) ** self.alpha))
        gb_lin = np.abs(ext * self.load_ext - prev_act * self.load_motor)
        gb_sb = np.abs(ext * self.load_ext_sb - prev_act * self.load_motor_sb)
        frictionloss = (
            self.friction_base
            + gb_lin
            + stribeck * self.friction_stribeck
            + gb_sb * stribeck
        )
        enable_quad = (np.sign(ext) != np.sign(prev_act)).astype(np.float64)
        abs_ext = np.abs(ext)
        abs_mot = np.abs(prev_act)
        quad_term = (
            (abs_ext < abs_mot).astype(np.float64) * (self.load_ext_q * abs_ext**2)
            + (abs_ext > abs_mot).astype(np.float64) * (self.load_motor_q * abs_mot**2)
        )
        frictionloss = (frictionloss + stribeck * quad_term * enable_quad) * self.friction_scale

        self.prev_motor_torque = motor_torque.copy()
        return {
            "torque": motor_torque,
            "frictionloss": frictionloss,
            "duty": duty,
            "vin_eff": vin_eff,
        }

    @property
    def damping(self) -> float:
        return self.friction_viscous


def load_bam(bam_json: Path) -> dict:
    import json

    return json.loads(Path(bam_json).read_text(encoding="utf-8"))
