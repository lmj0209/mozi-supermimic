"""Gate A: dual-engine parity tests (zero-pose drop + open-loop actuator).

Runs the SAME generated scene XML in MuJoCo and MotrixSim (motrixsim 1.0.0)
in one process, drives both with the same BAM servo law, and compares:

  A1 drop    -- robot released at a fixed height over the floor; passive
                (zero torque, constant base friction) and BAM-hold variants;
                compares trunk height and upright-projected gravity, 2 s.
  A2 openloop -- trunk anchored (free joint removed), zero gravity; 50 Hz
                target sequence (hold / step+ / step- / sine) per joint over
                8 s; compares joint-angle trajectories per joint.

Acceptance lines are pre-registered in ACCEPTANCE.md (2026-12-14):
  A1  trunk height max diff <= 0.01 m, grav-proj xy max diff <= 0.05
  A2  per-joint RMS <= 0.03 rad, per-joint max abs diff <= 0.10 rad
An extra MuJoCo exact-vs-simplified friction run quantifies the friction-model
gap (recorded, no acceptance line).

Usage:
  python gate_a.py [--mozi-rl PATH] [--out results/gate_a.json]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_MOZI_RL = Path(r"E:\07-机器人开源代码\mozi_rl")

SUBSTEP = 0.004
DECIMATION = 5
DROP_HEIGHT = 0.30  # trunk release height for A1 (same in both engines)


def scene_paths(mozi_rl: Path, anchor: bool) -> Path:
    from mozi_scene import build_scene_xml

    robot = mozi_rl / "model" / "mjcf" / "robot_moziv1.1.xml"
    bam = mozi_rl / "bam" / "hd1910M.json"
    name = "mozi_scene_anchored.xml" if anchor else "mozi_scene.xml"
    return build_scene_xml(robot, bam, HERE / "runtime_assets" / name, anchor_trunk=anchor)


# ----------------------------------------------------------------------------
# MuJoCo side
# ----------------------------------------------------------------------------
class MuJoCoSide:
    def __init__(self, xml: Path, bam_params: dict, kp_tree: np.ndarray, tree_names: list[str],
                 friction_mode: str = "simplified") -> None:
        import mujoco

        from bam_servo import BamServoModel

        self.mj = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(xml))
        self.data = mujoco.MjData(self.model)
        self.tree_names = tree_names
        jnt_ids = np.array([self.model.joint(n).id for n in tree_names])
        self.qpos_ids = self.model.jnt_qposadr[jnt_ids].astype(np.int64)
        self.dof_ids = self.model.jnt_dofadr[jnt_ids].astype(np.int64)
        self.act_ids = np.array([self.model.actuator(n).id for n in tree_names])
        self.bam = BamServoModel(bam_params, kp_fw=kp_tree, friction_mode=friction_mode)
        self.trunk_id = self.model.body("trunk").id
        self.has_free = self.model.nq > len(tree_names)

    def set_gravity(self, g: np.ndarray) -> None:
        self.model.opt.gravity[:] = g

    def set_state(self, q: np.ndarray, trunk_pos: np.ndarray | None) -> None:
        self.data.qpos[:] = 0.0
        self.data.qvel[:] = 0.0
        if trunk_pos is not None and self.has_free:
            self.data.qpos[0:3] = trunk_pos
            self.data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0])  # wxyz identity
        self.data.qpos[self.qpos_ids] = q
        self.mj.mj_forward(self.model, self.data)

    def apply_passive(self, base_friction: float) -> None:
        self.data.ctrl[self.act_ids] = 0.0
        self.model.dof_frictionloss[self.dof_ids] = base_friction
        self.model.dof_damping[self.dof_ids] = self.bam.damping

    def apply_bam(self, q_target: np.ndarray) -> dict:
        q = self.data.qpos[self.qpos_ids]
        dq = self.data.qvel[self.dof_ids]
        kwargs = {}
        if self.bam.friction_mode == "exact":
            kwargs = {
                "ext_torque": -self.data.qfrc_bias[self.dof_ids]
                + self.data.qfrc_constraint[self.dof_ids]
                - self._dof_friction_forces(),
                "prev_act_torque": self.data.qfrc_actuator[self.dof_ids],
            }
        out = self.bam.update(q, dq, q_target, SUBSTEP, **kwargs)
        self.data.ctrl[self.act_ids] = out["torque"]
        self.model.dof_frictionloss[self.dof_ids] = out["frictionloss"]
        self.model.dof_damping[self.dof_ids] = self.bam.damping
        return out

    def _dof_friction_forces(self) -> np.ndarray:
        out = np.zeros(len(self.dof_ids))
        nefc = int(self.data.nefc)
        if nefc == 0:
            return out
        cnstr = int(self.mj.mjtConstraint.mjCNSTR_FRICTION_DOF)
        efc_type = self.data.efc_type[:nefc]
        mask = efc_type == cnstr
        if not np.any(mask):
            return out
        f_ids = self.data.efc_id[:nefc][mask]
        f_vals = self.data.efc_force[:nefc][mask]
        for i, dof in enumerate(self.dof_ids):
            hits = f_ids == dof
            if np.any(hits):
                out[i] = float(np.sum(f_vals[hits]))
        return out

    def step(self) -> None:
        self.mj.mj_step(self.model, self.data)

    def q_tree(self) -> np.ndarray:
        return self.data.qpos[self.qpos_ids].copy()

    def trunk_state(self) -> tuple[float, np.ndarray]:
        R = self.data.xmat[self.trunk_id].reshape(3, 3)
        g = R.T @ np.array([0.0, 0.0, -1.0])
        return float(self.data.qpos[2]), g[:2]


# ----------------------------------------------------------------------------
# MotrixSim side
# ----------------------------------------------------------------------------
class MotrixSide:
    def __init__(self, xml: Path, bam_params: dict, kp_tree: np.ndarray, tree_names: list[str],
                 friction_mode: str = "simplified") -> None:
        import motrixsim as ms

        from bam_servo import BamServoModel

        self.ms = ms
        self.model = ms.load_model(str(xml))
        self.data = ms.SceneData(self.model)
        self.data.reset(self.model)
        self.tree_names = tree_names
        self.joints = [self.model.get_joint(n) for n in tree_names]
        self.dof_pos_idx = np.array([j.dof_pos_index for j in self.joints], dtype=np.int64)
        self.dof_vel_idx = np.array([j.dof_vel_index for j in self.joints], dtype=np.int64)
        self.bam = BamServoModel(bam_params, kp_fw=kp_tree, friction_mode=friction_mode)
        self.trunk_link = int(self.model.get_link_index("trunk"))
        self.has_free = "trunk" in list(self.model.body_names) and self.model.floating_bases

        ctrl_plan = self.model.compile_write({"ctrl": ms.write.ActuatorCtrls(list(tree_names))})
        self.ctrl_prog = ctrl_plan.allocate(self.data)
        if self.has_free:
            st_plan = self.model.compile_write({
                "p": ms.write.BodyPosition(["trunk"]),
                "q": ms.write.BodyRotation(["trunk"]),
                "v": ms.write.BodyLinearVelocity(["trunk"]),
                "w": ms.write.BodyAngularVelocity(["trunk"]),
            })
            self.st_prog = st_plan.allocate(self.data)

        # Quaternion-convention assertion: a yaw rotation written as xyzw must
        # read back the same yaw in the rotation matrix.
        if self.has_free:
            th = math.pi / 6
            self.st_prog["p"][:] = [0.0, 0.0, DROP_HEIGHT]
            self.st_prog["q"][:] = [0.0, 0.0, math.sin(th / 2), math.cos(th / 2)]
            self.st_prog.execute(self.data)
            self.model.forward_kinematic(self.data)
            R = np.asarray(self.model.get_link_rotation_mats(self.data)).reshape(-1, 3, 3)[self.trunk_link]
            yaw = math.atan2(R[1, 0], R[0, 0])
            assert abs(yaw - th) < 1e-6, f"MotrixSim quaternion convention mismatch: yaw={yaw}"

    def set_gravity(self, g: np.ndarray) -> None:
        self.model.set_gravity_override(self.data, np.asarray(g, dtype=np.float64))

    def set_state(self, q: np.ndarray, trunk_pos: np.ndarray | None) -> None:
        self.data.reset(self.model)
        for j, qi in zip(self.joints, q):
            j.set_dof_pos(self.data, float(qi))
            j.set_dof_vel(self.data, 0.0)
        if trunk_pos is not None and self.has_free:
            self.st_prog["p"][:] = trunk_pos
            self.st_prog["q"][:] = [0.0, 0.0, 0.0, 1.0]  # xyzw identity
            self.st_prog["v"][:] = 0.0
            self.st_prog["w"][:] = 0.0
            self.st_prog.execute(self.data)
        self.model.forward_kinematic(self.data)

    def apply_passive(self, base_friction: float) -> None:
        self.ctrl_prog["ctrl"][:] = 0.0
        self.ctrl_prog.execute(self.data)
        for j in self.joints:
            j.set_frictionloss_override(self.data, base_friction)

    def apply_bam(self, q_target: np.ndarray) -> dict:
        q = np.asarray(self.data.dof_pos, dtype=np.float64)[self.dof_pos_idx]
        dq = np.asarray(self.data.dof_vel, dtype=np.float64)[self.dof_vel_idx]
        out = self.bam.update(q, dq, q_target, SUBSTEP)
        self.ctrl_prog["ctrl"][:] = out["torque"]
        self.ctrl_prog.execute(self.data)
        for j, f in zip(self.joints, out["frictionloss"]):
            j.set_frictionloss_override(self.data, float(f))
        return out

    def step(self) -> None:
        self.ms.step(self.model, self.data)

    def q_tree(self) -> np.ndarray:
        return np.asarray(self.data.dof_pos, dtype=np.float64)[self.dof_pos_idx].copy()

    def trunk_state(self) -> tuple[float, np.ndarray]:
        poses = np.asarray(self.model.get_link_poses(self.data)).reshape(-1, 7)
        R = np.asarray(self.model.get_link_rotation_mats(self.data)).reshape(-1, 3, 3)[self.trunk_link]
        g = R.T @ np.array([0.0, 0.0, -1.0])
        return float(poses[self.trunk_link, 2]), g[:2]


# ----------------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------------
def run_drop(bam_params: dict, tree_names: list[str], kp_tree: np.ndarray) -> dict:
    xml = scene_paths(DEFAULT_MOZI_RL, anchor=False)
    mj = MuJoCoSide(xml, bam_params, kp_tree, tree_names)
    mx = MotrixSide(xml, bam_params, kp_tree, tree_names)
    n = len(tree_names)
    z_start = np.array([0.0, 0.0, DROP_HEIGHT])

    variants = {}
    for mode in ("passive", "bam_hold"):
        traces = {}
        for name, side in (("mujoco", mj), ("motrixsim", mx)):
            side.set_state(np.zeros(n), z_start)
            side.bam.reset(np.zeros(n))
            zs, gs = [], []
            for k in range(500):  # 2 s @ 250 Hz
                if mode == "bam_hold":
                    side.apply_bam(np.zeros(n))
                else:
                    side.apply_passive(side.bam.friction_base)
                side.step()
                if k % DECIMATION == 0:
                    z, g = side.trunk_state()
                    zs.append(z)
                    gs.append(g)
            traces[name] = (np.array(zs), np.array(gs))
        dz = np.abs(traces["mujoco"][0] - traces["motrixsim"][0])
        dg = np.abs(traces["mujoco"][1] - traces["motrixsim"][1])
        variants[mode] = {
            "trunk_z_max_diff_m": float(dz.max()),
            "grav_xy_max_diff": float(dg.max()),
            "z_final_mujoco": float(traces["mujoco"][0][-1]),
            "z_final_motrixsim": float(traces["motrixsim"][0][-1]),
            "pass_height_001": bool(dz.max() <= 0.01),
            "pass_grav_005": bool(dg.max() <= 0.05),
        }
    return variants


def run_openloop(bam_params: dict, tree_names: list[str], kp_tree: np.ndarray,
                 ranges: dict[str, tuple[float, float]]) -> dict:
    xml = scene_paths(DEFAULT_MOZI_RL, anchor=True)
    n = len(tree_names)
    lo = np.array([ranges[x][0] for x in tree_names])
    hi = np.array([ranges[x][1] for x in tree_names])
    centers = (lo + hi) / 2
    amps = np.minimum(0.3, 0.4 * (hi - lo) / 2)

    def target_at(t: float) -> np.ndarray:
        if t < 1.0:
            return centers.copy()
        if t < 3.0:
            return centers + amps
        if t < 5.0:
            return np.clip(centers - amps, lo, hi)
        return centers + amps * np.sin(2 * math.pi * 0.5 * (t - 5.0))

    mj_sim = MuJoCoSide(xml, bam_params, kp_tree, tree_names, friction_mode="simplified")
    mj_sim.set_gravity(np.zeros(3))
    mx = MotrixSide(xml, bam_params, kp_tree, tree_names, friction_mode="simplified")
    mx.set_gravity(np.zeros(3))

    traces = {}
    for name, side in (("mujoco", mj_sim), ("motrixsim", mx)):
        side.set_state(centers, None)
        side.bam.reset(centers)
        rec = []
        for k in range(2000):  # 8 s @ 250 Hz
            side.apply_bam(target_at(k * SUBSTEP))
            side.step()
            if k % DECIMATION == 0:
                rec.append(side.q_tree())
        traces[name] = np.array(rec)

    diff = np.abs(traces["mujoco"] - traces["motrixsim"])
    rms = np.sqrt((diff ** 2).mean(axis=0))
    result = {
        "simplified": {
            "per_joint_rms_rad": rms.round(5).tolist(),
            "per_joint_max_rad": diff.max(axis=0).round(5).tolist(),
            "worst_joint": tree_names[int(np.argmax(rms))],
            "overall_rms_rad": float(np.sqrt((diff ** 2).mean())),
            "overall_max_rad": float(diff.max()),
            "pass_rms_003": bool(rms.max() <= 0.03),
            "pass_max_010": bool(diff.max() <= 0.10),
        }
    }

    # Friction-model gap on the MuJoCo side alone (exact vs simplified law).
    mj_ex = MuJoCoSide(xml, bam_params, kp_tree, tree_names, friction_mode="exact")
    mj_ex.set_gravity(np.zeros(3))
    mj_ex.set_state(centers, None)
    mj_ex.bam.reset(centers)
    rec = []
    for k in range(2000):
        mj_ex.apply_bam(target_at(k * SUBSTEP))
        mj_ex.step()
        if k % DECIMATION == 0:
            rec.append(mj_ex.q_tree())
    gap = np.abs(np.array(rec) - traces["mujoco"])
    result["friction_model_gap_mujoco"] = {
        "overall_rms_rad": float(np.sqrt((gap ** 2).mean())),
        "overall_max_rad": float(gap.max()),
        "note": "MuJoCo exact friction vs simplified friction (no acceptance line)",
    }
    return result


def main() -> None:
    global DEFAULT_MOZI_RL
    ap = argparse.ArgumentParser()
    ap.add_argument("--mozi-rl", type=Path, default=DEFAULT_MOZI_RL)
    ap.add_argument("--out", type=Path, default=HERE / "results" / "gate_a.json")
    args = ap.parse_args()

    DEFAULT_MOZI_RL = args.mozi_rl

    import mujoco

    from bam_servo import graded_kp_tree, load_bam

    bam_params = load_bam(args.mozi_rl / "bam" / "hd1910M.json")
    raw = mujoco.MjModel.from_xml_path(str(args.mozi_rl / "model" / "mjcf" / "robot_moziv1.1.xml"))
    tree_names = [raw.joint(i).name for i in range(raw.njnt)
                  if raw.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE]
    ranges = {
        raw.joint(i).name: (float(raw.jnt_range[i][0]), float(raw.jnt_range[i][1]))
        for i in range(raw.njnt) if raw.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE
    }
    kp_tree = graded_kp_tree(tree_names)

    t0 = time.time()
    report: dict = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "tree_joint_names": tree_names,
        "engines": {"mujoco": mujoco.__version__, "motrixsim": "1.0.0"},
    }

    print("== A1 drop test (2 s @ 250 Hz, release height 0.30 m) ==")
    report["drop"] = run_drop(bam_params, tree_names, kp_tree)
    for mode, r in report["drop"].items():
        print(f"  [{mode}] dz_max {r['trunk_z_max_diff_m']*1000:7.2f} mm (<=10) "
              f"{'PASS' if r['pass_height_001'] else 'FAIL'} | "
              f"dgrav_max {r['grav_xy_max_diff']:.4f} (<=0.05) "
              f"{'PASS' if r['pass_grav_005'] else 'FAIL'} | "
              f"z_end mj {r['z_final_mujoco']:.4f} mx {r['z_final_motrixsim']:.4f}")

    print("== A2 open-loop actuator (anchored, zero-g, 8 s) ==")
    report["openloop"] = run_openloop(bam_params, tree_names, kp_tree, ranges)
    r = report["openloop"]["simplified"]
    print(f"  simplified friction: RMS {r['overall_rms_rad']:.4f} rad (<=0.03) "
          f"{'PASS' if r['pass_rms_003'] else 'FAIL'} | "
          f"max {r['overall_max_rad']:.4f} rad (<=0.10) "
          f"{'PASS' if r['pass_max_010'] else 'FAIL'} | worst {r['worst_joint']}")
    g = report["openloop"]["friction_model_gap_mujoco"]
    print(f"  friction model gap (MuJoCo exact vs simplified): "
          f"RMS {g['overall_rms_rad']:.4f} rad, max {g['overall_max_rad']:.4f} rad")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"report: {args.out} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
