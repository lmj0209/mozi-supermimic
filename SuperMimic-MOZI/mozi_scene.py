"""Shared MOZI scene construction for Sim2Sim parity.

Both engines (MuJoCo and MotrixSim) load the SAME generated XML file, removing
scene-construction differences as a divergence source. The edits mirror
mozi_rl ``tools/sim2sim.py::build_mozi_model`` (upstream commit db66e77):

- option: timestep 0.004 s, implicitfast integrator, 20 solver iterations
- floor plane: condim 4, friction [0.8, 0.01, 0.0001]
- every collision geom: friction [0.8, 0.01, 0.0001], condim 4
- foot geoms: renamed {left,right}_sole_collision, solref (0.01, 0.7), priority 1
- parent/grandparent self-contact excludes
- 19 target actuators: pure torque motors (gear 1), force-limited to +/-8*kt/R
- 19 target joints: BAM armature, zero damping/frictionloss (BAM writes these
  per substep at runtime), stiff friction constraints

Upstream: mozi_rl (MIT), ZhibanpandaRobot/mozi_rl @ db66e77.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

FOOT_BODIES = ("foot", "foot_2")  # right foot is "foot" in the upstream MJCF.
DT = 0.004  # 250 Hz physics.


def load_bam_params(bam_json: Path) -> dict:
    return json.loads(Path(bam_json).read_text(encoding="utf-8"))


def build_scene_xml(
    robot_xml: Path,
    bam_json: Path,
    out_path: Path,
    *,
    timestep: float = DT,
    anchor_trunk: bool = False,
) -> Path:
    """Generate the shared scene XML and return its path.

    ``out_path`` may live anywhere: the mesh directory is absolutized against
    the source MJCF before export, so relative mesh references keep working.
    ``anchor_trunk=True`` removes the trunk free joint (open-loop actuator
    test: robot rigidly fixed in the air, identical in both engines).
    """
    import mujoco

    robot_xml = Path(robot_xml)
    out_path = Path(out_path)
    bam = load_bam_params(bam_json)

    spec = mujoco.MjSpec.from_file(str(robot_xml))
    spec.option.timestep = timestep
    spec.option.iterations = 20
    spec.option.ls_iterations = 10
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

    # Absolutize asset paths so the exported XML works from any directory.
    compiler = spec.compiler
    if compiler is not None:
        for key in ("meshdir", "texturedir", "assetdir"):
            rel = getattr(compiler, key, None)
            if rel:
                setattr(compiler, key, str((robot_xml.parent / rel).resolve()))

    # Floor: no texture/material (visual only) to minimise importer surface.
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0.0, 0.0, 0.05],
        condim=4,
        friction=[0.8, 0.01, 0.0001],
        rgba=[0.82, 0.84, 0.86, 1.0],
    )
    spec.worldbody.add_light(pos=[0.0, -1.2, 2.2], dir=[0.0, 0.4, -1.0])

    # Name anonymous collision geoms deterministically (friction writes later
    # address geoms by name, following the G1 contract-recovery pattern).
    unnamed = 0
    for body in spec.bodies:
        for i, geom in enumerate(body.geoms):
            if not geom.name:
                geom.name = f"{body.name or 'world'}_geom_{i:02d}_{unnamed:03d}"
                unnamed += 1

    # Training contact configuration on every collision geom.
    for body in spec.bodies:
        for geom in body.geoms:
            if geom.contype or geom.conaffinity:
                geom.friction = [0.8, 0.01, 0.0001]
                geom.condim = 4
                if body.name in FOOT_BODIES:
                    side = "right" if body.name == "foot" else "left"
                    geom.name = f"{side}_sole_collision"
                    geom.solref = [0.01, 0.7]
                    geom.priority = 1

    # Exclude parent and grandparent self-contacts.
    existing = {tuple(sorted((ex.bodyname1, ex.bodyname2))) for ex in spec.excludes}
    bodies = {b.name: b for b in spec.bodies}
    for body in spec.bodies:
        if body.name == "world":
            continue
        parent = body.parent
        for _ in range(2):
            if parent is None or parent.name not in bodies or parent.name == "world":
                break
            pair = tuple(sorted((body.name, parent.name)))
            if pair not in existing:
                spec.add_exclude(bodyname1=pair[0], bodyname2=pair[1])
                existing.add(pair)
            parent = parent.parent

    # Torque motors with symmetric BAM force limits on the 19 target joints.
    tree_joint_names = tuple(j.name for j in spec.joints if j.type == mujoco.mjtJoint.mjJNT_HINGE)
    force_limit = 8.0 * float(bam["kt"]) / float(bam["R"])
    armature = float(bam["armature"])
    viscous = float(bam["friction_viscous"])  # constant: bake into the XML once
    target_set = set(tree_joint_names)

    if anchor_trunk:
        free = [j for j in spec.joints if j.name == "trunk_freejoint"]
        if not free:
            raise ValueError("trunk_freejoint not found for anchoring")
        spec.delete(free[0])
        # The raw MJCF trunk pos is the origin (the free joint carried the
        # world pose). With the joint gone the body becomes static: lift it
        # clear of the floor so the open-loop test has no contacts.
        trunk = [b for b in spec.bodies if b.name == "trunk"][0]
        trunk.pos = [float(trunk.pos[0]), float(trunk.pos[1]), float(trunk.pos[2]) + 0.5]

    for mjact in spec.actuators:
        tgt = mjact.target
        tgt_name = tgt.name if hasattr(tgt, "name") else str(tgt)
        if tgt_name in target_set:
            mjact.set_to_motor()
            mjact.forcelimited = True
            mjact.forcerange = (-force_limit, force_limit)
            mjact.gear = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    for joint in spec.joints:
        if joint.name in target_set:
            joint.armature = armature
            joint.damping = np.array([viscous, 0.0, 0.0])
            joint.frictionloss = 0.0
            joint.solref_friction = [-50000.0, -200.0]
            joint.solimp_friction = [0.99, 0.9999, 0.001, 0.5, 2.0]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(spec.to_xml(), encoding="utf-8")
    return out_path


def hinge_joint_names(model) -> list[str]:
    """Hinge joint names in engine tree order (works for both engines' models)."""
    import mujoco

    names = []
    for i in range(model.njnt):
        if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE:
            names.append(model.joint(i).name)
    return names
