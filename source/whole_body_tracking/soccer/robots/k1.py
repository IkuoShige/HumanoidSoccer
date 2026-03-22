from __future__ import annotations

import pathlib

import isaaclab.sim as sim_utils
from isaaclab.assets.articulation import ArticulationCfg

from soccer.robots.actuator import DelayedImplicitActuatorCfg

try:
    from booster_assets import BOOSTER_ASSETS_DIR
except ImportError:
    BOOSTER_ASSETS_DIR = str(pathlib.Path(__file__).resolve().parents[5] / "booster_assets")


ARMATURE_6416 = 0.095625
ARMATURE_4310 = 0.0282528
ARMATURE_6408 = 0.0478125
ARMATURE_4315 = 0.0339552
ARMATURE_ROB_14 = 0.001

STIFFNESS_6416 = 80.0
STIFFNESS_4310 = 80.0
STIFFNESS_6408 = 80.0
STIFFNESS_4315 = 80.0
STIFFNESS_ROB_14 = 4.0

DAMPING_6416 = 2.0
DAMPING_4310 = 2.0
DAMPING_6408 = 2.0
DAMPING_4315 = 2.0
DAMPING_ROB_14 = 1.0


BOOSTER_K1_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        fix_base=False,
        replace_cylinders_with_capsules=False,
        asset_path=f"{BOOSTER_ASSETS_DIR}/robots/K1/K1_22dof.urdf",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.57),
        joint_pos={
            "Left_Shoulder_Roll": -1.3,
            "Right_Shoulder_Roll": 1.3,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "legs": DelayedImplicitActuatorCfg(
            max_delay=8,
            min_delay=2,
            joint_names_expr=[
                ".*_Hip_Pitch",
                ".*_Hip_Roll",
                ".*_Hip_Yaw",
                ".*_Knee_Pitch",
            ],
            effort_limit_sim={
                ".*_Hip_Pitch": 30.0,
                ".*_Hip_Roll": 35.0,
                ".*_Hip_Yaw": 20.0,
                ".*_Knee_Pitch": 40.0,
            },
            velocity_limit_sim={
                ".*_Hip_Pitch": 8.0,
                ".*_Hip_Roll": 12.9,
                ".*_Hip_Yaw": 18.0,
                ".*_Knee_Pitch": 12.5,
            },
            stiffness={
                ".*_Hip_Pitch": STIFFNESS_6408,
                ".*_Hip_Roll": STIFFNESS_4315,
                ".*_Hip_Yaw": STIFFNESS_4310,
                ".*_Knee_Pitch": STIFFNESS_6416,
            },
            damping={
                ".*_Hip_Pitch": DAMPING_6408,
                ".*_Hip_Roll": DAMPING_4315,
                ".*_Hip_Yaw": DAMPING_4310,
                ".*_Knee_Pitch": DAMPING_6416,
            },
            armature={
                ".*_Hip_Pitch": ARMATURE_6408,
                ".*_Hip_Roll": ARMATURE_4315,
                ".*_Hip_Yaw": ARMATURE_4310,
                ".*_Knee_Pitch": ARMATURE_6416,
            },
        ),
        "feet": DelayedImplicitActuatorCfg(
            max_delay=8,
            min_delay=2,
            effort_limit_sim=20.0,
            velocity_limit_sim=18.0,
            joint_names_expr=[".*_Ankle_Pitch", ".*_Ankle_Roll"],
            stiffness=30.0,
            damping=2.0,
            armature=2.0 * ARMATURE_4310,
        ),
        "arms": DelayedImplicitActuatorCfg(
            max_delay=8,
            min_delay=2,
            joint_names_expr=[
                ".*_Shoulder_Pitch",
                ".*_Shoulder_Roll",
                ".*_Elbow_Pitch",
                ".*_Elbow_Yaw",
            ],
            effort_limit_sim={
                ".*_Shoulder_Pitch": 14.0,
                ".*_Shoulder_Roll": 14.0,
                ".*_Elbow_Pitch": 14.0,
                ".*_Elbow_Yaw": 14.0,
            },
            velocity_limit_sim={
                ".*_Shoulder_Pitch": 18.0,
                ".*_Shoulder_Roll": 18.0,
                ".*_Elbow_Pitch": 18.0,
                ".*_Elbow_Yaw": 18.0,
            },
            stiffness={
                ".*_Shoulder_Pitch": STIFFNESS_ROB_14,
                ".*_Shoulder_Roll": STIFFNESS_ROB_14,
                ".*_Elbow_Pitch": STIFFNESS_ROB_14,
                ".*_Elbow_Yaw": STIFFNESS_ROB_14,
            },
            damping={
                ".*_Shoulder_Pitch": DAMPING_ROB_14,
                ".*_Shoulder_Roll": DAMPING_ROB_14,
                ".*_Elbow_Pitch": DAMPING_ROB_14,
                ".*_Elbow_Yaw": DAMPING_ROB_14,
            },
            armature={
                ".*_Shoulder_Pitch": ARMATURE_ROB_14,
                ".*_Shoulder_Roll": ARMATURE_ROB_14,
                ".*_Elbow_Pitch": ARMATURE_ROB_14,
                ".*_Elbow_Yaw": ARMATURE_ROB_14,
            },
        ),
        "head": DelayedImplicitActuatorCfg(
            max_delay=8,
            min_delay=2,
            joint_names_expr=[".*Head.*"],
            effort_limit_sim=6.0,
            velocity_limit_sim=20.0,
            stiffness=4.0,
            damping=1.0,
            armature=0.001,
        ),
    },
)

K1_ACTION_SCALE = {}
for actuator in BOOSTER_K1_CFG.actuators.values():
    effort = actuator.effort_limit_sim
    stiffness = actuator.stiffness
    names = actuator.joint_names_expr
    if not isinstance(effort, dict):
        effort = {name: effort for name in names}
    if not isinstance(stiffness, dict):
        stiffness = {name: stiffness for name in names}
    for name in names:
        if name in effort and name in stiffness and stiffness[name]:
            K1_ACTION_SCALE[name] = 0.25 * effort[name] / stiffness[name]
