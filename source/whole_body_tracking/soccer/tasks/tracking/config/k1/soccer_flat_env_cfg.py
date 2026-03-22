import math

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg
from isaaclab.utils import configclass

from soccer.assets import ASSET_DIR
from soccer.tasks.tracking import mdp
from soccer.tasks.tracking.tracking_env_cfg import MySceneCfg

from .flat_env_cfg import (
    K1_ANCHOR_BODY_NAME,
    K1_DEFAULT_KICK_LEG,
    K1_FOOT_BODY_NAMES,
    K1_HAND_BODY_NAMES,
    K1_REFERENCE_BODY_NAME,
    K1_REWARD_BODY_NAMES,
    K1FlatEnvCfg,
)

SOCCER_BALL_RADIUS = 0.11
SOCCER_ASSET_PATH = f"{ASSET_DIR}/soccer/soccer.usda"
K1_CONTACT_FORCE_THRESHOLD = 5.0
K1_BALL_SPEED_THRESHOLD = 0.35
K1_BALL_FORWARD_OFFSET = 0.14
K1_BALL_LATERAL_OFFSET = 0.0
K1_TERRAIN_STAGE1_POSE_RANGE = {
    "x": (-0.01, 0.01),
    "y": (-0.01, 0.01),
    "z": (-0.005, 0.005),
    "roll": (-0.03, 0.03),
    "pitch": (-0.03, 0.03),
    "yaw": (-0.05, 0.05),
}
K1_ZERO_VELOCITY_RANGE = {
    "x": (0.0, 0.0),
    "y": (0.0, 0.0),
    "z": (0.0, 0.0),
    "roll": (0.0, 0.0),
    "pitch": (0.0, 0.0),
    "yaw": (0.0, 0.0),
}
K1_FIXED_BALL_OFFSET_CFG = {
    "radius": (0.0, 0.0),
    "arc_angle": 0.0,
    "height": SOCCER_BALL_RADIUS,
}
K1_RANDOM_BALL_OFFSET_CFG = {
    "radius": (-0.04, 0.08),
    "arc_angle": math.pi / 12,
    "height": SOCCER_BALL_RADIUS,
}


def _apply_soccer_obs(cfg):
    cfg.observations.policy.target_point_pos = ObsTerm(
        func=mdp.constant_target_point_pos,
        params={"command_name": "motion"},
    )
    cfg.observations.critic.target_point_pos = ObsTerm(
        func=mdp.constant_target_point_pos,
        params={"command_name": "motion"},
    )
    cfg.observations.policy.target_destination_pos_local = ObsTerm(
        func=mdp.target_destination_pos_local,
        params={"command_name": "motion"},
    )
    cfg.observations.critic.target_destination_pos_local = ObsTerm(
        func=mdp.target_destination_pos_local,
        params={"command_name": "motion"},
    )


def _apply_soccer_scene(cfg):
    cfg.scene.soccer_ball = cfg.scene.soccer_ball.replace(prim_path="{ENV_REGEX_NS}/SoccerBall")
    cfg.scene.soccer_ball.init_state.pos = (0.0, 0.0, SOCCER_BALL_RADIUS)
    cfg.commands.motion.mirror_destination_lateral_with_kick_leg = True

    cfg.commands.motion.target_point_marker_cfg = VisualizationMarkersCfg(
        prim_path="/World/Visuals/TargetPoint",
        markers={
            "target_sphere": sim_utils.SphereCfg(
                radius=SOCCER_BALL_RADIUS,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0)),
            ),
        },
    )
    cfg.commands.motion.target_destination_marker_cfg = VisualizationMarkersCfg(
        prim_path="/World/Visuals/PostKickTarget",
        markers={
            "destination_sphere": sim_utils.SphereCfg(
                radius=SOCCER_BALL_RADIUS,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
            ),
        },
    )


def _apply_k1_ball_placement(cfg, randomized: bool):
    cfg.commands.motion.soccer_ball_placement_mode = "kick_foot"
    cfg.commands.motion.kick_foot_body_names = {
        "left": K1_FOOT_BODY_NAMES[0],
        "right": K1_FOOT_BODY_NAMES[1],
    }
    cfg.commands.motion.soccer_ball_nominal_forward_offset = K1_BALL_FORWARD_OFFSET
    cfg.commands.motion.soccer_ball_nominal_lateral_offset = K1_BALL_LATERAL_OFFSET
    cfg.commands.motion.curve_offset_range = dict(K1_RANDOM_BALL_OFFSET_CFG if randomized else K1_FIXED_BALL_OFFSET_CFG)


def _apply_k1_mimic_tracking_rewards(cfg):
    cfg.rewards.motion_global_anchor_pos.weight = 0.5
    cfg.rewards.motion_global_anchor_ori.weight = 0.5
    cfg.rewards.action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-1.5)
    cfg.rewards.undesired_contacts.weight = -10.0

    cfg.rewards.motion_foot_ori = RewTerm(
        func=mdp.motion_relative_body_orientation_error_exp,
        weight=20.0,
        params={
            "command_name": "motion",
            "std": 0.2,
            "body_names": list(K1_FOOT_BODY_NAMES),
        },
    )
    cfg.rewards.motion_foot_pos = RewTerm(
        func=mdp.motion_relative_body_position_error_exp,
        weight=35.0,
        params={
            "command_name": "motion",
            "std": 0.2,
            "body_names": list(K1_FOOT_BODY_NAMES),
        },
    )
    cfg.rewards.motion_hand_ori = RewTerm(
        func=mdp.motion_relative_body_orientation_error_exp,
        weight=5.0,
        params={
            "command_name": "motion",
            "std": 0.2,
            "body_names": list(K1_HAND_BODY_NAMES),
        },
    )
    cfg.rewards.motion_hand_pos = RewTerm(
        func=mdp.motion_relative_body_position_error_exp,
        weight=10.0,
        params={
            "command_name": "motion",
            "std": 0.2,
            "body_names": list(K1_HAND_BODY_NAMES),
        },
    )
    cfg.rewards.motion_trunk_ori = RewTerm(
        func=mdp.motion_relative_body_orientation_error_exp,
        weight=30.0,
        params={
            "command_name": "motion",
            "std": 0.2,
            "body_names": [K1_REFERENCE_BODY_NAME],
        },
    )
    cfg.rewards.motion_trunk_pos = RewTerm(
        func=mdp.motion_relative_body_position_error_exp,
        weight=20.0,
        params={
            "command_name": "motion",
            "std": 0.2,
            "body_names": [K1_REFERENCE_BODY_NAME],
        },
    )
    cfg.rewards.motion_trunk_ang_vel = RewTerm(
        func=mdp.motion_global_body_angular_velocity_error_exp,
        weight=5.0,
        params={
            "command_name": "motion",
            "std": 3.14,
            "body_names": [K1_REFERENCE_BODY_NAME],
        },
    )


@configclass
class K1FlatSoccerSceneCfg(MySceneCfg):
    def __post_init__(self):
        super().__post_init__()
        self.terrain.physics_material = self.terrain.physics_material.replace(restitution=0.8)

    soccer_ball = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/SoccerBall",
        spawn=sim_utils.UsdFileCfg(
            usd_path=SOCCER_ASSET_PATH,
            activate_contact_sensors=True,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.7, 0.0, SOCCER_BALL_RADIUS)),
    )
    soccer_ball_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/SoccerBall",
        history_length=3,
        track_air_time=False,
        force_threshold=0.0,
        debug_vis=False,
    )


@configclass
class K1TerrainEnvCfg(K1FlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.class_type = mdp.commands_multi_motion_soccer.MotionCommand
        self.commands.motion.anchor_body_name = K1_ANCHOR_BODY_NAME
        self.commands.motion.reference_body_name = K1_REFERENCE_BODY_NAME
        self.commands.motion.default_kick_leg = K1_DEFAULT_KICK_LEG
        self.terminations.anchor_pos_z = DoneTerm(
            func=mdp.bad_anchor_pos_z_only,
            params={"command_name": "motion", "threshold": 0.22},
        )
        self.terminations.anchor_ori = DoneTerm(
            func=mdp.bad_anchor_ori,
            params={"asset_cfg": SceneEntityCfg("robot"), "command_name": "motion", "threshold": 0.8},
        )
        self.terminations.ee_body_pos = DoneTerm(
            func=mdp.bad_motion_body_pos_z_only,
            params={
                "command_name": "motion",
                "threshold": 0.25,
                "body_names": K1_HAND_BODY_NAMES + K1_FOOT_BODY_NAMES,
            },
        )

        rough_terrains_cfg = TerrainGeneratorCfg(
            curriculum=False,
            size=(10.0, 10.0),
            border_width=20.0,
            num_rows=5,
            num_cols=10,
            horizontal_scale=0.1,
            vertical_scale=0.005,
            slope_threshold=0.75,
            use_cache=False,
            sub_terrains={
                "nearly_flat": terrain_gen.HfRandomUniformTerrainCfg(
                    proportion=0.8,
                    noise_range=(0.0, 0.005),
                    noise_step=0.005,
                    border_width=0.25,
                ),
                "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
                    proportion=0.2,
                    noise_range=(-0.015, 0.015),
                    noise_step=0.005,
                    border_width=0.25,
                )
            },
        )

        self.scene.terrain = TerrainImporterCfg(
            prim_path="/World/ground",
            terrain_type="generator",
            terrain_generator=rough_terrains_cfg,
        )


@configclass
class K1TerrainMotionEnvCfg(K1TerrainEnvCfg):
    scene: K1FlatSoccerSceneCfg = K1FlatSoccerSceneCfg(num_envs=4096, env_spacing=2.5)

    def __post_init__(self):
        super().__post_init__()
        _apply_soccer_obs(self)
        _apply_soccer_scene(self)
        _apply_k1_ball_placement(self, randomized=False)
        _apply_k1_mimic_tracking_rewards(self)
        self.commands.motion.use_uniform_sampling = True
        self.commands.motion.pose_range = dict(K1_TERRAIN_STAGE1_POSE_RANGE)
        self.commands.motion.velocity_range = dict(K1_ZERO_VELOCITY_RANGE)
        self.commands.motion.joint_position_range = (-0.02, 0.02)
        self.events.physics_material.params["static_friction_range"] = (0.3, 0.6)
        self.events.physics_material.params["dynamic_friction_range"] = (0.3, 0.6)
        self.events.push_robot.params["velocity_range"] = dict(K1_ZERO_VELOCITY_RANGE)
        self.terminations.anchor_pos_z.params["threshold"] = 0.28
        self.terminations.ee_body_pos.params["threshold"] = 10.0
        self.terminations.ee_body_pos.params["body_names"] = list(K1_HAND_BODY_NAMES)


@configclass
class K1FlatMotionEnvCfg(K1FlatEnvCfg):
    scene: K1FlatSoccerSceneCfg = K1FlatSoccerSceneCfg(num_envs=4096, env_spacing=2.5)

    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.class_type = mdp.commands_multi_motion_soccer.MotionCommand
        self.commands.motion.anchor_body_name = K1_ANCHOR_BODY_NAME
        self.commands.motion.reference_body_name = K1_REFERENCE_BODY_NAME
        self.commands.motion.default_kick_leg = K1_DEFAULT_KICK_LEG
        _apply_soccer_obs(self)
        _apply_soccer_scene(self)
        _apply_k1_ball_placement(self, randomized=False)
        # Relax terminations for kick stages (aligned with booster_train)
        self.terminations.anchor_pos_z.params["threshold"] = 0.40
        self.terminations.anchor_ori.params["threshold"] = 1.2
        self.terminations.ee_body_pos.params["threshold"] = 10.0
        self.terminations.ee_body_pos.params["body_names"] = list(K1_HAND_BODY_NAMES)


@configclass
class K1FlatProximityEnvCfg(K1FlatMotionEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.foot_cfg = SceneEntityCfg("robot", body_names=K1_FOOT_BODY_NAMES)
        # Ball-conditioned stages should always start from frame 0 of the kick motion.
        self.commands.motion.use_uniform_sampling = True
        # Stage 2 is already hard enough without external pushes.
        self.events.push_robot = None
        _apply_k1_ball_placement(self, randomized=True)

        self.rewards.foot_distance = RewTerm(
            func=mdp.foot_distance,
            weight=0.2,
            params={
                "threshold": 0.18,
                "std": 0.5,
                "foot_cfg": self.foot_cfg,
            },
        )
        self.rewards.target_point_proximity = RewTerm(
            func=mdp.target_point_proximity,
            weight=1.0,
            params={"std": 4.0, "command_name": "motion"},
        )
        self.rewards.motion_global_anchor_pos = RewTerm(
            func=mdp.motion_global_anchor_position_error_exp,
            weight=0.0,
            params={"command_name": "motion", "std": 0.3},
        )
        self.rewards.motion_global_anchor_ori = RewTerm(
            func=mdp.motion_global_anchor_orientation_error_exp,
            weight=1.0,
            params={"command_name": "motion", "std": 0.4},
        )
        self.rewards.pelvis_orientation = RewTerm(
            func=mdp.pelvis_orientation,
            weight=-0.8,
            params={"command_name": "motion"},
        )
        self.rewards.motion_body_pos = RewTerm(
            func=mdp.motion_relative_body_position_error_exp,
            weight=1.0,
            params={
                "command_name": "motion",
                "std": 0.3,
                "body_names": list(K1_REWARD_BODY_NAMES),
            },
        )
        self.rewards.motion_body_ori = RewTerm(
            func=mdp.motion_relative_body_orientation_error_exp,
            weight=1.0,
            params={
                "command_name": "motion",
                "std": 0.4,
                "body_names": list(K1_REWARD_BODY_NAMES),
            },
        )
        self.rewards.motion_foot_pos = RewTerm(
            func=mdp.motion_relative_foot_position_error_exp,
            weight=1.0,
            params={
                "command_name": "motion",
                "std": 0.3,
                "foot_body_names": list(K1_FOOT_BODY_NAMES),
            },
        )


@configclass
class K1FlatKickEnvCfg(K1FlatProximityEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # Give the policy a small recovery margin after impact so post-kick
        # stability rewards can shape behavior instead of ending the episode immediately.
        self.terminations.anchor_pos_z.params["threshold"] = 0.48

        self.rewards.target_point_contact = RewTerm(
            func=mdp.target_point_contact,
            weight=15.0,
            params={
                "command_name": "motion",
                "ball_sensor_name": "soccer_ball_contact",
                "horizontal_force_threshold": K1_CONTACT_FORCE_THRESHOLD,
                "foot_cfg": self.foot_cfg,
            },
        )
        self.rewards.sideways_kick = RewTerm(
            func=mdp.sideways_kick,
            weight=15.0,
            params={
                "command_name": "motion",
                "ball_sensor_name": "soccer_ball_contact",
                "horizontal_force_threshold": K1_CONTACT_FORCE_THRESHOLD,
                "foot_cfg": self.foot_cfg,
            },
        )
        self.rewards.ball_velocity_direction_alignment = RewTerm(
            func=mdp.ball_velocity_direction_alignment,
            weight=80.0,
            params={
                "command_name": "motion",
                "std": 0.8,
                "velocity_threshold": K1_BALL_SPEED_THRESHOLD,
                "ball_sensor_name": "soccer_ball_contact",
                "horizontal_force_threshold": K1_CONTACT_FORCE_THRESHOLD,
                "foot_cfg": self.foot_cfg,
            },
        )
        self.rewards.ball_speed_reward = RewTerm(
            func=mdp.ball_speed_reward,
            weight=10.0,
            params={
                "command_name": "motion",
                "std": 1.0,
                "velocity_threshold": K1_BALL_SPEED_THRESHOLD,
                "ball_sensor_name": "soccer_ball_contact",
                "horizontal_force_threshold": K1_CONTACT_FORCE_THRESHOLD,
                "foot_cfg": self.foot_cfg,
            },
        )
        self.rewards.ball_z_speed_penalty_reward = RewTerm(
            func=mdp.ball_z_speed_penalty_reward,
            weight=-0.0,
            params={
                "command_name": "motion",
                "std": 3.0,
                "velocity_threshold": K1_BALL_SPEED_THRESHOLD,
            },
        )
        self.rewards.post_kick_anchor_height_stability = RewTerm(
            func=mdp.post_kick_anchor_height_stability,
            weight=12.0,
            params={
                "command_name": "motion",
                "std": 0.10,
            },
        )
        self.rewards.post_kick_reference_upright_stability = RewTerm(
            func=mdp.post_kick_reference_upright_stability,
            weight=8.0,
            params={
                "command_name": "motion",
                "std": 0.30,
            },
        )


@configclass
class K1FlatKickMovingEnvCfg(K1FlatKickEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.enable_soccer_ball_init_vel = True
        self.commands.motion.soccer_ball_init_lin_vel_range = {
            "x": (-0.2, 0.2),
            "y": (-0.2, 0.2),
            "z": (0.0, 0.0),
        }


@configclass
class K1FlatSoccerBlindEnvCfg(K1FlatKickEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.blind_distance_min_range = (0.2, 0.7)
        self.commands.motion.blind_distance_max_range = (1.5, 2.2)

        self.observations.policy.target_point_pos = ObsTerm(
            func=mdp.blind_zone_target_point_pos,
            params={"command_name": "motion"},
        )
        self.observations.critic.target_point_pos = ObsTerm(
            func=mdp.blind_zone_target_point_pos,
            params={"command_name": "motion"},
        )


@configclass
class K1FlatSuperSoccerEnvCfg(K1FlatKickEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.motion_anchor_pos_b = ObsTerm(
            func=mdp.motion_anchor_pos_b,
            params={"command_name": "motion"},
        )
        self.observations.policy.motion_anchor_ori_b = ObsTerm(
            func=mdp.motion_anchor_ori_b,
            params={"command_name": "motion"},
        )
        self.observations.policy.body_pos = ObsTerm(
            func=mdp.robot_body_pos_b,
            params={"command_name": "motion"},
        )
        self.observations.policy.body_ori = ObsTerm(
            func=mdp.robot_body_ori_b,
            params={"command_name": "motion"},
        )
        self.observations.policy.base_lin_vel = ObsTerm(func=mdp.base_lin_vel)

        self.observations.critic.projected_gravity = ObsTerm(func=mdp.projected_gravity)
        self.observations.critic.motion_ref_ang_vel = ObsTerm(
            func=mdp.motion_anchor_ang_vel,
            params={"command_name": "motion"},
        )


@configclass
class K1FlatSoccerStudentEnvCfg(K1FlatKickEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        student_obs = self.observations.policy.copy()
        student_obs.target_point_pos = ObsTerm(
            func=mdp.target_point_pos_first_frame,
            params={"command_name": "motion"},
        )
        self.observations.StudentPolicyCfg = student_obs

        student_obs.target_destination_pos_local = ObsTerm(
            func=mdp.target_destination_pos_local_first_frame,
            params={"command_name": "motion"},
        )
