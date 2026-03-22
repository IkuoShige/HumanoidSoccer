from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from soccer.robots.k1 import BOOSTER_K1_CFG, K1_ACTION_SCALE
from soccer.tasks.tracking.config.k1.agents.rsl_rl_ppo_cfg import LOW_FREQ_SCALE
from soccer.tasks.tracking.mdp import commands_multi_motion as motion_cmds
from soccer.tasks.tracking.tracking_env_cfg import TrackingEnvCfg

K1_ANCHOR_BODY_NAME = "Trunk"
K1_REFERENCE_BODY_NAME = "Trunk"
K1_DEFAULT_KICK_LEG = "right"

K1_FOOT_BODY_NAMES = ["left_foot_link", "right_foot_link"]
K1_HAND_BODY_NAMES = ["left_hand_link", "right_hand_link"]
K1_TERMINATION_BODY_NAMES = K1_HAND_BODY_NAMES + K1_FOOT_BODY_NAMES
K1_TRACK_BODY_NAMES = [
    "Trunk",
    "Head_2",
    "Left_Hip_Roll",
    "Left_Shank",
    "left_foot_link",
    "Right_Hip_Roll",
    "Right_Shank",
    "right_foot_link",
    "Left_Arm_2",
    "Left_Arm_3",
    "left_hand_link",
    "Right_Arm_2",
    "Right_Arm_3",
    "right_hand_link",
]
K1_REWARD_BODY_NAMES = [name for name in K1_TRACK_BODY_NAMES if name not in K1_FOOT_BODY_NAMES]
K1_VELOCITY_RANGE = {
    "x": (-0.4, 0.4),
    "y": (-0.35, 0.35),
    "z": (-0.15, 0.15),
    "roll": (-0.35, 0.35),
    "pitch": (-0.35, 0.35),
    "yaw": (-0.55, 0.55),
}


@configclass
class K1FlatEnvCfg(TrackingEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = BOOSTER_K1_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.actions.joint_pos.scale = K1_ACTION_SCALE
        self.commands.motion.class_type = motion_cmds.MotionCommand
        self.commands.motion.anchor_body_name = K1_ANCHOR_BODY_NAME
        self.commands.motion.reference_body_name = K1_REFERENCE_BODY_NAME
        self.commands.motion.body_names = list(K1_TRACK_BODY_NAMES)
        self.commands.motion.velocity_range = dict(K1_VELOCITY_RANGE)

        self.events.base_com.params["asset_cfg"] = SceneEntityCfg("robot", body_names=K1_REFERENCE_BODY_NAME)
        self.events.push_robot.params["velocity_range"] = dict(K1_VELOCITY_RANGE)

        self.rewards.undesired_contacts.params["sensor_cfg"] = SceneEntityCfg(
            "contact_forces",
            body_names=[r"^(?!left_foot_link$)(?!right_foot_link$).+$"],
        )
        self.terminations.anchor_pos_z.params["threshold"] = 0.22
        self.terminations.ee_body_pos.params["body_names"] = list(K1_TERMINATION_BODY_NAMES)

        self.viewer.eye = (1.2, 1.2, 1.2)


@configclass
class K1FlatWoStateEstimationEnvCfg(K1FlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.motion_anchor_pos_b = None
        self.observations.policy.base_lin_vel = None


@configclass
class K1FlatLowFreqEnvCfg(K1FlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.decimation = round(self.decimation / LOW_FREQ_SCALE)
        self.rewards.action_rate_l2.weight *= LOW_FREQ_SCALE
