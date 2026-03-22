from isaaclab.utils import configclass

from soccer.tasks.tracking.config.g1.agents.rsl_rl_ppo_cfg import (
    G1FlatLowFreqPPORunnerCfg,
    G1FlatPPORunnerCfg,
    G1FlatRecurrentPPORunnerCfg,
    G1FlatStudentTeacherPPORunnerCfg,
    LOW_FREQ_SCALE,
)


@configclass
class K1FlatPPORunnerCfg(G1FlatPPORunnerCfg):
    experiment_name = "k1_flat"


@configclass
class K1FlatRecurrentPPORunnerCfg(G1FlatRecurrentPPORunnerCfg):
    experiment_name = "k1_flat"


@configclass
class K1FlatStudentTeacherPPORunnerCfg(G1FlatStudentTeacherPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "k1_flat"


@configclass
class K1FlatLowFreqPPORunnerCfg(G1FlatLowFreqPPORunnerCfg):
    experiment_name = "k1_flat"
