"""Independent pure PPO experiment; no teacher, demonstration, IK or checkpoint defaults."""

from isaaclab.envs import mdp
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg

from mycobot450_isaaclab.assets.robots.mycobot_pro450 import MYCOBOT_PRO450_EE_PRIM_PATH
from mycobot450_isaaclab.tasks.lift.mdp import pure_ppo

from .agents.rsl_rl_ppo_cfg import LiftCubePPORunnerCfg
from .mycobot450_lift_env_cfg import Mycobot450CubeLiftEnvCfg


@configclass
class PurePPOObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        state = ObsTerm(func=pure_ppo.observations)
        concatenate_terms = True
        enable_corruption = False

    policy: PolicyCfg = PolicyCfg()


@configclass
class PurePPORewardsCfg:
    approach = RewTerm(func=pure_ppo.reward, params={"component": "approach"}, weight=2.0)
    alignment = RewTerm(func=pure_ppo.reward, params={"component": "alignment"}, weight=0.5)
    centering = RewTerm(func=pure_ppo.reward, params={"component": "centering"}, weight=1.0)
    pinch_ready = RewTerm(func=pure_ppo.reward, params={"component": "pinch_ready"}, weight=1.5)
    contact = RewTerm(func=pure_ppo.reward, params={"component": "contact"}, weight=3.0)
    lift = RewTerm(func=pure_ppo.reward, params={"component": "lift"}, weight=12.0)
    target = RewTerm(func=pure_ppo.reward, params={"component": "target"}, weight=16.0)
    precision = RewTerm(func=pure_ppo.reward, params={"component": "precision"}, weight=5.0)
    milestones = RewTerm(func=pure_ppo.Milestones, weight=1.0)
    early_close = RewTerm(func=pure_ppo.reward, params={"component": "early_close"}, weight=-0.3)
    throwing = RewTerm(func=pure_ppo.reward, params={"component": "throw"}, weight=-3.0)
    excess_force = RewTerm(func=pure_ppo.reward, params={"component": "excess_force"}, weight=-1.0)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.005)
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-0.001)


def configure_stage(cfg, stage):
    """All stages start open, with the cube on the table. Stage 2 is the original full range."""
    if stage not in (0, 1, 2):
        raise ValueError("stage must be 0 (lift), 1 (near carry), or 2 (full range)")
    cfg.training_stage = stage
    cube_ranges = ((0.004, 0.006), (0.012, 0.018), (0.02, 0.03))
    x, y = cube_ranges[stage]
    cfg.events.reset_object_position.params["pose_range"].update(x=(-x, x), y=(-y, y))
    targets = (
        ((0.25, 0.25), (0.0, 0.0), (0.12, 0.12)),
        ((0.24, 0.29), (-0.06, 0.06), (0.14, 0.22)),
        ((0.24, 0.34), (-0.18, 0.18), (0.16, 0.36)),
    )
    ranges = cfg.commands.object_pose.ranges
    ranges.pos_x, ranges.pos_y, ranges.pos_z = targets[stage]


@configclass
class Mycobot450PurePPOEnvCfg(Mycobot450CubeLiftEnvCfg):
    training_stage: int = 2

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 12.0
        self.scene.num_envs = 1024
        self.scene.robot.spawn.activate_contact_sensors = True
        # Explicit 450 + F100 actuator and contact settings shared with the State task.
        arm, gripper = self.scene.robot.actuators["arm"], self.scene.robot.actuators["gripper"]
        arm.stiffness, arm.damping, arm.joint_effort_limit = 400.0, 80.0, 60.0
        gripper.stiffness, gripper.damping, gripper.joint_effort_limit = 200.0, 10.0, 2.0
        gripper.armature = 0.0001
        self.scene.robot.spawn.rigid_props.disable_gravity = False
        material = self.scene.robot.spawn.physics_material
        material.static_friction, material.dynamic_friction, material.friction_combine_mode = 0.5, 0.4, "average"
        self.scene.robot.init_state.joint_pos.update(
            {f"joint{i + 1}": q for i, q in enumerate((0.0, 0.19, -1.3, 0.0, 0.0, 0.78))}
        )
        self.scene.object.init_state.pos = (0.25, 0.0, 0.025)
        self.scene.object.spawn.rigid_props.solver_velocity_iteration_count = 4
        material = self.scene.object.spawn.physics_material
        material.static_friction, material.dynamic_friction = 0.8, 0.7
        self.scene.ee_frame.target_frames[0].offset.pos = (0.15, 0.0, 0.0)
        self.scene.ee_frame.target_frames[0].offset.rot = (0.0, 0.0, 0.0, 1.0)
        for side in ("left", "right"):
            setattr(
                self.scene,
                f"{side}_cube_contact",
                ContactSensorCfg(
                    prim_path=f"{MYCOBOT_PRO450_EE_PRIM_PATH}/joint2_{side}_link/joint3_{side}_link",
                    filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
                    history_length=3,
                ),
            )
        self.actions.arm_action = mdp.RelativeJointPositionActionCfg(
            asset_name="robot", joint_names=["joint[1-6]"], scale=0.1, clip={".*": (-0.1, 0.1)}
        )
        old_gripper = self.actions.gripper_action
        self.actions.gripper_action = pure_ppo.SlewGripperActionCfg(
            asset_name="robot",
            joint_names=old_gripper.joint_names,
            open_command_expr=old_gripper.open_command_expr,
            close_command_expr={name: value * (0.28 / 1.012) for name, value in old_gripper.open_command_expr.items()},
        )
        self.observations = PurePPOObservationsCfg()
        self.rewards = PurePPORewardsCfg()
        self.curriculum = None
        self.events.reset_progress = EventTerm(func=pure_ppo.reset_progress, mode="reset")
        self.terminations.success = DoneTerm(func=pure_ppo.success)
        self.commands.object_pose.resampling_time_range = (20.0, 20.0)
        self.commands.object_pose.debug_vis = False
        configure_stage(self, self.training_stage)


@configclass
class Mycobot450PurePPOEnvCfg_PLAY(Mycobot450PurePPOEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4
        configure_stage(self, 2)


@configclass
class PurePPORunnerCfg(LiftCubePPORunnerCfg):
    experiment_name = "lift_cube_mycobot450_pureppo"
    save_interval = 50
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}

    def __post_init__(self):
        self.actor.obs_normalization = True
        self.critic.obs_normalization = True
        self.actor.distribution_cfg = RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.6)
        self.algorithm.learning_rate = 3e-4
        self.algorithm.gamma = 0.99
        self.algorithm.entropy_coef = 0.005
        self.clip_actions = 1.0
