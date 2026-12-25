# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""450 + F100 Lift scene and joint-position baseline; specialized by PPO and State."""

from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import FrameTransformerCfg, OffsetCfg
from isaaclab.sim.schemas import MassCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg, UsdFileCfg
from isaaclab.utils import clone, configclass, replace
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.visualizers import VisualizerCfg
from isaaclab_physx.physics import PhysxCfg
from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg
from isaaclab_physx.sim.spawners.materials import PhysxRigidBodyMaterialCfg

from isaaclab_tasks.utils import PresetCfg

from mycobot450_isaaclab.assets.lighting import configure_arm_lighting
from mycobot450_isaaclab.assets.robots.mycobot_pro450 import (
    MYCOBOT_PRO450_ARM_JOINT_NAMES,
    MYCOBOT_PRO450_BASE_PRIM_PATH,
    MYCOBOT_PRO450_CFG,
    MYCOBOT_PRO450_EE_BODY_NAME,
    MYCOBOT_PRO450_EE_PRIM_PATH,
    MYCOBOT_PRO450_GRIPPER_ALL_JOINT_NAMES,
    MYCOBOT_PRO450_GRIPPER_CLOSE_POS,
    MYCOBOT_PRO450_GRIPPER_JOINT_NAMES,
    MYCOBOT_PRO450_GRIPPER_OPEN_JOINT_POS,
    MYCOBOT_PRO450_GRIPPER_OPEN_POS,
    MYCOBOT_PRO450_GRIPPER_PINCH_JOINT_POS,
    MYCOBOT_PRO450_TCP_OFFSET_POS,
)
from mycobot450_isaaclab.tasks.lift import mdp
from mycobot450_isaaclab.tasks.lift.mdp import rewards as mycobot_rewards

from isaaclab.markers.config import FRAME_MARKER_CFG  # isort: skip


@configclass
class LiftPhysicsCfg(PresetCfg):
    """Physics presets for the lift environment (Isaac Sim PhysX)."""

    default: PhysxCfg = PhysxCfg(
        bounce_threshold_velocity=0.01,
        gpu_found_lost_aggregate_pairs_capacity=1024 * 1024 * 4,
        gpu_total_aggregate_pairs_capacity=16 * 1024,
        friction_correlation_distance=0.00625,
    )
    isaacsim_physx: PhysxCfg = replace(
        default,
        gpu_total_aggregate_pairs_capacity=2**21,
        gpu_max_rigid_patch_count=2**20,
        gpu_found_lost_pairs_capacity=2**22,
    )


_EE_FRAME_MARKER_CFG = clone(FRAME_MARKER_CFG)
_EE_FRAME_MARKER_CFG.markers["frame"].scale = (0.05, 0.05, 0.05)
_EE_FRAME_MARKER_CFG.prim_path = "/Visuals/FrameTransformer"


@configclass
class Mycobot450LiftSceneCfg(InteractiveSceneCfg):
    """450 + F100, rigid cube and table; State selects its versioned USD assets."""

    robot: ArticulationCfg = replace(MYCOBOT_PRO450_CFG, prim_path="{ENV_REGEX_NS}/Robot")

    ee_frame: FrameTransformerCfg = FrameTransformerCfg(
        prim_path=MYCOBOT_PRO450_BASE_PRIM_PATH,
        debug_vis=False,
        visualizer_cfg=_EE_FRAME_MARKER_CFG,
        target_frames=[
            FrameTransformerCfg.FrameCfg(
                prim_path=MYCOBOT_PRO450_EE_PRIM_PATH,
                name="end_effector",
                offset=OffsetCfg(pos=MYCOBOT_PRO450_TCP_OFFSET_POS),
            ),
        ],
    )

    object: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        init_state=RigidObjectCfg.InitialStateCfg(pos=[0.20, 0.0, 0.055], rot=[1, 0, 0, 0]),
        spawn=UsdFileCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Blocks/DexCube/dex_cube_instanceable.usd",
            # Author friction on the cube collision meshes, not instance proxies.
            make_uninstanceable=True,
            scale=(0.8, 0.8, 0.8),
            rigid_props=PhysxRigidBodyCfg(
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=1,
                max_angular_velocity=1000.0,
                max_linear_velocity=1000.0,
                max_depenetration_velocity=5.0,
                disable_gravity=False,
            ),
            mass_props=[MassCfg(mass=0.04)],
            physics_material=PhysxRigidBodyMaterialCfg(
                static_friction=2.0,
                dynamic_friction=1.5,
                restitution=0.0,
                friction_combine_mode="max",
            ),
        ),
    )

    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=[0.22, 0.0, 0.0], rot=[0, 0, 0.707, 0.707]),
        spawn=UsdFileCfg(usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Mounts/SeattleLabTable/table_instanceable.usd"),
    )
    plane = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=[0, 0, -1.05]),
        spawn=GroundPlaneCfg(),
    )


@configclass
class CommandsCfg:
    """Command terms for the MDP."""

    object_pose = mdp.UniformPoseCommandCfg(
        asset_name="robot",
        body_name=MYCOBOT_PRO450_EE_BODY_NAME,
        resampling_time_range=(5.0, 5.0),
        debug_vis=True,
        ranges=mdp.UniformPoseCommandCfg.Ranges(
            pos_x=(0.14, 0.24),
            pos_y=(-0.08, 0.08),
            pos_z=(0.16, 0.22),
            roll=(0.0, 0.0),
            pitch=(0.0, 0.0),
            yaw=(0.0, 0.0),
        ),
    )


@configclass
class MycobotActionsCfg:
    """450 joint-position targets and binary F100 open/pinch control."""

    arm_action = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=MYCOBOT_PRO450_ARM_JOINT_NAMES,
        scale=0.5,
        use_default_offset=True,
    )
    gripper_action = mdp.BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=MYCOBOT_PRO450_GRIPPER_ALL_JOINT_NAMES,
        open_command_expr=MYCOBOT_PRO450_GRIPPER_OPEN_JOINT_POS,
        close_command_expr=MYCOBOT_PRO450_GRIPPER_PINCH_JOINT_POS,
    )


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        object_position = ObsTerm(func=mdp.object_position_in_robot_root_frame)
        target_object_position = ObsTerm(func=mdp.generated_commands, params={"command_name": "object_pose"})
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    # observation groups
    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """Configuration for events."""

    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")

    reset_object_position = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.02, 0.02), "y": (-0.03, 0.03), "z": (0.0, 0.0)},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("object", body_names="Object"),
        },
    )


# Cube must sit in the F100 jaw box (TCP frame) to count as held.
_HOLD_DIST = 0.05
_THROW_DIST = 0.06
_JAW_TERM = {
    "jaw_depth": 0.04,
    "jaw_width": 0.03,
    "jaw_height": 0.03,
}
_GRIPPER_TERM = {
    "gripper_cfg": SceneEntityCfg("robot", joint_names=MYCOBOT_PRO450_GRIPPER_JOINT_NAMES),
    "gripper_open_pos": MYCOBOT_PRO450_GRIPPER_OPEN_POS,
    "gripper_close_pos": MYCOBOT_PRO450_GRIPPER_CLOSE_POS,
}
_WRIST_TERM = {
    "wrist_cfg": SceneEntityCfg("robot", body_names=["Link6"]),
}


@configclass
class MycobotRewardsCfg:
    """450 + F100 grasp and carry rewards for the joint-position baseline."""

    reaching_object = RewTerm(
        func=mycobot_rewards.ObjectEeDistanceCarry,
        params={"std": 0.1, "closed_ratio": 0.30, **_WRIST_TERM, **_GRIPPER_TERM, **_JAW_TERM},
        weight=1.0,
    )

    lifting_object = RewTerm(func=mdp.object_is_lifted, params={"minimal_height": 0.10}, weight=15.0)

    object_goal_tracking = RewTerm(
        func=mycobot_rewards.object_goal_distance_held,
        params={
            "std": 0.12,
            "minimal_height": 0.10,
            "command_name": "object_pose",
            "success_threshold": 0.055,
            "max_ee_object_dist": _HOLD_DIST,
            **_GRIPPER_TERM,
            **_JAW_TERM,
        },
        weight=24.0,
    )

    object_goal_tracking_fine_grained = RewTerm(
        func=mycobot_rewards.object_goal_distance_held,
        params={
            "std": 0.05,
            "minimal_height": 0.10,
            "command_name": "object_pose",
            "max_ee_object_dist": _HOLD_DIST,
            **_GRIPPER_TERM,
            **_JAW_TERM,
        },
        weight=10.0,
    )

    action_rate = RewTerm(func=mycobot_rewards.action_rate_l2_clipped, params={"max_l2": 5.0}, weight=-1.0e-2)

    joint_vel = RewTerm(
        func=mycobot_rewards.joint_vel_l2_clipped,
        params={"asset_cfg": SceneEntityCfg("robot"), "max_l2": 25.0},
        weight=-1.0e-2,
    )

    aligning_down = RewTerm(
        func=mycobot_rewards.ee_z_down,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=["Link6"])},
        weight=0.25,
    )

    ee_raised = RewTerm(
        func=mycobot_rewards.EeRaisedAfterGrasp,
        params={"minimal_height": 0.12, "closed_ratio": 0.30, **_GRIPPER_TERM, **_JAW_TERM},
        weight=4.0,
    )

    gripper_closed_away = RewTerm(
        func=mycobot_rewards.gripper_closed_away,
        params={"max_ee_object_dist": 0.06, "closed_ratio": 0.30, **_GRIPPER_TERM, **_JAW_TERM},
        weight=-3.0,
    )

    ee_goal_after_grasp = RewTerm(
        func=mycobot_rewards.EeGoalAfterGrasp,
        params={"std": 0.12, "command_name": "object_pose", "closed_ratio": 0.30, **_GRIPPER_TERM, **_JAW_TERM},
        weight=18.0,
    )

    holding_object = RewTerm(
        func=mycobot_rewards.object_pinch,
        params={
            "std": 0.08,
            "table_z": 0.055,
            "lift_bonus": 4.0,
            "max_bonus_height": 0.20,
            **_GRIPPER_TERM,
            **_JAW_TERM,
            **_WRIST_TERM,
        },
        weight=2.0,
    )

    lifting_held = RewTerm(
        func=mycobot_rewards.object_is_lifted_and_held,
        params={"minimal_height": 0.10, "max_ee_object_dist": _HOLD_DIST, **_GRIPPER_TERM, **_JAW_TERM},
        weight=4.0,
    )

    object_tips_on_cube = RewTerm(
        func=mycobot_rewards.object_tips_on_cube,
        params={"max_ee_object_dist": _HOLD_DIST, **_JAW_TERM},
        weight=-3.0,
    )

    object_throwing = RewTerm(
        func=mycobot_rewards.object_throwing,
        params={
            "airborne_height": 0.12,
            "max_ee_object_dist": _THROW_DIST,
            "vel_threshold": 0.6,
            "max_object_height": 0.35,
            **_GRIPPER_TERM,
            **_JAW_TERM,
        },
        weight=-4.0,
    )

    object_pressed_against_arm = RewTerm(
        func=mycobot_rewards.object_pressed_against_arm,
        params={
            "minimal_height": 0.10,
            "max_arm_object_dist": 0.055,
            "max_ee_object_dist": _HOLD_DIST,
            "arm_cfg": SceneEntityCfg("robot", body_names=["Link.*", "base_link"]),
            **_GRIPPER_TERM,
            **_JAW_TERM,
        },
        weight=-8.0,
    )


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)

    object_dropping = DoneTerm(
        func=mdp.root_height_below_minimum, params={"minimum_height": -0.05, "asset_cfg": SceneEntityCfg("object")}
    )


@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP."""

    action_rate = CurrTerm(
        func=mdp.modify_reward_weight, params={"term_name": "action_rate", "weight": -1.0e-2, "num_steps": 1_000_000}
    )

    joint_vel = CurrTerm(
        func=mdp.modify_reward_weight, params={"term_name": "joint_vel", "weight": -1.0e-2, "num_steps": 1_000_000}
    )


@configclass
class Mycobot450CubeLiftEnvCfg(ManagerBasedRLEnvCfg):
    """Complete 450 + F100 Lift baseline, with no manufacturer-neutral template."""

    # Scene settings
    scene: Mycobot450LiftSceneCfg = Mycobot450LiftSceneCfg(num_envs=4096, env_spacing=2.5)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: MycobotActionsCfg = MycobotActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    # MDP settings
    rewards: MycobotRewardsCfg = MycobotRewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        """Post initialization."""
        # general settings
        self.decimation = 2
        self.episode_length_s = 5.0
        # simulation settings
        self.sim.dt = 0.01  # 100Hz
        self.sim.render_interval = self.decimation
        self.sim.physics = LiftPhysicsCfg()
        configure_arm_lighting(self.scene)
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(1.2, 1.2, 0.9), lookat=(0.25, 0.0, 0.15))


@configclass
class Mycobot450CubeLiftEnvCfg_PLAY(Mycobot450CubeLiftEnvCfg):
    """Fewer environments for visualization and evaluation."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
        self.scene.ee_frame.debug_vis = False
