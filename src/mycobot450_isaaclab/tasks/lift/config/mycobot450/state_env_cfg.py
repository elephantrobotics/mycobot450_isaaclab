"""Camera-free grasp/carry policy with a hardware-reconstructible observation."""

from pathlib import Path

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

from mycobot450_isaaclab.tasks.lift.mdp.commands import CubePositionCommandCfg
from mycobot450_isaaclab.tasks.lift.mdp.state_policy import (
    LiftProgressReward,
    LiftStateMilestones,
    PoseGraspProgress,
    SampledGripperActionCfg,
    SampledJointActionCfg,
    StablePoseGraspProgress,
    holding_motion,
    observations,
)

from .pure_ppo_env_cfg import Mycobot450PurePPOEnvCfg, PurePPORewardsCfg, PurePPORunnerCfg


@configclass
class StateRewardsCfg(PurePPORewardsCfg):
    approach = alignment = centering = pinch_ready = contact = lift = target = precision = None
    progress = RewTerm(func=LiftProgressReward, params={"gamma": 0.998}, weight=1.0)
    milestones = RewTerm(func=LiftStateMilestones, weight=1.0)
    holding_motion = RewTerm(func=holding_motion, weight=-0.1)


def configure_lift_scene(cfg, profile):
    """Version scene geometry and success semantics so old bundles remain reproducible."""
    if profile not in ("yellow_cube_hold_v1", "legacy_dex"):
        raise ValueError(f"Unknown Lift scene profile: {profile}")
    cfg.scene_profile = profile
    table, cube = cfg.scene.table, cfg.scene.object
    if profile == "legacy_dex":
        table.spawn.usd_path = f"{ISAAC_NUCLEUS_DIR}/Props/Mounts/SeattleLabTable/table_instanceable.usd"
        table.init_state.rot = (0.0, 0.0, 0.707, 0.707)
        cube.spawn.usd_path = f"{ISAAC_NUCLEUS_DIR}/Props/Blocks/DexCube/dex_cube_instanceable.usd"
        cube.spawn.scale = (0.8, 0.8, 0.8)
        cube.init_state.rot = (1.0, 0.0, 0.0, 0.0)
        cfg.grasp_progress_class = PoseGraspProgress
        cfg.rewards.holding_motion = None
    else:
        assets = Path(__file__).resolve().parents[4] / "assets/data/lift"
        table.spawn.usd_path = str(assets / "table.usda")
        table.init_state.rot = (0.0, 0.0, 0.0, 1.0)
        cube.spawn.usd_path = str(assets / "yellow_cube.usda")
        cube.spawn.scale = (1.0, 1.0, 1.0)
        # Keep the existing object observation reference; the unmarked cube is
        # symmetric and this reset orientation is not a commanded goal attitude.
        cube.init_state.rot = (1.0, 0.0, 0.0, 0.0)
        cfg.grasp_progress_class = StablePoseGraspProgress
        cfg.rewards.holding_motion = RewTerm(func=holding_motion, weight=-0.1)


def spawn_linkage_filtered(prim_path, cfg, translation=None, orientation=None):
    """Opt-in paired experiment for the overlapping F100 four-bar linkage bodies."""
    from pxr import UsdPhysics

    from mycobot450_isaaclab.assets.robots.mycobot_pro450 import spawn_mycobot_pro450_usd

    root = spawn_mycobot_pro450_usd(prim_path, cfg, translation, orientation)
    stage = root.GetStage()
    base = str(root.GetPath()) + "/mygripper_f100/Geometry/f100_base_link"
    for side in ("left", "right"):
        first = stage.GetPrimAtPath(f"{base}/joint1_{side}_link")
        third = stage.GetPrimAtPath(f"{base}/joint2_{side}_link/joint3_{side}_link")
        if not first.IsValid() or not third.IsValid():
            raise RuntimeError("F100 linkage body paths changed")
        UsdPhysics.FilteredPairsAPI.Apply(first).CreateFilteredPairsRel().AddTarget(third.GetPath())
        UsdPhysics.FilteredPairsAPI.Apply(third).CreateFilteredPairsRel().AddTarget(first.GetPath())
    return root


@configclass
class StateObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        state = ObsTerm(func=observations)
        concatenate_terms = True
        enable_corruption = False

    policy: PolicyCfg = PolicyCfg()


@configclass
class Mycobot450LiftStateEnvCfg(Mycobot450PurePPOEnvCfg):
    grasp_progress_class: type = PoseGraspProgress
    arm_velocity_estimator: str = "instantaneous"
    scene_profile: str = "yellow_cube_hold_v1"

    def __post_init__(self):
        super().__post_init__()
        self.sim.dt = 1 / 120
        self.decimation = 4
        self.episode_length_s = 45.0
        self.commands.object_pose.resampling_time_range = (60.0, 60.0)
        self.actions.arm_action = SampledJointActionCfg(
            asset_name="robot",
            joint_names=[f"joint{i}" for i in range(1, 7)],
            preserve_order=True,
            use_default_offset=False,
            scale=0.05,
        )
        old_gripper = self.actions.gripper_action
        self.actions.gripper_action = SampledGripperActionCfg(
            asset_name="robot",
            joint_names=old_gripper.joint_names,
            open_command_expr=old_gripper.open_command_expr,
            close_command_expr=old_gripper.close_command_expr,
            continuous=True,
        )
        self.observations = StateObservationsCfg()
        self.rewards = StateRewardsCfg()
        old_goal = self.commands.object_pose
        self.commands.object_pose = CubePositionCommandCfg(
            asset_name=old_goal.asset_name,
            body_name=old_goal.body_name,
            ranges=old_goal.ranges,
            resampling_time_range=(60.0, 60.0),
            debug_vis=False,
        )
        configure_lift_scene(self, self.scene_profile)


@configclass
class LiftStateRunnerCfg(PurePPORunnerCfg):
    experiment_name = "lift_state"

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.gamma = 0.998
