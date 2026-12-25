"""Position-only cube goals, displayed as one green point."""

import torch

from isaaclab.envs.mdp.commands import UniformPoseCommand, UniformPoseCommandCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.sim import PreviewSurfaceCfg, SphereCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import combine_frame_transforms


class CubePositionCommand(UniformPoseCommand):
    def _update_metrics(self):
        goal, _ = combine_frame_transforms(
            self.robot.data.root_pos_w.torch, self.robot.data.root_quat_w.torch, self.pose_command_b[:, :3]
        )
        self.pose_command_w[:, :3] = goal
        self.metrics["position_error"] = (self._env.scene["object"].data.root_pos_w.torch - goal).norm(dim=-1)
        # A point has no commanded orientation.
        self.metrics["orientation_error"] = torch.zeros_like(self.metrics["position_error"])

    def _set_debug_vis_impl(self, debug_vis):
        if debug_vis and not hasattr(self, "goal_pose_visualizer"):
            self.goal_pose_visualizer = VisualizationMarkers(self.cfg.goal_pose_visualizer_cfg)
        if hasattr(self, "goal_pose_visualizer"):
            self.goal_pose_visualizer.set_visibility(debug_vis)

    def _debug_vis_callback(self, event):
        if self.robot.is_initialized:
            goal, _ = combine_frame_transforms(
                self.robot.data.root_pos_w.torch, self.robot.data.root_quat_w.torch, self.pose_command_b[:, :3]
            )
            self.goal_pose_visualizer.visualize(goal, environment_ids=self._env.scene._ALL_INDICES)


@configclass
class CubePositionCommandCfg(UniformPoseCommandCfg):
    class_type: type = CubePositionCommand
    goal_pose_visualizer_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/LiftGoal",
        markers={"goal": SphereCfg(radius=0.007, visual_material=PreviewSurfaceCfg(diffuse_color=(0.1, 0.9, 0.2)))},
    )
