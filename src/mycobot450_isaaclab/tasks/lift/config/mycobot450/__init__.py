# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from . import agents

gym.register(
    id="Mycobot450Isaaclab-Lift-State",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.state_env_cfg:Mycobot450LiftStateEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.state_env_cfg:LiftStateRunnerCfg",
    },
)

##
# Register Gym environments.
##

gym.register(
    id="Mycobot450Isaaclab-Lift-Cube",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.mycobot450_lift_env_cfg:Mycobot450CubeLiftEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LiftCubePPORunnerCfg",
    },
)

gym.register(
    id="Mycobot450Isaaclab-Lift-Cube-Play",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.mycobot450_lift_env_cfg:Mycobot450CubeLiftEnvCfg_PLAY",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LiftCubePPORunnerCfg",
    },
)

for suffix, cfg_name in (("", "Mycobot450PurePPOEnvCfg"), ("-Play", "Mycobot450PurePPOEnvCfg_PLAY")):
    gym.register(
        id=f"Mycobot450Isaaclab-Lift-Cube-JointDelta-PPO{suffix}",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.pure_ppo_env_cfg:{cfg_name}",
            "default_agent": "rsl_rl",
            "rsl_rl_cfg_entry_point": f"{__name__}.pure_ppo_env_cfg:PurePPORunnerCfg",
        },
    )
