# mycobot450_isaaclab

MyCobot Pro 450 和 F100 夹爪的 Isaac Lab 任务。

- [Reach](#reach) 跟踪夹爪安装座位姿，支持通过 pymycobot 部署到真机。
- [Lift-State](#lift-state) 从仿真示范中学习抓取，将木块搬运到目标位置并保持。

## 安装

需要 Python 3.12、uv、Git LFS 和 Isaac Sim 6.2.0 支持的 NVIDIA GPU。使用 Isaac Lab 的 `release/3.0.0` 源码分支，放置在同级 `IsaacLab` 目录中，对应路径已在 [pyproject.toml](pyproject.toml) 中配置。以下命令在 `mycobot450_isaaclab` 目录执行。如果 `../IsaacLab` 已有对应的源码，请跳过 `git clone` 命令。

```bash
git lfs install
git clone --branch release/3.0.0 --single-branch https://github.com/isaac-sim/IsaacLab.git ../IsaacLab
git -C ../IsaacLab lfs pull
git lfs pull
uv sync --locked --extra isaacsim
```

`uv sync` 会将本地 Isaac Lab 包和本项目安装到本项目的 `.venv` 中，无需单独创建 Isaac Lab 环境。

如果安装或训练时报错：

```text
error: The lockfile at `uv.lock` needs to be updated, but `--locked` was
       provided.
```

说明本地 Isaac Lab 源码或依赖配置与 `uv.lock` 不再一致。若继续使用当前源码，请在项目目录更新锁文件并同步环境，然后重新执行原命令：

```bash
uv lock
uv sync --locked --extra isaacsim
```

## Reach

策略跟踪 `f100_base_link` 位姿，使用 43 维观测、6 维动作，策略频率为 30 Hz，物理仿真为 120 Hz。真机由主机 CPU 推理，Isaac Sim 显示实测运动。

### 训练与导出

每次实验使用新的输出目录。默认命令自动完成三个 PPO 阶段，采用 2048 个环境、种子 42：600 次 base 更新、1000 次 mixed 更新，再进行 200 次 transfer 更新。

mixed 训练后，脚本自动用固定目标和切换目标评估最后三个 checkpoint，将选中的模型传给 transfer。transfer 保留其策略和优化器；存在可用的已到达姿态时，重置有 25% 的概率使用这些姿态。输出目录包含最终的 `model_final.pt`、对应的 `params/`，以及记录各阶段和 checkpoint 选择结果的 `training.json`。

```bash
uv run --locked --extra isaacsim python scripts/reach_train.py \
  --output_dir outputs/reach/tutorial/run \
  --viz kit
```

评估并导出最终的 checkpoint：

```bash
uv run --locked --extra isaacsim python scripts/reach_evaluate.py \
  --checkpoint outputs/reach/tutorial/run/model_final.pt \
  --num_envs 128 --rounds 4 --eval_seed 2026 \
  --export_dir outputs/reach/tutorial/run/exported \
  --output outputs/reach/tutorial/run/evaluation.json \
  physics=isaacsim_physx
```

```bash
uv run --script src/mycobot450_isaaclab/utils/export_reach.py \
  --checkpoint outputs/reach/tutorial/run/model_final.pt \
  --policy outputs/reach/tutorial/run/exported/policy.pt \
  --output outputs/reach/tutorial/run/bundle
```

导出包含 `policy.pt` 和 `policy.onnx`。部署使用 TorchScript 模型 `bundle/policy.pt` 及对应的 `contract.json`。

### 硬件配置与目标

为仿真和部署生成同一套配置。以下命令只创建文件，不连接机器人，也不覆盖已有文件。

```bash
uv run --script src/mycobot450_isaaclab/utils/deploy.py init-config \
  --bundle outputs/reach/tutorial/run/bundle \
  --profile streaming \
  --home-motion-workspace 0.05 0.20 -0.10 0 0.30 0.68 \
  --output outputs/reach/tutorial/run/hardware.json
```

```bash
uv run --script src/mycobot450_isaaclab/utils/deploy.py sample-goals \
  --bundle outputs/reach/tutorial/run/bundle \
  --sampler default --seed 2026 --count 24 --interval 22 \
  --motion-workspace 0.08 0.41 -0.23 0.28 0.18 0.54 \
  --transition-after 3 \
  --output outputs/reach/tutorial/run/goals.json
```

streaming 配置使用 SDK speed 15、动作增益 0.25、目标超前限制 0.1 rad，并启用运动保护。策略与指令发送仍为 30 Hz、1 倍时间尺度。标准关节映射无需手动设置校准标志。

目标采用训练中的四类姿态与完整采样范围：相对 `base_link` 的 X=0.12～0.35 m、Y=−0.20～0.20 m、Z=0.20～0.46 m。固定种子生成 24 个目标，加上首尾 home 和原第 3、4 个目标之间的一个笛卡尔过渡目标，共 27 段，每段 22 秒。过渡目标仍由策略跟踪，不会把其见证关节角直接作为运动指令发送。

真机运动前需确认独立的运动保护区域无障碍：X=0.08～0.41 m、Y=−0.23～0.28 m、Z=0.18～0.54 m。仅用于归位的额外区域为 X=0.05～0.20 m、Y=−0.10～0 m、Z=0.30～0.68 m。程序检查的是夹爪安装座，连杆、夹爪和线缆也必须有净空。更换硬件配置、空间或模型后需重新验证。

### 仿真

加载与真机部署相同的硬件配置：

```bash
uv run --locked --extra isaacsim python scripts/reach_play.py \
  --policy outputs/reach/tutorial/run/bundle/policy.pt \
  --goal-plan outputs/reach/tutorial/run/goals.json \
  --hardware-config outputs/reach/tutorial/run/hardware.json \
  --time-scale 1 --target-update-decimation 4 \
  --velocity-source finite_difference \
  --steps 17820 --viz kit \
  physics=isaacsim_physx
```

等待完整运行 27 段（594 秒仿真时间），并显示 `Goal-plan validation passed: True`。Ctrl+C 可提前停止，但此时验证不完整。报告自动保存到 `outputs/reach/simulation/<时间戳>/report.json`。验证失败后不要继续执行真机运动。

### 真机部署

目前正在排查反复出现的 `3-07-*` 末端接收异常，暂停真机执行。故障原因解决、对应硬件配置重新验证通过前，不要运行下方终端 B 的运动指令。

给机器人上电、启动控制服务并选择位置模式。F100 夹爪必须为空。确认上述运动与归位区域有净空，全程在旁观察并备好急停。

**终端 A：显示实测姿态。**

```bash
uv run --locked --extra isaacsim --with pymycobot==4.0.7 \
  python scripts/reach_live.py \
  --ip 192.168.0.232 --robot-port 4500 \
  --bundle outputs/reach/tutorial/run/bundle \
  --hardware-config outputs/reach/tutorial/run/hardware.json \
  --port 14550 \
  physics=isaacsim_physx
```

等待显示 `SNAPSHOT`。显示程序读取一次实机角度后关闭机器人连接，随后显示部署程序发来的反馈，不发送运动指令。

**终端 B：归位并运行（真实运动）。**

另开终端进入项目目录，两个终端使用相同的机器人 IP。

```bash
uv run --script src/mycobot450_isaaclab/utils/deploy.py run \
  --bundle outputs/reach/tutorial/run/bundle \
  --hardware-config outputs/reach/tutorial/run/hardware.json \
  --goal-plan outputs/reach/tutorial/run/goals.json \
  --ip 192.168.0.232 --port 4500 \
  --continuous --execute --response-trial --allow-goal-jumps \
  --home --home-speed 10 --open-gripper \
  --command-hz 30 --time-scale 1 --duration 0 \
  --telemetry-port 14550
```

机器人按需打开夹爪，以 SDK speed 10 归位，再以 30 Hz、SDK speed 15 运行策略。归位失败则不执行策略。`--response-trial` 启用带运动保护的有人值守验证，不会把硬件标记为已验证。

第一个目标保持初始姿态 22 秒，全部 27 段每 594 秒重复一轮，直到 Ctrl+C、保护触发或故障停止。这是可重复的固定计划，每轮不会重新采样目标。终端 A 应显示 `LIVE`、实测关节运动和当前目标。

先在**终端 B** 按 Ctrl+C，等待 `stop_acknowledged: true` 和 `post_stop_stationary: true`，再关闭终端 A。只关闭显示窗口不会停止真机。日志和最终报告自动生成在 `outputs/reach/deploy/<时间戳>/`。

## Lift-State

任务目标是抓起黄色木块，将木块中心送到绿色目标点并稳定保持 2 秒。完成[安装](#安装)后，在项目目录打开 Bash，在同一个终端按顺序执行。每轮从空的 `$RUN` 目录开始，保留这个变量和目录位置。训练、播放和模型加载都使用本轮产物，不需要复制其他工位的 `outputs/`。

第 1～5 步在仿真中采集示范、训练和测试策略。第 6～8 步核对结果，生成腕部预览模型并离线加载。**公开仓库不含设备配置。真机抓取需另配硬件参数并通过现场验收。** 以下 Lift 命令都不连接机械臂。任何一步检查失败都应停止，按 Ctrl+C 可取消。第 5 步需要桌面显示。以下环境设置适用于已缓存 Isaac Sim 标准场景资产的机器，限制远程元数据请求的等待时间和数值库的线程数。首次启动时，请先阅读 Isaac Sim 的许可提示。

### 1. 采集专家示范

脚本化专家在 16 个仿真环境中控制机械臂和夹爪，将成功轨迹保存到 `$RUN/expert/demos.pt`。每次运行都会创建独立目录，终端打印的路径可用于查找本轮模型和验收报告。

```bash
cd "$(git rev-parse --show-toplevel)"
export OMNICLIENT_HTTP_TIMEOUT=1 OMNICLIENT_HTTP_RETRIES=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p outputs/lift
RUN=$(mktemp -d "$PWD/outputs/lift/tutorial.XXXXXX")
echo "$RUN"

uv run --locked --extra isaacsim python scripts/lift_state.py expert \
  --scene-profile yellow_cube_hold_v1 --expert-force-hold --expert-adaptive-carry \
  --finite-difference-velocity --compensated-arm --sdk-gripper-span 70 \
  --num-envs 16 --steps 900 --seed 71 --output "$RUN/expert" physics=isaacsim_physx
```

### 2. 训练抓取策略

使用第 1 步的示范，从随机权重开始训练。经过 80 轮行为克隆，程序保存训练 checkpoint `$RUN/train/behavior_cloning.pt`，并将抓取策略导出到 `$RUN/train/exported/`。

```bash
uv run --locked --extra isaacsim python scripts/lift_state.py train \
  --scene-profile yellow_cube_hold_v1 --demonstrations "$RUN/expert/demos.pt" \
  --bc-only --bc-epochs 80 --grasp-actor --canonical-cube-quaternion \
  --finite-difference-velocity --compensated-arm --sdk-gripper-span 70 \
  --num-envs 16 --seed 72 --output "$RUN/train" physics=isaacsim_physx
```

### 3. 导出完整 Lift 策略

将学习到的抓取策略与运动学搬运控制器合并。木块中心在底座坐标系中的高度从 0.04 m 升至 0.06 m 时，逐步切换到搬运控制器；搬运期间维持夹爪开度。

```bash
uv run --locked --extra isaacsim python -m mycobot450_isaaclab.utils.lift_kinematics \
  --bundle "$RUN/train/exported" --orientation free --handoff 0.04 0.06 \
  --carry-opening 0.05714285714285714 --carry-gain 0.25 \
  --scene-profile yellow_cube_hold_v1 --output "$RUN/bundle"
```

仿真播放使用 **`$RUN/bundle/policy.pt`**，配套的 `contract.json` 放在同一目录。这个 TorchScript 模型覆盖抓取、抬升、搬运和保持四个阶段。

### 4. 在 Isaac Sim 中验收

以 30 Hz 运行导出的模型，16 个环境各评估一个回合。评估采用与采集和训练不同的随机种子。

```bash
uv run --locked --extra isaacsim python scripts/lift_state.py play \
  --policy "$RUN/bundle/policy.pt" --control-hz 30 --num-envs 16 \
  --episodes-per-env 1 --steps 1800 --seed 2027 \
  --output "$RUN/eval" physics=isaacsim_physx
```

16 个回合全部结束或达到 1800 步上限后，程序自动退出。打开 `$RUN/eval/result.json`，验收通过时应看到 `evaluation_complete: true`、`episodes: 16` 和 `successes: 16`。`completed_episode_grasp_lift_target_hold` 中的四个计数依次对应完成抓取、抬升、到达目标和稳定保持的回合数。

### 5. 播放一个完整回合

以下命令会打开 Isaac Sim 窗口，播放第 3 步导出的策略。

```bash
uv run --locked --extra isaacsim python scripts/lift_state.py play \
  --policy "$RUN/bundle/policy.pt" --control-hz 30 --num-envs 1 \
  --episodes-per-env 1 --steps 1800 --seed 2027 --real-time --viz kit --snapshot \
  --output "$RUN/view" physics=isaacsim_physx
```

可以看到 F100 抓起木块并将其保持在绿色目标点。回合结束后窗口自动退出，报告和初始场景截图保存在 `$RUN/view/`。

### 6. 核对仿真结果

离线核对导出模型是否与本轮训练、两次播放的记录一致。应看到 `eval 16/16` 和 `view 1/1`。这一步无需相机和机械臂。

```bash
uv run --locked --extra isaacsim python scripts/lift_wrist_setup.py --run "$RUN" check
```

### 7. 生成并测试腕部仿真预览模型

使用第 3 步的策略和标称桌面几何参数生成仅供仿真的 `FixedTable` 模型。保留配套的 `$RUN/wrist/preview/policy.pt` 和 `contract.json`。在 32 个环境中各跑 2 回合。

```bash
uv run --locked --extra isaacsim python scripts/lift_wrist_setup.py --run "$RUN" preview

uv run --locked --extra isaacsim python scripts/lift_state.py play \
  --policy "$RUN/wrist/preview/policy.pt" --control-hz 30 --num-envs 32 \
  --episodes-per-env 2 --steps 6000 --seed 2027 \
  --output "$RUN/wrist/preview64" physics=isaacsim_physx
```

检查 `$RUN/wrist/preview64/result.json`。须在无专家辅助的情况下以 30 Hz 跑完 64 回合，其中至少 58 回合成功保持。

### 8. 离线加载模型

请同时保留 `--run` 和 `--inspect`。如果本地已有旧工位文件，直接使用旧入口可能立即开爪并自动回位。

```bash
uv run --locked --extra isaacsim python scripts/lift_wrist_manual.py --run "$RUN" --inspect
```

程序核对模型哈希、来源策略和回合结果。应看到预览模型路径、`successful holds`、`Simulation preview only` 和 `motion_commands=0`。检查后自动退出，全程不连接机械臂或相机。公开流程到此结束。

#### 真机抓取的前置条件

**真机抓取待现场验收，暂停交付。** 仿真预览不能用于放行真机运动。真机部署需要另行提供与该套设备配套的两份文件，放在 `src/mycobot450_isaaclab/assets/data/lift/` 下，仅保留在本地。

- `pro450_f100_11.json` 包含已验证的相机、Pro 450 和 F100 参数。
- `pro450_11_response.json.gz` 包含配套的机械臂响应实测记录。

当前代码核对指定配置的哈希、相机序列号与内参、固件、编码器基准及 F100 设置。更换设备或重新安装相机后，需另行验证配置并配套相应软件。公开流程无需手眼标定。

参考工位使用 0.1.5 版腕部支架（`models/CameraBracket.step`），D435i 安装在 F100 背板上，俯角 11°、偏航角 0°。边长 30 mm 的木块顶面贴有 22 mm 的 ArUco `DICT_4X4_50` 标记（ID 3）。现场验收包括检查支架与 Link3、Link6 的间隙、线缆走向、空爪反馈、观察位，以及在专人看护急停下完成抓取。成功标准为机械臂停止后，F100 保持闭合，木块在目标处保持 2 秒。
