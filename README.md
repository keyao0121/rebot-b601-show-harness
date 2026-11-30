# reBot B601-DM 抓放：Show-Harness 移植与评测

将 Show-Harness 的视觉语言智能体接入六轴 reBot B601-DM。任务是把桌上的蓝色方块放到指定色块。下图是 2026-11-28 的真机试验，左侧是场景相机，右侧是腕部相机。模型可以从腕部画面判断两指之间是否有方块。

![真机试验 0 搬运蓝色方块时的双相机画面](evidence/hardware-grasp.jpg)

**早期真机录像**　[试验 0，32 步](evidence/hardware-trial-00.mp4) · [试验 1，39 步](evidence/hardware-trial-01.mp4) · [全部 10 次现场判定和摆位](evidence/hardware-baseline.jsonl)。两段录像从同一基线系列中选出。摄像头画面按决策步记录，播放时长与现场运行时长不同。

## 实验记录

| 环境与控制方法 | 任务和结果 | 记录 |
|---|---|---|
| B601 真机，零样本 VLM 智能体 | 2026-11-28，蓝色方块放到绿色卡纸，gpt-6.2-sol。现场判定 2/10 成功，7 次抓取失败，1 次定位失败。软件版本 c82e19f、fb1ff30 | [逐次结果](evidence/hardware-baseline.jsonl) |
| B601 运动学仿真，几何脚本生成示范 | 2026-11-26，64 次摆位尝试产生 60 条成功示范。其中 50 条转成 1,351 个双视角动作样本，10 条成功示范留出。另有 2 次超时和 2 次空抓 | [原批次统计](evidence/sim-dataset-20261126.json) |
| B601 仿真，Qwen3.5-2B LoRA 早期试跑 | 历史训练记录为 60 个优化步。默认摆位做过一次模型闭环，反复输出前移动作，在第 60 个控制步超时，0/1 成功 | [历史推理日志节选](evidence/sim-lora-smoke.txt) · [训练配置](train/configs/rebot_sim_smoke.yaml) |
| B601 运动学仿真，几何脚本复跑 | 2026-11-29，新种子 20261129。两次摆位都完成抓放，分别用 27 步和 21 步。前一回合转成 27 个训练样本，后一回合留出 | [摆位与结果](evidence/sim-20261129/episodes.jsonl) · [仿真录像](evidence/sim-20261129/eval/pick_place/rollout_000/rollout_success.mp4) |
| B601 仿真，Qwen3.5-2B LoRA（checkpoint-1290） | 三个预先指定的摆位各运行一次。3/3 抓住方块，2/3 完成放置并自主结束，其中留出摆位 1/2 成功。失败回合持物至 80 步超时 | [评测报告、三段录像和逐步记录](evidence/b601-lora-1290/) |

真机基线使用早期版本。随后加入两段式抓取：先张爪下降，下一步用腕部画面重新判断，再决定是否合爪。夹爪出现故障，当前缺少该改动的同条件真机复测。仿真示范脚本读取方块坐标，满足夹取条件时方块随夹爪移动；这些回合用于核对动作、图像和训练样本。自训模型使用图像输入，其任务结果单列在上表。

## B601 移植的代码入口

- [运动学与末端控制](core/rebot/)：将末端位移换算为关节运动，处理工作空间、关节限位及夹爪状态，提供真机和 MuJoCo 后端。
- [动作解释器](interpreters/rebot_atomic_controller.py)：把 Show-Harness 的移动、抓取、释放映射到 B601 执行接口。
- [真机试验记录工具](scripts/rebot/trials.py)：按种子生成摆位，记录运行版本、模型结束原因及操作者的最终判定。
- [仿真示范生成器](scripts/rebot/generate_sim_demos.py)：为每步记录动作前的场景图和腕部图，保存成功与失败轨迹，导出 Show-Harness v3 样本。

## 本地复跑仿真

从 Git 工作副本的根目录执行。示范生成器使用模拟机械臂和模拟相机，离线运行。开发环境为 macOS、Python 3.12、MuJoCo 3.16.0。首次安装依赖后，可运行以下命令。

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements/requirements.txt 'mujoco==3.16.0'
.venv/bin/python scripts/rebot/generate_sim_demos.py \
  --output data/rebot_sim/local-demo --seed 20261129 --train 1 --eval 1 --workers 1
```

每次使用新的输出目录。生成器收集到指定数量的成功回合后结束，所有尝试的分母见 stats.json，失败原因见 episodes.jsonl。样例包保留两路逐步图像、动作、录像、训练样本和配置摘要，配置摘要省略了真机设备标识。

## 上游与资产来源

VLM 规划、插件框架及 LoRA 训练管线来自 [Show Lab 的 Show-Harness](https://github.com/showlab/Show-Harness/tree/5e2fc7af5ad4b74d004f2bf2a65f5ca221618250)。原项目说明见 [README.upstream.md](README.upstream.md)，许可证见 [LICENSE](LICENSE)。本仓库取自本地 rebot-port 的 ed957fb，整理时加入试验记录，并将本机设备标识和 SDK 路径改为占位值。模型网格和运动学参数的来源与修改记录见 [B601 模型说明](third_party/rebot_b601_dm/README.md) 与[随附许可证](third_party/rebot_b601_dm/LICENSE.mujoco-source)。真机 SDK 需由使用者另行配置。
