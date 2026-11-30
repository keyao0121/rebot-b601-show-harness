# reBot B601-DM：Qwen3.5-2B LoRA 仿真闭环

2026-11-30。在同一抓放任务的三个预先指定摆位上，模型全部抓住方块，两次把方块放入目标区并自主结束。默认摆位为 1/1，取自示范留出集的两个摆位为 1/2。每个摆位运行一次，未按结果重选。

| 摆位 | 结果 | 首次抓住 | 释放 | 决策步数 | 末态方块到目标中心的水平距离 | 原始录像 |
|---|---|---:|---:|---:|---:|---|
| 默认 | 成功 | 12 | 26 | 27 | 3.83 mm | [双视角录像](eval-1290-data0/default/1130/task_0/16-54-40/rollout_success.mp4) |
| 留出 000 | 超时，仍持物 | 9 | — | 80 | 339.59 mm | [双视角录像](eval-1290-data0/heldout-000/1130/task_0/16-57-31/rollout_failure.mp4) |
| 留出 001 | 成功 | 16 | 28 | 29 | 10.20 mm | [双视角录像](eval-1290-data0/heldout-001/1130/task_0/17-00-09/rollout_success.mp4) |

失败回合在第 9 步抓住方块。目标位于初始方块的基座 +Y 侧，模型抬起后反复向 −Y 侧搬运，末段多个动作被工作空间或运动学约束拒绝。第 80 步夹爪仍持物，模型从未输出 RELEASE。该回合能定位失败阶段；仅凭这一条轨迹还无法断定模型为何选错方向。

## 如何判定

任务为将 2 cm 蓝色方块放进红色方形目标区。策略每一步只接收任务文字、最近最多五个移动动作和当前两张 256×256 RGB 图。两路图按场景、腕部顺序输入。开始时执行开爪复位，之后由模型贪心生成动作，经 B601 的同一运动控制器执行。策略不读取方块坐标、目标坐标、持物真值或专家动作。MuJoCo 场景使用运动学夹取与附着规则，不能据此推断真机接触效果。

每回合最多 80 步。成功同时要求已经抓住方块，执行释放时由持物转为空爪，最终两轴位置误差均小于 30 mm、夹爪开度至少 60 mm，且模型主动输出 DONE。三次起始摆位均与 50 条训练轨迹的成对方块、目标坐标无精确重合。逐步检查了 136 个模型回复的结束 token、272 张输入图像、所有 MP4 帧数，以及两次成功的任务谓词。[冻结摆位](layouts.json) · [模型信息](eval-1290-data0/model.json) · [逐回合结果](eval-1290-data0/results.json) · [独立回读](eval-1290-data0/audit.json)

## 用了哪个模型

服务器此前已用 50 条成功示范、1,351 条动作样本对 Qwen3.5-2B 做 LoRA 训练。本次使用此前训练到 30 个 epoch 的 checkpoint-1290，权重 SHA-256 为 `47f7992b9e28958a515172fd24f5da2e3986fd07207f5cb51ac03ade076cabee`。直接选用了完整训练的最后一个检查点，未根据这三个摆位挑选模型。此前只训练 60 步的 smoke LoRA 有一次超时记录。本次同时更换了检查点和推理实现，无法用这两次结果分离各项改动的贡献。

训练配置的模板为 qwen3_5_nothink，助手的回合结束标记为 <|im_end|>。初次 Transformers 推理得到的文本是 `MV_FWD\nuser`。对齐停止标记后，136 次解码都在该标记结束。B601 使用当前 30 mm 高度下限，演示采集时为 20 mm。此次全程使用模拟机械臂和模拟相机。

## 复跑同一组摆位

公开记录包含冻结摆位、评测代码、逐步输入图像、动作和录像。模型信息与协议中的机器路径已替换为模型名称。本次使用的 LoRA 权重未随仓库发布，复跑相同模型需要准备与上述 SHA-256 匹配的适配器。

推理端使用支持 Qwen3.5 的 PyTorch、Transformers、PEFT 环境。设置 `B601_BASE_MODEL` 为本地基座路径，`B601_CACHE_DIR` 为可写缓存目录，`B601_CHAT_TEMPLATE` 指向仓库中的 `models/chat_templates/qwen3_5_nothink.jinja`。在推理端创建仅自己可访问的新目录，将 `relay.py` 与 `model_worker.py` 放入其中。两端的 `REMOTE_JOB` 和 `ADAPTER` 均填写推理端的绝对路径。

```sh
# 推理端，使用已激活的模型环境并导出上述三个环境变量
python -u "$REMOTE_JOB/relay.py" serve "$REMOTE_JOB" "$REMOTE_JOB/model_worker.py" "$ADAPTER"

# 仿真端，从本报告目录执行。REPO 指向仓库根目录，SSH_HOST 为推理端的 SSH 别名
"$SIM_PYTHON" evaluate.py --repo "$REPO" --episodes layouts.json \
  --output ./new-run --ssh-host "$SSH_HOST" --remote-relay "$REMOTE_JOB/relay.py" \
  --remote-job "$REMOTE_JOB" --adapter "$ADAPTER"
```

评测参考了 LIBERO 微调项目固定起始状态和逐回合分析的方法。本项目的三个摆位均在 B601 MuJoCo 环境中运行。[参考项目](https://github.com/kugelblytz/qwen-vla-libero-lora)
