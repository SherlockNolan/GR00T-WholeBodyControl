# Workhorse：三 backbone 统一训练与闭环入口

本目录是当前入口；[previous40 闭环实验](../g1-closed-loop-previous40/README.md) 及各仓库原有训练路径保留为历史版本。
本版本复用 2026-11-04 完成的 `workhorse_rtc_guided_eval10` 最终 **C2 flow-path inpaint** 实现。
该 GR00T 历史实测是 4/10、runtime-invalid 0，不能把旧 full-VJP 试验或历史 7/10 当作本版结果。
Psi0/Pi0.5 的新适配通过 CPU 原生小模型前反向、冻结检查和保存回读；未声称已有其完整训练/物理闭环成功率。

## 架构和坐标

三仓库 `experiments/g1-workhorse/g1_workhorse` 字节一致。各自的冻结 VLM 不变：GR00T 使用
Cosmos/Qwen3，Psi0 使用其原生 Qwen3-VL，Pi0.5 使用 PaliGemma/SigLIP。
**三者共用 GR00T N1.7 预训练 DiT 的 Workhorse 头**；Psi0 旧 action transformer、Pi0.5 旧
Gemma action expert 不属于这个新模型，不保留其权重，也不能加载旧优化器。native adapter 会检查
完整 VLM 和 DiT 张量覆盖，缺失/形状不符即报错，不接受静默部分加载。

```mermaid
flowchart LR
    V[每目4帧RGB / 0.3秒间隔] --> B[冻结的原生VLM]
    S[实测13帧state78 / 0.1秒间隔] --> E[状态编码器与时间embedding]
    B --> C[带有效性mask的交叉注意力context]
    E --> C
    N[45×74流匹配action tokens] --> D[同一Workhorse DiT]
    C --> D
    D --> A[相机坐标系45 tick action74]
    A --> W[捕获时刻的实测相机位姿恢复世界坐标]
    W --> T[原生50Hz底层tracker / 每次10 tick]
```

- anchor：**最新实测左目 optical camera**，X右、Y下、Z前。
  `world_T_camera = actual_world_T_torso × torso_T_optical`，必须包含实测腰部 FK。
  不使用计划 ref、pelvis heading 或结果到达时间当作新锚点。
- state `[13,78]`：六点位置18、六点 rotation6d 36、重力投影3、相机世界高度1、腕角6、指关节14。
  历史从 -1.2s 到当前；所有六点统一表达在本次最新相机坐标系，缺失历史用 mask。
- 输入 RGB `[4,2,320,320,3]` uint8：时间优先、物理左/右目顺序，-0.9/-0.6/-0.3/0s。
  HD720 左目最左720方形、右目最右720方形再缩放320，不能二次中心裁剪或左右互换。
  Pi0.5 **编码器内部保留原生224缩放与[-1,1]归一化**；外部相机契约仍为320方形。
- action `[45,74]`：六点位置18、rotation6d 36、腕/指关节20，`t0 + k*0.02s`，k=0..44。
  六点顺序：pelvis、左手、右手、head、左脚、右脚。rotation6d 是旋转矩阵前两列依次拼接。
- 规划间隔15 tick=0.3s；原生 tracker 消费当前起的10个50Hz样本。异步返回会跳过已过期样本，
  禁止把整个45 tick从到达时间重新播放、填充已过期尾部或叠加旧 seam blend。

## Loss、增强与默认训练参数

仅 masked flow velocity MSE：`x_t=(1-t)*noise+t*GT`，t均匀采样，监督 `GT-noise`；
先按每条样本有效元素平均，再对batch平均。无 previous 条件token/缓存注入，无跨query一致性或
额外速度/加速度损失，无训练期RTC。这是 **Workhorse**，不是历史 previous40 训练配置。

历史增强复用同一 backward coupled SE(3) walk，当前锚点/当前state/未来GT保持不变。
默认身体每100ms 3mm/0.003rad、cap30mm/0.05rad；手脚0.8mm/0.0015rad、cap10mm/0.025rad。
RGB历史重投影只用相同 Isaac 渲染帧的光学Z深度；不能用MuJoCo深度或估计深度替代。
历史mask5%、单点mask2%，共享photometric 0.85–1.15；无深度不得静默改成仅state噪声。
在线评测不执行训练增强。

默认 action head only、50k、LR2e-5、warmup1000、cosine降至0、weight decay7e-5、seed42。
全局132个独立query（没有query对），无梯度累积；DDP卡数必须整除global batch。
如显式选择5卡，应明确记录global135/每卡27，不静默调整batch。VLM BF16冻结、头权重FP32；
CUDA denoiser走原生BF16 autocast，RTC先验和积分FP32，保留原生velocity除法的舍入。

## 环境与数据准备

先按各仓库原说明配置环境，**不升级或覆盖其 Transformers/native OpenPI patches**：
Psi0固定4.57.0；Pi0.5保留其4.53.2环境。附加依赖见 `requirements.txt`。
GR00T使用自身原生环境。所有模型、processor、tokenizer必须提前放在本地，不隐式下载。

```bash
python -m pip install -r experiments/g1-workhorse/requirements.txt
python experiments/g1-workhorse/export_dense.py --help
python experiments/g1-workhorse/export_rgbd_aux.py --help
python experiments/g1-workhorse/train.py \
  --manifest /data/workhorse/manifest.jsonl \
  --calibration experiments/g1-workhorse/calibration/camera_parameters.json \
  --output /data/runs/workhorse-fresh --prepare-only
```

必须重新导出 **dense measured FK、实际相机位姿、50Hz command、10Hz双目及匹配Isaac深度**。
稀疏previous40/action62或只有RGB的视频不够，不可猜补历史。数据manifest schema和导出字段
详见 `DATA_CONTRACT.md`。prepare生成新的相机坐标normalizer并冻结calibration/manifest身份，
正式训练将再次验证。不要复用旧heading/action62统计。

GR00T（在对应仓库根目录）：

```bash
torchrun --standalone --nproc-per-node=4 experiments/g1-workhorse/train.py \
  --manifest /data/workhorse/manifest.jsonl \
  --calibration experiments/g1-workhorse/calibration/camera_parameters.json \
  --output /data/runs/workhorse-fresh --base-model /models/GR00T-N1.7-3B \
  --global-batch-size 132 --max-steps 50000 --learning-rate 2e-5 \
  --swanlab-project YOUR_PROJECT --swanlab-run gr00t-workhorse
```

Psi0/Pi0.5 同一命令形状，`--base-model` 指各自的**完整原生VLM/PyTorch权重**目录，另加：

```bash
# Psi0：Qwen processor/config 可以指原生Psi0的VLM导出目录
--head-base /models/GR00T-N1.7-3B \
--vlm-config /models/psi0-vlm/config.json --processor-path /models/psi0-vlm

# Pi0.5：先复用 examples/convert_jax_model_to_pytorch.py 转换原生PyTorch权重
--head-base /models/GR00T-N1.7-3B \
--processor-path /models/pi05/tokenizers/paligemma_tokenizer.model
```

Pi0.5 默认严格按原生gemma_2b/SigLIP构造，可用 `--vlm-config` 提供完整原生PaliGemma HF config。
支持 safetensors 单文件/分片；Psi0完整checkpoint的`vlm_model.`和Pi0.5的
`paligemma_with_expert.paligemma.`前缀可直接选择。缺失VLM权重即报错；只有action权重不够。
所有checkpoint保存processor/tokenizer、normalizer、calibration和架构迁移记录，serve时从本地回读。
这三个新入口从底座开始，不把旧模型尺寸不同的optimizer状态当作续训。

## 闭环评测和实机共用的推理

`serve.py` 自动识别GR00T或native Workhorse checkpoint，拒绝legacy模型。
设置 `PYTHONPATH=/YOUR/REPO/experiments/g1-workhorse:$PYTHONPATH` 后，
`g1_workhorse.policy.G1WorkhorsePolicy`也可直接用于实机：传入**实测**带时间戳FK与相机流，
只对已经接纳且可执行的轨迹调用commit。RTC只使用已接纳的上一轮世界轨迹，重新表达到当前相机，
对整个有效重叠区使用C2 taper和flow-path inpainting；没有旧轨迹的尾部mask为0。
这不是RTC论文full-Jacobian guidance复现，不额外调用VLM或生成训练缓存。

物理评测复用固定的native simulator/10-tick sampler和完整任务成功判据：

```bash
python experiments/g1-workhorse/run_suite.py \
  --suite /data/eval/suite.json --model /data/runs/workhorse-fresh/final \
  --lowlevel /models/lowlevel/model_14490.onnx \
  --robot-base /data/vla-humanoid --workspace /data/vla-work \
  --policy-python /data/envs/BACKBONE/bin/python \
  --physics-python /data/vla-work/.pixi/envs/clot/bin/python \
  --policy-gpu 0 --sim-gpu 1 --port 8357 --output /data/eval/new-run
# 上面默认只做CPU预检，检查通过后原命令加 --run；接续同一suite加 --resume。
```

`suite.example.json`定义预先准备场景及任务ID/语义/随机种子。每个任务沿用自己的collection physics、
contact profile及成功判据，不能把左手绿箱的物理preset套到床头柜/垃圾桶。
开口容器使用采集时的majority判据时，给该case显式传 `open_container_profile`，示例已提供。
未提供时保留该场景原生完整成功检查，不自动放宽阈值。
runner在新目录合成private runtime；不修改原机器人仓库、场景、其它任务进程。
多lane请显式分割suite、使用独立GPU/端口/output，共用同一冻结checkpoint和场景表。
首次runtime-invalid会停止该lane，错误不能计成策略失败；汇总的`runtime_invalid`单独报告。

视觉预检比较实际左右目内外参、裁剪与checkpoint标定；checkpoint单文件/分片均核对SHA256。
只用相同GPU可显式将两个GPU参数设为相同，但应自行检查显存。脚本不选择或停止别人使用的卡。
仅有评测代码/CPU验证不等于运行过完整backbone的新模型物理评测。

## 验证与来源

```bash
python experiments/g1-workhorse/validate.py
python experiments/g1-workhorse/validate_augmentation.py \
  --calibration experiments/g1-workhorse/calibration/camera_parameters.json
python -m pytest experiments/g1-workhorse/test_native.py experiments/g1-workhorse/test_evaluation.py -q
```

Pi0.5的4.53环境运行native测试加 `-k 'pi05 or missing or resize'`，Qwen3测试在Psi0环境执行。
设置 `G1_TEST_ROBOT_BASE=/data/vla-humanoid` 可再检查真实native controller的延迟15tick采样，
不需要GPU或推进物理。`VALIDATION.json`记录本次实际验证范围。
`upstream_sources.json`记录导入前的canonical文件SHA；`source_provenance.json`记录实际评测源。
共享核心只做import路径和原生VLM dispatch适配，几何/flow/RTC算式与原版一致。
保留原文件许可证。数据、模型权重、优化器、token均不包含在本次代码提交中。
