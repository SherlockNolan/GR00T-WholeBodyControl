# Camera Spatial85 / previous30：三种原生 backbone 的统一入口

本目录对应2026-11-05正在训练的相机Spatial架构。GR00T保留原生AlternateVLDiT；
Psi0保留原生6层、1536维ActionTransformerModel；Pi0.5保留原生18层、1024维Gemma
AdaRMS action expert及冻结PaliGemma逐层prefix K/V。保留原生图像token不除额外sqrt维度、语言侧不重复乘sqrt维度，以及视觉patch/LayerNorm的FP32保留规则。各自VLM保持原生；只对齐Spatial
输入输出、数据、增强、previous、监督、时序预算和上下游时间/相机接口。
`backbone.json`选择本仓库种类，不能在一个环境中静默切换backbone。

## 数据和时间

- 真正10Hz双目RGB和逐帧Isaac optical-Z深度；训练query间隔0.1s，覆盖全部三个0.3s相位。
- 外部视觉输入`[4,2,320,320,3]`uint8，时间`t−0.9/−0.6/−0.3/t`，物理左/右目顺序。
  保留标定的outer-square crop。Psi0的原生Qwen processor内部处理；Pi0.5内部保留原生224
  resize和[-1,1]归一化，外部不会再次中心裁剪或改变左右目。
- 实测state`[13,85]`，0.1s间隔，覆盖1.2s：腕/手指20＋六点XYZ18＋xyzw四元数24＋真实body23。
  body关节必须按`g1_camera_spatial/body.py`命名取值，缺失就拒绝，不能用动作GT补实测。
- action`[45,62]`，20ms间隔：六点XYZ18＋xyzw四元数24＋腕/手指20。六点顺序固定为
  pelvis、左手、右手、head、左脚、右脚。规划周期0.3s＝15tick，底层保留原生10tick窗口。
- 所有几何统一表达在最新实测左目optical相机的完整SE3坐标系；包括实测腰部FK。
  在线只将已接纳轨迹作为previous，重投影到本次真实相机；不把返回时间当新轨迹起点。

## previous与共享编码器

previous为上一轮输出`[15:45]`，对齐本轮`[0:30]`。
**三模型的previous与当前action调用同一个编码器实例/同一组权重**。
Psi0复用`native.action_proj_in`，Pi0.5复用`action_in_proj`；保留原生时间网络。
previous使用干净时间编码、共享位置编码和专用segment标记，缺失位置mask掉；
没有第二个previous MLP，不在decoder内重复抽dropout/噪声。

默认step5000后目标：10%真实模型因果previous、10%dropout、50%正向随机游走、30%GT。
5000前模型分支回退GT，因此GT40%、dropout10%、walk50%。GT回退绝不计作模型注入。
历史state/RGBD采用同一Workhorse式后向SE3随机游走，并叠加观测高斯噪声和历史遮蔽；
当前真实相机锚点保持不变，未来GT标签保持干净。腕/指/body归一化具有物理std下限。

训练均匀抽取同episode相隔0.3s的query对，沿用[first_queries,following_queries]布局。
sampler先确定真实训练draw及10%模型分支，只发布后续128step的精确需求，不用ready bank替换采样。
Trainer消费batch时再读取缓存，以该rank实际optimizer step检查年龄；预取阶段不判缓存命中。
换模型checkpoint清空有限CPU中间因果状态，不发布未请求的中间query，也不重标缓存年龄。
每条previous都从该相位第一个观测完整自回归roll-in，只有首个query是masked previous；
中间绝不用GT warm start。producer跟随**当前训练输出**，namespace绑定run/数据/标定/统计，
检查点age≤6500，拒绝过期、未来或foreign缓存。进度使用本机私有`/dev/shm`目录。

## Loss和优化

主监督为干净GT：物理六点位置/相对位置、SO(3)角速度/端点、手腕和手指损失。
统一时序项包含对GT的段内速度/加速度误差，以及对上一源轨迹的位置/速度/加速度误差。
随机游走之前保存clean reference；真实模型previous作为可被GT纠正的软参考。
跨query权重用C2曲线：tick0约0.1，tick14为1，tick30降到0。
直接GT主损失在0–14关闭，15起为1−previous权重并严格渐入；GT速度/加速度覆盖全query。
无额外独立连续性项。所有主损失按每通道尺度归一化，旋转用SO3三维误差，不对四元数做z-score。
位置/腕/指归一化尺度下限5mm/0.01rad/0.02rad；旋转flow尺度计入0.5rad/轴源噪声方差。
时序每阶/每通道有独立示教std和物理下限，随checkpoint保存camera_spatial_loss_normalization.json。时序总项≤最终loss的15%，
缩放预算detach，保留时序梯度。没有训练RTC固定前缀或推理端第二层seam blend。
三者相同4步SO(3)/欧氏flow积分；native decoder使用各自原生时间约定的等价映射。

默认只训action head，50k步、global132对/264观测（五卡各27对容量，3对零loss填充并修正DDP均值）、AdamW fused、LR2e-5、warmup1000、
cosine至0、weight decay7e-5、seed42。每3000步保存，保留最新3份；5000额外保存一次，
所有rank共同保存RNG。VLM冻结/BF16，action head参数FP32、CUDA autocast BF16。
无运行中资源占用/他人程序/注入比例触发的训练终止器。

## 准备与训练

先使用各仓库原生环境。Psi0需要Transformers4.57的Qwen3-VL；Pi0.5保留4.53.2。
Pi0.5所需AdaRMS Gemma实现随本包隔离提供，不覆盖环境内Transformers文件。
所有底座、processor、tokenizer均须是本地文件，不隐式下载。只发布代码，无数据/ckpt。

```bash
python workspace_ops/camera_spatial/export_dense.py --help
python workspace_ops/camera_spatial/prepare.py --source-manifest /data/source.jsonl --output /data/prepared
python workspace_ops/camera_spatial/train.py --prepare-only \
  --manifest /data/prepared/manifest.jsonl \
  --calibration workspace_ops/camera_spatial/calibration/camera_parameters.json \
  --output /data/runs/new-camera-spatial
```

`export_dense.py`默认相机Spatial模式；输入需要dense实测FK/腕指/body23和50Hz动作。
prepared源图像应为真实10Hz只读mmap，不能由稀疏旧视频复制帧凑数。
相机/统计/manifest在训练和checkpoint中再次绑定验证。新架构需重新拟合统计与初始化优化器，
不能把旧地面坐标、state78/action74或previous40 checkpoint当作兼容续训。

正式训练（在对应backbone仓库根目录）示例：

```bash
torchrun --standalone --nproc-per-node=5 workspace_ops/camera_spatial/train.py \
  --manifest /data/prepared/manifest.jsonl \
  --calibration workspace_ops/camera_spatial/calibration/camera_parameters.json \
  --output /data/runs/new-camera-spatial --base-model /models/NATIVE_BASE \
  --feedback-root /data/cache/new-camera-spatial \
  --feedback-control-root /dev/shm/g1-camera-UNIQUE_RUN \
  --feedback-start-step 5000 --feedback-lookahead-steps 128 \
  --global-batch-size 132 --max-steps 50000 --save-steps 3000 \
  --swanlab-project YOUR_PROJECT --swanlab-run YOUR_NEW_RUN
```

Psi0另加`--processor-path /models/psi0-vlm --vlm-config /models/psi0-vlm/config.json`；
`--base-model`必须包含完整原生VLM和action_model，缺少transformer/time/view矩阵会报错。
Pi0.5使用已转换的完整原生PyTorch checkpoint（含`paligemma_with_expert`），另加
`--processor-path /models/pi05/paligemma_tokenizer.model`。新state/action/Spatial边界层重新初始化；
Psi0原生transformer、Pi0.5原生Gemma expert和时间网络必须严格加载，不能静默随机初始化。
GR00T使用本仓库原生预训练权重，保留实际在H200验证的原生DiT/Spatial初始化。

在显式选定的另一张卡上启动原生生产器，勿与学习器共用GPU：

```bash
CUDA_VISIBLE_DEVICES=YOUR_PRODUCER_GPU python workspace_ops/camera_spatial/produce_previous.py \
  --run /data/runs/new-camera-spatial --manifest /data/prepared/manifest.jsonl --batch-size 32
```

生产器等待完整checkpoint标记；用真实生成/命中和age记录验证供需，不用存活状态冒充达标。
GR00T已有实测容量记录；新Psi0/Pi0.5尚未测全规模GPU吞吐，不宣称能照搬同一batch速度。
可用`--feedback-validation-gate`绑定自身容量验收，gate必须匹配本run namespace。

## 推理与闭环

```bash
python workspace_ops/camera_spatial/serve.py --model-path /data/runs/new-camera-spatial/final --port 8357
python workspace_ops/camera_spatial/run_suite.py --help
```

三者使用同一`G1CameraSpatialPolicy`、完整相机SE3转换和真实body23历史；每query只计算一次
VLM，Pi0.5冻结prefix K/V在四个expert步骤中只读复用。上下游输出为世界坐标六点/腕指轨迹。
`controller.py`复用原生MuJoCo/WBC/10tick采样及已过期tick跳过规则；无RTC锁定。
`run_suite.py`沿用已成功的private-runtime和物理评分链路，默认只预检，显式`--run`才跑物理。
需要完整安装的机器人仓库、场景资产、低层策略、相同的collection接触/物理配置和标定双目。
各任务使用各自的物理成功标准，不能把某一任务接触preset套到其他任务。

验证范围记录在`VALIDATION.json`：真实原生小模型前反向、冻结、共享编码器双路径、
条件影响、保存重载、缓存因果/age/namespace/5k门槛、相机/时间和输入格式。
CPU小模型验证不代表Psi0/Pi0.5已完成全量训练或物理闭环。发布不改变原生VLM/decoder；历史分支和checkpoint保持可追溯。

## 同架构完整续训

已有相机Spatial85/previous30完整checkpoint可添加
`--resume-from-checkpoint /data/runs/OLD/checkpoint-N`。必须沿用同一manifest、相机标定和输入输出normalizer，
在新output中保留其归一化/数据合同文件，再使用相同max_steps总目标；不是追加该数量步骤。
恢复完整模型、optimizer、scheduler和全部rank RNG，不重新warmup或重置学习率。
Bootstrap以真实N命名，所有rank在目录检查后同步；FP32 action head不经BF16中转，冻结参数按原生精度恢复。
RESUME_VERIFIED.json及RNG_RESUME_RANK*.json记录实际恢复状态；不允许用只有权重的目录冒充全状态恢复。

完整归一化公式与权重见[LOSS_NORMALIZATION.md](LOSS_NORMALIZATION.md)。
