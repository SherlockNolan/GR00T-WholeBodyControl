# RTC20：12%按需预测前缀

2026-10-23用户要求：复用原按需previous生成/注入方案，目标12%，用于缓解RTC示教前缀与部署预测前缀之间的误差分布差异。
此模式显式启用；历史示教RTC基线与checkpoint保持兼容。未自动重启任何正式训练。

## 入口与固定配置

已有H200训练入口继续使用 `h200_profiles/start_train600.sh` / `training_env600.sh`，设置：

```bash
export TRAIN_RTC_ENABLED=1
export TRAIN_RTC_PREDICTED_PREFIX=1
export TRAIN_PREVIOUS_INJECTION=0
```

其中 `TRAIN_PREVIOUS_INJECTION=0` 禁用历史额外条件token路径；新选项启用RTC前缀的late binding。
环境会设置 `G1_SPATIAL_RTC_PREDICTED_PREFIX=1`、`G1_SPATIAL_FEEDBACK_FRACTION=0.12`。
普通模型训练CLI可复用 `examples/G1Spatial/finetune_g1_spatial_receding_v2_rtc_predicted_prefix12.sh`；
它只设置上述模式参数，再调用既有uniform-feedback训练脚本。
需要显式给出本run的 `G1_SPATIAL_FEEDBACK_REQUESTS`、`G1_SPATIAL_FEEDBACK_STEP_PATH`、
`G1_SPATIAL_PREDICTED_PREVIOUS_CACHE`，以及正常的模型、数据和输出参数。

保持均匀query对采样、global132对/264观测、当前state27、原视觉/优化器/LR配置。
不添加previous40条件token，不增加训练主进程的上一轮模型前向，不叠加随机前缀噪声。
RTC固定20tick；余下40tick接受原监督，所有前缀loss继续屏蔽。
训练配置保存 `g1_spatial_rtc_training_prefix_source=mixed_predicted` 和目标比例。

## 原生产端与新约束

仍调用 `examples/G1Spatial/build_predicted_previous_cache.py --rolling --requests-path <本run请求目录>`。
正式run的 `--watch-checkpoints` 必须指向正在训练的输出目录；bootstrap model与续训起点一致。
沿用已经验证的cache启动脚本、GPU/CPU准入与精确PID停止接口；训练和生产端都必须启动。
历史只启动示教RTC且禁用生产端的queue不能直接当作新模式的完整控制器。

生产端从第0个query按因果链生成到请求的through_query；不构建全数据集推理队列。
每轮输出old[20:60]通过既有 `_align_previous_prediction` 转换到**该训练query原有的ground XY/yaw锚点**。
其中old[20:40]才是新的RTC前20tick。世界Z、单位xyzw和腕/手指角语义保持不变。
生产端仍使用训练轨迹里的实际观测；这是模型前缀反馈，不代表重新物理执行后的on-policy观测。

当前训练query的state和GT动作原本就在该锚点中，因此不二次变换、不平移世界监督目标。
本版本没有把训练query的锚点替换成模型预测锚点；后续若增加该模式，必须同时重表达state和GT。

`LateFeedback`按query对选择约12%，仅替换归一化后的前20tick，两条观测同时选中。
已知前缀尾部不足20tick、bootstrap、空洞mask、过期或未来checkpoint均回退原示教条件。
缓存必须有 `rtc_prefix_conditioning=rtc20_predicted_prefix_v1` 契约，且请求目录与当前run完全一致；
旧token-conditioning缓存、其他run缓存不允许作为RTC缓存消费。
保留6500步硬上限、1000步提前刷新、checkpoint跟随及原注入guard。
默认fresh run从首个5000 checkpoint后开始，5k–10k按原方案ramp到12%；续训按原步数计算。

## 指标与验收

- `component/metric/rtc/predicted_prefix_fraction`：实际样本注入比例。
- `component/metric/rtc/predicted_prefix_target_fraction`：当前ramp目标。
- `component/metric/rtc/external_cache_enabled`：此显式模式为1，历史示教基线为0。
- 原 `component/metric/previous/predicted_fraction`、cache年龄、coverage保留，原guard继续适用。
- prefix_steps应约20、监督suffix约40；bootstrap及episode尾部可不足。

单元测试验证成对12%、时间/锚点转换、targets/state逐值不变、仅前20替换、历史缓存拒收、
真实小型action head前向反向与所有前缀loss屏蔽。
`check_rtc_prefix_feedback.py --model ... --dataset ... --output <新目录>` 复用真实生产端和消费端，
用明确冻结checkpoint检查100个消费batch；它不是持续训练或闭环成功率验证。
正式训练启动后仍须观察至少100优化步的实际比例与每次checkpoint切换，随后做相同场景的闭环对照。

## 2026-10-26 统一发布

`examples/G1Spatial/finetune_final_version.sh`现在显式选择RTC预测前缀模式，
与`finetune_g1_spatial_receding_v2_rtc_predicted_prefix12.sh`一致；后者需提供本run缓存/请求路径。
原生Psi0/Pi0.5的同一契约在各仓库`archive/20261129T064933Z_workspace_legacy_58901286/rtc_predicted_prefix12/training_contract.json`。
相机选择由数据/模型profile明确指定，`TRAIN_VIDEO_KEYS`可选择原右目或原双目；
不能把单目/双目模型直接互换。最新启动校验允许显式RTC前缀注入，并继续拒绝旧eager注入。

训练只在启动前检查资源和所有权，运行后持续至完成或明确停止；
保留数据质量检查及producer准入，不用运行期CPU负载停止learner。
