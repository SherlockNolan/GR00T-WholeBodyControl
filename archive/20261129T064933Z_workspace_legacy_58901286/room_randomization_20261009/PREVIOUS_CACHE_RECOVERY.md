# GR00T previous 缓存恢复与防回归

2026-10-10 的 2000 条/任务训练在 14k step 实测 `predicted_fraction` 近 0。
根因是训练端和生成端都使用 6500 step 有效期：缓存中 4031 个 episode
来自 step 0/5000/10000，其中前两批共 2800 个在 14k 时被训练端丢弃。

沿用 5000 条续训的 stale-while-refresh 约定：

- 训练端 `G1_SPATIAL_FEEDBACK_MAX_AGE=6500`，fresh/续训都只允许读取最近 6500 步内生成的缓存；
- 生成端 `G1_SPATIAL_FEEDBACK_PRODUCER_MAX_AGE=6500`，继续刷新；
- 训练启动前，恢复 checkpoint 必须有至少 30% 数据 episode 的可用缓存；
- 训练中按最近 500 step 的 `predicted_fraction` 监控。恢复后前 5000 step
  低于 12% 熔断，之后低于 15% 熔断；连续两次检查低于阈值时，只停止
  本实验的精确 torchrun PID。

入口是 `train_room_random200_4gpu.sh`，熔断器是
`guard_previous_injection_4gpu.sh`。完整状态续训须设置 `RESUME_STEP`，
入口会校验 optimizer、scheduler、trainer state 和四张卡的 RNG 状态，
并使用单独的 `train_resume_<step>.log`，避免旧日志污染熔断判断。
不能只看目标 18% 或缓存文件数量，必须核对实际训练指标。

恢复段的独立 SwanLab run 由 `sync_room_random2000_resume10k_swanlab.sh`
持续同步，避免与旧的 10k–14k 失效指标混在同一曲线。
`queue_room2000_fresh_eval180_4gpu.sh` 是等待训练完成的自动闭环队列：
先生成训练集未见过的 30 个范围内场景，与 30 个已验证的几何＋视觉
范围外场景合并，再用 320×320 视觉链路在六卡机 GPU 0–3 跑
每任务 5+5 场景、每场景 3 次，共 180 次。


## 2026-10-12：续训 checkpoint 监视路径修复

r6 的生成器 `--model-path` 和 `--watch-checkpoints` 都指向旧 50k run。
训练却写入 r6 输出；两路生成器一直停留在 50000。实测每1000步
注入均值：55k段0.11955、56k段0.06098、57k–69k段全部0。
6500步有效期判断正确；失效原因是生成器未跟随模型，不能放宽有效期。

r6 checkpoint-55000 保存时注入正常；后续 checkpoint 保留为失效证据。
修复 run：`g1-spatial-room2000-uniform-demand12-tail15k-20261012-r7-watchfix`。
复用参数化 canonical launcher，从 r6 checkpoint-55000 完整恢复 optimizer、
scheduler 和四rank RNG；保持余弦 origin50000/end70000、global batch132 pairs、
12%目标、6500步缓存有效期、原previous噪声与数据。使用独立曲线。

生成器 bootstrap 指向 SOURCE_RUN/checkpoint-RESUME_STEP，watch 必须指向
新 RUN_OVERRIDE 的输出目录。训练自动启动持续注入守卫：初始化500步后，
两次连续500步窗口低于目标的80%即停止本run精确torchrun进程，禁止依赖评测。
每个保存的新checkpoint都须验证两路model_loaded切换，不可以只验启动时100步。

实际恢复验证：55000–55100 共11个metric报告，predicted_fraction平均
0.12052342、unavailable_fraction为0、缓存年龄至5100；两路均加载55000
并有新提交。producer提前1000步刷新requested prefix；9项需求缓存测试通过。
后续checkpoint切换仍由持续监控和最终评测门槛验证。
