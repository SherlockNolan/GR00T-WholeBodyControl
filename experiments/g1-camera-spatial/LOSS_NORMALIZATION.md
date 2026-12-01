# Historical normalized-loss proposal (inactive)

The active3/3 recipe uses the original physical loss and a15% total temporal cap.
Input/output affine normalization remains; empirical per-channel loss scaling is OFF.
See [README.md](README.md) for the active contract. The text below is historical.

# 归一化loss实现：相机Spatial85 / previous30，三种原生backbone共用

本文件对应`camera-pairs-normalized-executed15-temporal15-v2`。
归一化作用于损失里的误差尺度；输入输出坐标系、动作GT和部署的世界坐标恢复不变。
它不是把总loss压到0–1，也不是按当前batch的loss动态除权。

## 1. 两份统计文件的职责

`camera_spatial_normalization.json`是原有输入输出normalizer，覆盖全部训练query。
欧氏动作采用`z=(a-offset)/scale`；模型的估计先恢复物理量，再计算下面的误差。
续训原样继承这份文件，不能偷偷改它来降低loss。

`camera_spatial_loss_normalization.json`只保存新的旋转flow及各阶时序误差尺度。
从每个训练episode均匀选择8个真实query拟合；当前800条对应6400个query，
不使用评测数据，不读取图像。文件随checkpoint保存，反馈namespace也绑定它。

## 2. 欧氏主损失

对每个XYZ、手腕、手指通道使用独立尺度：

```
position_scale[d] = max(action_normalizer_scale[d], 0.005m)
wrist_scale[d]    = max(action_normalizer_scale[d], 0.01rad)
finger_scale[d]   = max(action_normalizer_scale[d], 0.02rad)
normalized_error = (prediction_physical - GT_physical) / scale
L_group          = weighted_mean(normalized_error²)
```

差值已抵消offset，因此不能再从误差里减一次均值。
例如尺度10cm、误差1cm，对应归一化误差0.1、平方0.01。
若通道std仅10微米，误差1mm会产生10000的平方误差；位置5mm下限将其限制为0.04。
下限是归一化尺度，不是允许机器人出现多大的误差，也不是额外测量噪声。

相对位置损失仍监督六点两两相对XYZ，使用
`pair_scale[i,j,d]=sqrt(position_scale[i,d]²+position_scale[j,d]²)`。
这是稳定的尺度近似，没有估计跨点协方差，不是完整协方差白化。

## 3. 旋转必须在SO(3)三维误差上归一化

四元数保持单位范数、offset0/scale1；不对四个分量独立加减均值或除std。
q和−q表示同一旋转，直接四元数z-score会破坏这一几何关系。

沿用原生SO(3) flow：

```
q0     = q_actual * Exp(epsilon), epsilon ~ N(0, 0.5² I)
omega  = Log(q0^-1 * qGT)
qt     = q0 * Exp(t * omega)
qhat   = qt * Exp((1-t) * omega_pred)
```

每个点有一次SO(3)源噪声，整段45tick共享，避免逐tick独立噪声制造抖动。
为6个点×3个轴拟合示教角差`d=Log(q_actual^-1*qGT)`的std，使用：

```
rotation_scale[k,axis] = sqrt(Var(d[k,axis]) + 0.5²)
L_rotation_flow       = weighted_mean(((omega_pred-omega)/rotation_scale)²)
L_rotation_endpoint   = weighted_mean((Log(qGT^-1*qhat)/rotation_scale)²)
```

方差相加是用于损失加权的尺度近似，不宣称是非交换SO(3)乘积的精确方差。
计入源噪声后，即使某点姿态几乎不动，尺度也至少0.5rad/轴。
当前真实数据拟合结果为0.5007–0.5315rad/轴。
这不是最终旋转误差指标；实际角度精度继续看物理`rotation_rmse_rad`。

## 4. 主损失的分组权重保留

```
P = 8.5*(L_position + 0.25*L_relative_position)
    + L_rotation_flow + 0.3*L_rotation_endpoint
    + 4*L_wrist + L_finger
```

组内对维度求均值，再按有效时间和GT权重求均值，不把14个手指通道直接累加成14倍。
保留上述原有组权重，所以“归一化”不表示各组贡献必然相等。

直接GT权重在tick0–14为0，tick15起与previous权重互补渐变，tick30起为1。
previous从tick0的0.1平滑升至tick14的1，再平滑降至tick30的0。
tick15的GT/previous约0.002218/0.997782，tick22为0.5/0.5。

## 5. GT速度、加速度监督覆盖全query

没有额外独立的速度连续性正则。位置/手关节使用20ms差分；旋转使用共同相机锚点中的空间增量：

```
v[i]     = (p[i+1]-p[i])/0.02
a[i]     = (v[i+1]-v[i])/0.02
omega[i] = Log(R[i+1]*R[i]^-1)/0.02
alpha[i] = (omega[i+1]-omega[i])/0.02
```

45tick有44个一阶和43个二阶差分；覆盖前缀及14→15接缝。
监督的是预测与示教的速度/加速度差，不是要求速度、加速度为0。
只有直接GT主监督屏蔽0–14，GT导数监督不屏蔽该区间。

每阶、每通道分别统计std，并设物理下限：

| 组 | 值尺度下限 | 速度尺度下限 | 加速度尺度下限 |
|---|---:|---:|---:|
| XYZ | 0.01m | 0.10m/s | 1.0m/s² |
| SO(3)角度 | 0.035rad | 0.35rad/s | 3.5rad/s² |
| 手腕 | 0.03rad | 0.30rad/s | 3.0rad/s² |
| 手指 | 0.10rad | 1.0rad/s | 10.0rad/s² |

对`error/max(std,floor)`计算SmoothL1/Huber，转折点是一个归一化单位。
时序尺度是`3阶×56维`：XYZ18、SO3三维18、腕6、指14；不是对24维四元数做差分。
无效stencil不跨越缺失数据，也不因仅剩很短有效重叠而放大权重。

## 6. Previous一致性和总预算

previous一致性包含值、速度、加速度，对齐上一query的`[15:45]`到当前`[0:30]`，
通过完整相机SE3转换，参考端detach。真实缓存模型参考优先；随机游走不直接污染GT参考。
dropout关闭previous有效mask，仍保留GT主损失和全query GT导数监督。

```
S_raw = 0.00504118762977 * GT_derivative_error + 0.01 * previous_error
beta  = stop_gradient(min(1, (0.15/0.85)*P / max(S_raw,1e-12)))
L     = P + beta*S_raw
```

因此时序项最多占最终L的15%，不是简单乘0.15。
beta停止梯度，避免对比值求导抵消时序梯度。
实际实现留有微小FP32舍入余量。所有rank的正权重均值仍满足同一个15%上限。

## 7. 日志、batch与续训

保留物理米/rad误差指标，并新增`loss/normalized/*`分项。
有效batch为132个query对/264观测。五卡各27对容量，其中3对零loss填充，
真实行乘135/132，使DDP均值仍对应264个观测，不把padding计入真实注入比例。

新loss与旧物理单位混合loss数值不能直接比较，续训后数值上跳不自动表示策略变差。
同架构完整续训继承模型、optimizer、scheduler、学习率位置和全部rank RNG；
改变loss的尺度会改变梯度尺度，但不会重置优化器、warmup或总训练步数。
评估精度仍需物理RMSE和闭环成功率，不能只比较归一化总loss。
