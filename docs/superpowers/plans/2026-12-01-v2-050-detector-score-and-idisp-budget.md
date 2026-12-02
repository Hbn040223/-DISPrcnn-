# 半宽双目整帧加速与低质量候选修复方案

> 服务器端到端 P95 ≤100 ms，板端 P95 ≤200 ms。近车精度同时通过回归。iDisp 框对数与低质量入口用于定位瓶颈。

**目标**　从 `experiment/mobilenetv2-050` 的 `best_r2.pt` 出发，减少低质量双目框带来的后端计算，让 0.5× 编码器节省的时间体现在整帧 P95 上，同时保住近车输出和测距精度。

**方法**　用原 `加速@9010f95`、原半宽版和修复后的半宽候选做固定速率整链路对照。先做只调 `objectness` 的 `joint_iou` 短训。通过精度回归的候选直接测速。用逐帧记录判断收益是否来自低质量框减少、iDisp 时间下降和排队缩短。

**技术栈**　PyTorch、现有 `stereo_yolo26_pan` 一对一检测头、KITTI Stereo 2015、KITTI Tracking／MOTS、现有 near10 评估和回放入口。

**依据**　[原候选减框方案](2026-11-25-v2-050-candidate-reduction.md) · [原服务器 10 Hz 口径](2026-11-25-mobilenetv2-050.md) · [Orin 5 Hz 实测](../../2026-11-26-jetson-native-5hz-results.md) · [定位与排序方案](../../../../YOLO26-v2-050/docs/superpowers/plans/2026-11-27-stereo-detector-supervision-and-ranking.md) · [D0–D2 实测](../../../../YOLO26-v2-050/outputs/v2-050/nearcar-plan-final-20261127.97jH9f/round-2/round-2.md)

## 已完成的对照

| 实验 | 可复用结论 |
| --- | --- |
| 原 1.0× `加速@9010f95` | 40 帧同口径 CPU 对照用 `foreground_evaluation.pt` 和 `score=0.40`，iDisp 入口 50 对，近车命中 18/23。历史 GPU 回放为 51 对，最终用本轮同卡实测数作比较。 |
| 同一 `best_r2.pt` 阈值扫描 | 已从 0.40 扫到 0.70。0.40／0.45／0.48 的入口为 104／83／77，对应原 20 个近车 ID 全保。0.50 已漏 `000058_10:2`。采用已有 0.48 工作点作对照。 |
| D0–D2 整个检测器微调 | 已各跑 1,200 步，使用 `floor`。D2 将入口从 77 降到 55，40 帧近车从 20/23 降到 19/23，共同像素 EPE 上升。这一结果用于说明减框与几何变化的代价。 |
| D0 延长训练 | 已拿到 4,800 步检查点。原数据下扩大整个检测器训练预算，仍没有同时通过 40／33 帧回归的工作点。 |
| 只调一对一 `objectness` 的 `floor`／`joint_iou` A/B | 11 月 25 日方案已写出。已查的权重与结果归档有整检测器 `floor` 训练，暂未找到半宽 `best_r2.pt` 上该单变量 A/B 的训练结果。 |

[半宽阈值和逐框记录](../../../../YOLO26-v2-050/outputs/v2-050/box-diagnosis/v2-050.json) · [1.0× 逐框记录](../../../../YOLO26-v2-050/outputs/v2-050/box-diagnosis/v2.json) · [1.0× 历史 GPU 回放](../../../../YOLO26-experiment/outputs/gpu2-review-2026-11-25/r2-fp32-5hz.json) · [D0 延长训练记录](../../../../YOLO26-v2-050/outputs/v2-050/nearcar-plan-final-20261127.97jH9f/round-6/round-6.md)

## 基线和验收

- 半宽微调基线 A 为 `outputs/v2-050/formal/best_r2.pt`、`score=0.48`，SHA-256 为 `dd9990d5435d5da9696437009449bda4713d5d41a196a2d495e7363a3abd8095`。建议实施时从 `86e15ff` 另开实验工作树，复用现有评估入口。
- 整帧速度基线 O 为 `加速@9010f95`、1.0× `foreground_evaluation.pt`、`score=0.40`，权重 SHA-256 为 `72437491e3fded8099a7fdf26547518f55f6a6754880950a08d57f2bd8f41b1b`。O 使用原生 FP32 和该提交的逐档代价体。同卡回放使用相同图像、标定、速率、TF32 设置、计时边界和返回字段。账面 50 对是原 CPU 参照，最终以同卡实测的 O 入口数为准。
- 半宽精度和微调对照统一用全图 FP32、关闭 CUDA matmul 和 cuDNN TF32、`legacy_clamp`、top-K 500、同类 paired NMS IoU 0.50、15 米粗筛、有效测距 ≤10 米输出。iDisp 用 `fixed_56`、33 档、聚合宽度 32、`bmm` 和 FP32 聚合。右窗模式为 `off`，Car Mask 像素阈值沿用原权重。
- 40 帧沿用 `range-dedup`、Mask 去重 IoU 0.50、复核框 IoU 0.45 和双目 IoU ≥0.50 的一对一匹配。33 帧沿用历史 `range`，按左框 IoU ≥0.50 和最终 10 米距离判定一对一匹配。合格框、忽略标注和样本分母沿用各自口径。
- 在 40 帧扫描阈值并锁定候选，33 帧只做开发回归。另冻结未用于训练或选阈值的留出序列，按 drive、帧哈希和 GT ID 查重。已有 273 帧用于压力测试。留出集从现有定位方案继承纳入下限和匹配规则，逐类统计以 Car 为主。
- 按历史口径采用服务器 **10 Hz**、板端 **5 Hz**，每轮 **120 秒**。端到端延迟从双目帧计划到达时刻计到检测与距离结果对上层可用，包含排队、预处理、拷贝、检测、筛选、iDisp 和输出。预解码回放从已解码内存帧入口计时。板端最终复核使用实际部署入口、输出和运行配置。

| 检查项 | 原权重历史值 | 拟定通过条件 |
| --- | --- | --- |
| 40 帧近车成对命中 | 20/23 | 原 20 个 `frame_id + GT ID` 全部保住 |
| 40 帧一物一对 | 19/23 | 至少 19/23，逐车报告重复的变化 |
| 40 帧 Car 误报 | A 为 18 | 误报 ≤18 |
| 33 帧原近车命中／误报 | 48/63／22 | 原 48 个 ID 全部保住，误报 ≤22 |
| 留出集近车 | 冻结清单后同批跑 A | 原命中 ID 全保，误报不增加，绝对召回单列 |
| 有像素真值的共同近车 | 原权重配对评估 | 同 GT 共同有效前景 EPE 增量 ≤0.02 px、D1 增量 ≤0.2 个百分点，固定前景分母覆盖下降 ≤1 个百分点 |
| 服务器端到端延迟 | 同卡重测 O／A | **10 Hz，120 秒内完成 1,200/1,200 对，含排队 P95 ≤100 ms** |
| Jetson Orin NX 端到端延迟 | 同板同功耗重测 A | **5 Hz，120 秒内完成 600/600 对，含排队 P95 ≤200 ms** |
| 半宽和候选的实际加速收益 | 以同设备同负载的 O／A 为准 | 候选相对 A 的 P95 下降才能确认修复带来加速。候选相对 O 的 P95 下降才能确认整套半宽方案兑现了原加速版之上的速度收益。两项分别记录 |

记录原版约 50 对、半宽版 77 对、半宽版的 30 对两目均低 IoU 入口，并按每帧入口量、低质量类型和对应耗时定位瓶颈。表中精度、整帧 P95 与完成数决定验收。独立集缺真实像素视差时，报告近车命中、≤1 米距离合格率和 10 米翻转，将像素精度验收保留在有真值的样本上。

## 文件与分工

| 文件 | 用途 |
| --- | --- |
| [`src/lightbackbone_stereo_yolo/anchorfree_training.py`](../../../src/lightbackbone_stereo_yolo/anchorfree_training.py)、[`detection.py`](../../../src/lightbackbone_stereo_yolo/detection.py) | 复用一对一分配和 `floor`／`joint_iou` 损失 |
| `scripts/train_one_to_one_objectness.py` | 实施时新增独立训练入口，严格加载原权重、冻结模块、输出候选权重和训练证据 |
| [`scripts/evaluate_edge_near10.py`](../../../scripts/evaluate_edge_near10.py)、[`scripts/evaluate_edge_mask_generalization.py`](../../../scripts/evaluate_edge_mask_generalization.py) | 分别复用 40／33 帧历史匹配口径，记录逐阶段、逐 GT 结果 |
| [`scripts/benchmark_edge_stream.py`](../../../scripts/benchmark_edge_stream.py) | 复用固定速率、已解码帧回放与独立 profile |
| `outputs/v2-050/detector-score-budget/` | 归档权重和清单哈希、候选统计、病例、测速与验收报告 |

## 任务 1　复用已归档基线

- [ ] 冻结权重、OpenStereo 提交、训练 160 帧、40／33 帧评估清单、标定和图像顺序。归档 SHA-256、实际代码提交、推理配置和脚本命令。训练只使用原 160 帧，第一轮沿用原标注和分配规则。
- [ ] 从归档读取 40／33 帧的原命中 ID、误报、入口和逐框记录，固定 A 为 `best_r2.pt` 的 0.48 工作点。当前入口若有差异，只跑一次原权重 0.48 确认口径。只有原 ID 或阶段统计对不上时才诊断差异。沿用已有阈值扫描和低 IoU 候选分账。
- [ ] 在服务器 10 Hz 先测 O／A 整链路，并用同帧前端分段与零 iDisp 入口帧核对半宽实际省了多少时间。单独关联多框帧上的低质量候选、iDisp 和排队，留作候选配对基线。历史 5 Hz 的 47.31 ms 只作为历史点，10 Hz 基线重新计时。

## 任务 2　冻结几何，只训练一对一分数分支

| 实验组 | 初始权重 | 更新内容 |
| --- | --- | --- |
| A | `best_r2.pt` | 复用归档的 0.48 工作点 |
| B | 同一 `best_r2.pt` | 只更新 `detector.one_to_one_levels.*.objectness.*`，沿用 `floor = 0.5 + 0.5 × min(IoU_L, IoU_R)`。C 通过精度且服务器整帧 P95 下降后再补做归因 |
| C | 同一 `best_r2.pt` | 首轮只跑本组。训练范围同 B，分数目标为 `joint_iou = min(IoU_L, IoU_R)` |

- [ ] 实施 `scripts/train_one_to_one_objectness.py`，CLI 参数为 `--weights`、`--openstereo-source`、`--dataset-root`、`--train-json`、`--score-target floor|joint_iou`、`--steps`、`--device`、`--output`。使用新建 AdamW，学习率 `1e-4`、weight decay `1e-4`、batch 1、FP32、seed 17。B/C 共用同一预生成帧序，各更新 **480 步**，即 3 个完整 epoch。归档第 160、320、480 步，首轮只用第 480 步选工作点。
- [ ] 调用 `training_forward_anchorfree` 的现有损失，沿用原权重的一对一 `legacy` 分配、`legacy_clamp`、原正负样本与 ignore 规则，`one_to_one_rank_weight=0`，`mask_weight=0`、`disparity_weight=0`。优化器只纳入一对一 `objectness` 张量，冻结模块保持 eval。保存全量模型包，记录实际可训练张量名、初始权重 SHA、分数目标、数据 SHA 与步数。
- [ ] 做 1 个有效更新的预检。核对 B/C 的分配 ID 一致，并在固定输入上逐元素比较更新前后的类别 logits、`box6`、共享特征与冻结参数／buffer。预检通过条件是可训练 `objectness` 有变化且梯度有限，其余张量完全一致。含左框单边标注、一帧无有效双目正样本的运行应保持有限损失并遵循原 ignore 规则。预检模型与正式训练隔离。
- [ ] C 在 40 帧先报告固定 0.48，再用阈值 `0.20–0.60`、步长 `0.02`，另含 0.45、0.55，寻找保住原 20 个命中 ID、一物一对 ≥19、误报 ≤18 的工作点。对通过精度门的点做同卡 10 Hz 短回放，按实际含排队 P95 选点，并列时优先误报更少的点。锁定后跑 33 帧回归及正式计时。新增漏检逐车定位分数门、NMS 或 10 米门。iDisp 入口数用于解释结果。
- [ ] C 通过两套开发集且相对 A 确有整帧收益后补 B。复用同一帧序、训练范围和阈值选择规则。对比 C 与 B 判断分数目标的独立贡献。

## 任务 3　服务器与板端的整帧验收

- [ ] 通过 40／33 帧验收后，冻结候选权重、阈值和推理参数。对基线与候选使用同一份留出清单，复核逐车命中、误报、距离和正好跨过 10 米门槛的病例。在有核验双目框的子集另报双目召回。有共同真值视差的样本使用上表的 EPE、D1 和覆盖门。
- [ ] 服务器在同一张空闲 RTX 6000 Ada、相同已解码帧顺序、相同输入输出与计时设置下，以 `O → A → 候选 → 候选 → A → O` 顺序各跑 **10 Hz、120 秒**。A 与候选固定同一后端，O 保留原分支代价体并记录差异。报告服务与含排队 P50/P95、完成数、超时和积压。出现其他进程占卡时重测受影响的配对轮次。
- [ ] 板端在同一 Orin NX、同一功耗模式、时钟和同批帧上比较 A 与候选，原 1.0× O 能在相同条件运行时同轮加入。用 **5 Hz、120 秒**、部署时实际启用的预处理、推理精度和输出链路验收。冻结回放应覆盖常见帧与近车多框帧。若换精度或 TensorRT 引擎，在该运行配置上重查逐车精度。记录温度、功耗、完成数、丢帧、积压和含排队 P95，注明循环回放和实际部署输入的计时边界。
- [ ] 在独立 profile 轮逐帧记录编码器、检测头、筛选／去重、iDisp、回传与排队。按 A 冻结零入口、轻负载和多框帧，比较同一批帧的入口类型和时间差。用候选相对 A 的结果判断低质量框修复带来的时间收益，用候选相对 O 的结果判断半宽方案的整帧收益。入口比 O 多的候选仍照常按时延与精度验收。

下列是 FP32 回放入口，服务器的 `STEREO_RATE_HZ=10`，板端原生对照为 `5`。采集分项时追加 `--profile`。O 在 `9010f95` 工作树使用相同输入、FP32、原 R2、`score=0.40` 默认值和相同回放频率，Python 入口同时将 `torch.backends.cudnn.allow_tf32` 置为 `False`。O 自带逐档代价体和 `off` 等价路径，命令省去该提交尚未提供的 `--score`、`--right-roi-mode`、`--idisp-cost-backend`、`--force-fp32-aggregation`、`--no-cudnn-tf32` 参数。板端实际部署为其他后端时，用该后端的完整入口重复精度与计时。

```bash
PYTHONPATH=src:scripts python -c 'import torch; torch.backends.cuda.matmul.allow_tf32 = False; from benchmark_edge_stream import main; main()' \
  --openstereo-source "$STEREO_OPENSTEREO" --dataset-root "$STEREO_KITTI" \
  --split-json "$STEREO_VAL_40" --calibration-zip "$STEREO_CALIB" \
  --weights "$STEREO_WEIGHTS" --score "$STEREO_SCORE" --device "$STEREO_DEVICE" \
  --near10-policy range-dedup --near10-prefilter-m 15 \
  --near10-mask-iou 0.50 --near10-review-box-iou 0.45 --right-roi-mode off \
  --precision fp32 --idisp-cost-backend bmm --force-fp32-aggregation --no-cudnn-tf32 \
  --rate-fps "$STEREO_RATE_HZ" --duration-s 120 --output "$STEREO_REPLAY_JSON"
```

## 任务 4　根据端到端结果决定下一步

- [ ] 只在分数实验仍被几何错误限制时进入下一阶段。把仍进入 iDisp 的低质量框按左眼达标／右眼不达标、左右都不达标、两眼配错 GT 及框中心差将远车估近分账。保留原 20／48 辆近车分数门前的候选和右框误差，核对误抑制与框本身错误。
- [ ] 先对照已有 D1／D2 的右框监督和误差结果。若仍有可定位到右中心或右宽的剩余问题，记录病例、可信右框来源、可测试的回归改动和验收方式，再决定是否开新的右框实验。
- [ ] 若低质量入口已减少但整帧 P95 持平或上升，先用零入口帧和实测分段确认瓶颈集中在前端、同步、后处理新增开销还是排队。该结果只说明减负，下一轮针对对应耗时做单项 A/B。若精度回归出现新增漏检，优先保留近车并分析掉点发生的阶段。

## 结果判定

交付两张设备结果表，各含精度、整帧 P95、吞吐、完成数与积压，以及候选相对 A／O 的配对时延变化。**精度回归通过、服务器 P95 ≤100 ms、板端 P95 ≤200 ms、两端按冻结速率完成全部输入**，才算达到本轮总目标。候选变化的低质量框数、iDisp 入口和分段计时作为解释证据。
