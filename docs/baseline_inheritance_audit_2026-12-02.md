# 原版0.5× R2：实验启动前的权重与提交继承审计

日期：2026-12-02。状态：完成只读源码/权重/环境审计及加载级、合成输入检查；没有修改业务源码、安装依赖、训练、图像推理或替换权重。本报告不构成R1/M1已有效的证据。

## 1. 审计结论

**原版best_r2.pt文件本身没有发现被旧候选替换或损坏的证据；存在会改变初始化、解码、Mask阈值和运行环境的真实继承风险，不能直接沿用旧训练命令开跑。**

继续保留原版0.5×为A。源码基础仍是86e15ff加执行前封存的未提交快照，但后续必须使用独立worktree、完整模型初始化和显式运行协议；“用了原权重路径”不等于“完整恢复了原模型”。

| 已核验项 | 实际结果 | 解释边界 |
|---|---|---|
| 本地0.5×文件SHA256 | dd9990d5435d5da9696437009449bda4713d5d41a196a2d495e7363a3abd8095 | 与登记原版一致 |
| 服务器原版文件SHA256 | 同上 | 未发现服务器原文件被D2替换 |
| 本地1.0×文件SHA256 | 72437491e3fded8099a7fdf26547518f55f6a6754880950a08d57f2bd8f41b1b | 保持单独参照 |
| 原版模型状态 | 625条；encoder333、detector154、instance_head138；浮点状态无NaN/Inf | 状态完整不等于质量足够 |
| 本地子模块严格载入 | detector154/154、instance_head138/138，逐张量一致 | 不含本地完整encoder构建 |
| 服务器兼容环境完整载入 | strict载入625/625；载入后逐项与checkpoint一致，骨干MobileNetV2HalfFpn | CPU加载级检查，没有图像前向、GPU质量或速度评测 |
| 归档运行核心源码 | infer、lightstereo_encoder、model、roi四文件与当前本地哈希相同 | 没有据此宣称服务器所有文件/环境完全相同 |
| 旧标准去重兼容 | 3883b59与当前range-dedup的near10_keep在100组合成输入上保留ID一致 | 仅该函数，不替代整链路step0等价 |

## 2. 必须阻止的旧入口继承

### 2.1 通用半宽初始化会重新初始化FPN和adapters

[通用训练入口](<D:/文献/双目测距/轻量化方面/以Mask-CNN 为基础的改进实验/YOLO26-coarse-right-roi/scripts/train.py:671>)在半宽`--init-weights`路径只抽取以下命名空间：

- `detector.`
- `instance_head.mask.`
- `instance_head.idisp.`

随后以`strict=False`载入，代码明确记录“FPN and adapters initialized afresh”。encoder从另一个encoder-init构建，完整best_r2中的encoder/FPN/adapters没有按原模型恢复。这是旧半宽训练的设计，不是新R1/M1需要的初始化。

**处理：** 新组件实验必须先完整、严格载入原模型625条状态，再添加零初始化的新模块。不能用此通用初始化路径替代；新参数missing-key白名单逐项限定，禁止忽略既有encoder等缺失项。

### 2.2 旧right-box修复入口强制切换解码

[旧修复入口](<D:/文献/双目测距/轻量化方面/以Mask-CNN 为基础的改进实验/YOLO26-coarse-right-roi/scripts/train_detector_repair.py:40>)的`configure_stage(..., stage="right-box")`会把`right_offset_mode`改为`signed`，并训练原one-to-one最后输出层。它不是本轮“冻结原模型、另加右侧特征精修”的实现。

**处理：** 不调用旧stage/main作为R1训练流程。仅复用冻结参数/缓冲区审计的思想；A及原检测头维持`legacy_clamp`，R1在原解码后的框上预测残差。若将来要验证signed，必须另开干预，不混入本轮。

### 2.3 旧resume会继承优化器、调度和选择器状态

原版文件实际记录epoch24、3840次optimizer更新、每epoch160步，并携带optimizer、scheduler、detector选择器及near10选择元数据。旧optimizer两组学习率约2.1923e-5与2.1923e-4，来源为旧训练状态，并非本轮新组件的1e-4协议。

[resume入口](<D:/文献/双目测距/轻量化方面/以Mask-CNN 为基础的改进实验/YOLO26-coarse-right-roi/scripts/train.py:716>)会载入这些状态。epoch24只是历史训练量，不能单凭它断言多训即可成功；已有长训退化记录仍有效。

**处理：** 从原版只初始化模型及必需的结构/归一化/类别/校准契约；新optimizer只包含新组件参数，step从0开始，使用预登记lr。旧epoch/best/门槛作为parent provenance保留，不作为新run的best或当前评估结果。禁止`--resume best_r2.pt`启动本轮。

## 3. Mask阈值存在可复现的语义差异

[阈值解析器](<D:/文献/双目测距/轻量化方面/以Mask-CNN 为基础的改进实验/YOLO26-coarse-right-roi/scripts/infer.py:38>)在“不传override”和“显式传override”时走不同分支。原版权重继承的`threshold_before_logit_calibration=0.4`会参与显式override换算。

本次直接调用现有解析器得到：

| 输入 | 最终传给模型的Mask阈值 |
|---|---:|
| override=None | 0.5 |
| override=0.5 | 0.6 |
| override=0.4 | 0.5 |

因此“显式写0.5更保险”在这里不成立。不要把`near10_mask_iou=0.5`这个实例去重重叠门槛，与Mask概率阈值混为同一参数。

**处理：** A与B均不传Mask概率override，记录原始参数None及解析后0.5；不删除或重复折叠旧校准元数据，不重新校准bias。其继承的开发IoU不能当0.5×当前分数，但该字段参与运行数值，不能在启动前随意清理。

M1只训练新增条件支路，原Mask参数及校准契约保持；若需要重新定义阈值或去折叠logit，另立协议。

## 4. 当前本机依赖不能直接运行该完整骨干

| 环境 | Python | torch | torchvision | timm | numpy | 完整模型加载 |
|---|---|---|---|---|---|---|
| 当前本机 | 3.9系列 | 2.1.0 | 0.16.0 | 1.0.30 | 1.26.4 | 失败：EfficientNetFeatures缺少act1 |
| 历史服务器disprcnn-cu118 | 3.8系列 | 2.1.2 | 0.16.2 | 0.4.12 | 1.24.4 | 原版625条严格载入通过 |

[当前半宽构造](<D:/文献/双目测距/轻量化方面/以Mask-CNN 为基础的改进实验/YOLO26-coarse-right-roi/src/lightbackbone_stereo_yolo/lightstereo_encoder.py:119>)期待独立`act1`；本机timm返回BatchNormAct2d的结构，没有该属性。所读本地OpenStereo requirements也固定`timm==0.4.12`。

**处理：** 后续优先复用已验证的服务器解释器`/home/huangbining/miniconda3/envs/disprcnn-cu118/bin/python`及对应依赖，并冻结新worktree源码。不能先改骨干构造去适配本机新timm，再把它算作仅加R1/M1；本轮没有降级/安装任何包。

服务器老项目目录本次没有`scripts/infer.py`，不能以该目录的源码冒充已核验快照。实际完成加载检查的是历史隔离运行副本：
`/home/huangbining/detector-repair-20261201.8fq1zzvo`。
正式执行仍需新建方案规定的worktree/独立服务器源码目录，不在该归档目录继续改代码。

## 5. 旧提交不全是默认启用，但存在需要禁用的路径

- `6326bb8`只新增D2候选文件，不会在显式指定原版绝对路径时自动替换best_r2。禁止从“最新pt”、目录扫描或默认文件名自动选权重。
- `86e15ff`的`range-dedup-foreground`是可选模式，不能因当前分支名称含D2就认定正在用D2权重。原A使用`range-dedup`，不启用foreground额外去重。标准keep函数的合成等价检查通过，但还不能跳过整链路等价。
- 左缘重居中、旧粗右窗、额外containment和`roi_max_distance`选择均不能自动启用。R1的新粗匹配仅作为自己登记的模块，不顺带启用旧右窗模式。
- [forward_selected可选路径](<D:/文献/双目测距/轻量化方面/以Mask-CNN 为基础的改进实验/YOLO26-coarse-right-roi/src/lightbackbone_stereo_yolo/model.py:119>)存在批次不一致：本次用合成输入、强制2→1保留，捕获到left/spatial批次2、right/crop批次1。检查在iDisp调用前停止，未声称已复现整链路报错；但不应直接复用此路径作新组件入口。原R2的`roi_selection=None`不进入该路径，本轮未修它。
- 当前未提交修改主要涉及训练损失、GT右框处理、数据监督与诊断。它们要进入快照、逐项登记，但冻结原模型的R1/M1不自动调用这些通用检测训练损失；不顺带打开visible_width8、质量/rank或原头微调。

## 6. 不能依赖CLI默认值

[通用加载器](<D:/文献/双目测距/轻量化方面/以Mask-CNN 为基础的改进实验/YOLO26-coarse-right-roi/scripts/infer.py:55>)和[测速入口](<D:/文献/双目测距/轻量化方面/以Mask-CNN 为基础的改进实验/YOLO26-coarse-right-roi/scripts/benchmark_edge_stream.py:220>)的默认值不是当前40帧R2运行点：默认权重指向另一个e20文件、score0.40、near10 Mask IoU0.60、review=None；加载器apply_paired_nms=None在one-to-one下不会自动获得显式普通NMS。

后续新run必须保存“请求值＋解析后值”，至少锁定：

| 项 | 本轮A/B要求 |
|---|---|
| 权重 | 原版绝对路径＋dd9990…完整SHA；B仅多新组件 |
| 模型结构 | v2-050；96ch；PAN；one-to-one部署；保留原完整dense/sparse状态 |
| 类别 | 原映射{24:0,26:1,27:2,28:3}；Car索引1，不因Object单类数据重排为0 |
| 解码 | legacy_clamp |
| score / topK / paired NMS | 0.48 / 500 / 显式True，IoU0.50 |
| 40帧近距策略 | range-dedup；prefilter15m；mask_iou0.50；review_box_iou0.45 |
| Mask概率 | override=None；解析后0.50 |
| RoI / dmax / aggregation hidden | fixed_56 / 16（33档）/ 32 |
| 旧可选功能 | right_roi_mode=off；recenter_left_edge=False；containment=None；roi_selection=None；crop_top=0 |
| 数值精度 | 原开发对照FP32；TF32策略与拥有结果的协议一致，明确记录 |
| iDisp代价后端 | loop/bmm须按对应拥有结果的完整协议锁定；不能从273的coarse+BMM报告推断40帧协议 |
| 训练状态 | 全原模型参数与buffer冻结；新组件独立optimizer；不继承旧optimizer/scheduler/最佳分数 |

本次服务器加载检查使用loop，仅证明结构/状态可加载，不证明它已重现40帧全部预测。现有40帧audit的settings未注明后端；273 coarse报告注明BMM且右窗开启，两者不能混成一个基线。正式A的后端、padding/预处理、数据/参考版本和输出ID仍需从原运行协议核定，并作新隔离目录中的step0对照，未完成前不声称20/23已复现。

## 7. 执行裁定

1. **无需因为本次审计回退或替换原版best_r2.pt。** 目前没有旧候选覆盖它的证据；原权重的检测能力上限仍按既有结果对待。
2. **现有两个旧训练入口不能直接用于本轮。** 新组件入口必须完整恢复原模型、保持解码/阈值/类别契约、冻结原状态，仅优化新参数。
3. **采用经过验证的服务器依赖；当前本机不能承担完整模型的正式前向。** 源码来自新快照，不来自服务器旧项目目录。
4. **新worktree的实际图像step0等价尚未完成。** 加载通过、文件哈希一致、100组合成去重等价都不替代该门槛。数据隔离/域内preflight也仍按主方案执行。
5. 本报告发现的风险可导致模型根本没有按预期初始化，或让阈值/解码与新头一起变化；它们不能反过来证明以前全部实验结论无效。旧实验仍按自身真实干预和协议解释。

主方案第2.8节已将这些裁定转成共同启动清单、专用组件入口及初始化回归测试。baseline-identity.json和step0-parity.json均通过后才允许新组件训练；本报告的加载通过不替代这些后续结果。

## 8. 本次复核快照

当前原工作树HEAD：86e15ffb1319afd6ef477f128d2ce9151663d123，含已有未提交修改。核心文件的本地/服务器归档副本SHA均为：

| 文件 | SHA256 |
|---|---|
| scripts/infer.py | 56408559969593cae236f6e4309952543c7c41198a3d84da9cc99060c7cb47da |
| lightstereo_encoder.py | abc8e8e4673f4154ddf4951c36b96c0ffcfe96862592638a0071f9ad5d2e6713 |
| model.py | 1279064df6cf3d1a4e269ab59750ddd0ea8f5401e11fd3a2f767916532055f6a |
| roi.py | 3129d9bc6eb59b73db9934bf375c2ab16fe4f4d4bbc8bb4d1af8ff6bf4c4aaa4 |

本次没有修改112个Python文件；内容哈希映射仍为
`23b4b515765120ae217e51f37db495c2f661ca2b487c18234d2f8aaecaead8cf`。
主方案见[复用优先质量方案](<D:/文献/双目测距/轻量化方面/以Mask-CNN 为基础的改进实验/YOLO26-coarse-right-roi/docs/superpowers/plans/2026-12-02-detector-mask-quality-reuse-first.md>)。

