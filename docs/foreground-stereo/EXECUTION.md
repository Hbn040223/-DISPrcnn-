# A/B 计划执行记录

本轮授权：用户于本次对话明确要求“按照md执行”。这替代 setup 阶段的“仅隔离文档，等待后续执行”状态；技术门槛、隔离和关闭实验规则继续有效。

执行顺序：C0 → COST0 → RA-0 → C2/RA-1。共同 C1 不依赖图像测速，可在设备入口待补时实现；C1 冻结提交后才创建 A 独立工作树。B、微调、PERF-LOCAL 和部署均按原计划条件进入。

本轮不重写主设计。新增实现使用 `test-driven-development` 技能：测试失败后实现，运行相关检查及完整测试集。执行跨至 2026-12-03。所有运行资产、环境、缓存归属于 `outputs/foreground-stereo-ab-20261202/execute-001/`。

## C0 来源与运行条件

- 开始 HEAD：`b76e4c4c9f174df3bf1f8018356fdf7ac637f937`；工作树干净。
- 对 `4c9ae23155b6b683f5bf560db2fe34ee4dc4eb72` 的 src/scripts/tests 差异为空。
- 既有源码快照的 112 份 Python 文件中，110 份字节一致；另外 2 份是 train_detector_repair 脚本/测试的 CRLF/LF 差异，和只读 quality 工作树按 LF 归一后相同。未将换行字节不同隐藏为哈希相同。
- 本地 Python 3.9.13，PyTorch 2.1.0+cpu，CUDA 不可用；本轮虚拟环境继承已有依赖的只读访问，新增包仅安装在本轮 venv。
- 固定安装 `ultralytics==8.4.225`；官方同名 Git tag 指向 `0dedcd0136e8bad8acbe71fbc76a4774b680a0ed`。安装的实际 Python 源文件另逐文件 SHA256 冻结，不把 tag 指针当作 wheel 字节相同的证明。
- 下载并加载完整官方 n-seg/n-det 检查点。此步骤仅检查加载与模型结构，没有运行图像前向；`requested_head=one_to_one` 尚未变成已验证的实际推理分支。两模型默认加载状态的 `end2end=False` 已记录，未来须显式 `nms=False` 并核对运行分支。[官方分支语义](https://docs.ultralytics.com/guides/end2end-detection/)
- 已冻结 48 帧 Object＋40 帧 Stereo 元数据，全部保留 historical 角色；10 个 Stereo 未知 drive 保留 unknown。Object 的既有解码哈希标为历史来源，本轮没有重新解码。
- 清单指向 `/home/huangbining/datasets/`；当前 176 张左右图像均不可读取。三类标签完整性和预训练暴露仍为 unknown/unverified，没有独立留出。
- `foreground_stereo_preflight.py` 已实际运行，退出码 2、状态 incomplete，阻断项为 images_unavailable、REF_image_AA_not_run。该工具是元数据预检，不替代图像 A/A。

| 固定资产 | SHA256 |
|---|---|
| 原 REF best_r2.pt | dd9990d5435d5da9696437009449bda4713d5d41a196a2d495e7363a3abd8095 |
| 官方 yolo26n-seg.pt，assets/v8.4.0 | 361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f |
| 官方 yolo26n.pt，assets/v8.4.0 | 9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef |

## C1 共同输出与几何

已实现并验证 `foreground-disparity-v2`：

- 帧/截止时间双轴、processed/pending/failed 分账，partial/failed 不算整帧完成；实例失败允许帧处理 complete，但不表示质量通过。
- 所有已知候选都有终态或 pending；未决对象不能被登记为成功的 FAR 跳过；无结果不表示自由空间。
- 原图视差单位恢复、非零 delta_cx 仅扣一次、不同 ROI 宽度/裁剪起点、像素中心和 align_corners=False。
- 紧凑 binary/probability Mask 显式区分、padding/原图外无效；跨十米实例的有效远侧像素保留。
- 输入保持完整视野，top_crop_px=0。原有模型生产路径未改动，A/B 尚未接入。

## 验证

新增 35 项测试、全仓共 271 项测试通过，8.18 秒。命令使用本轮 venv，`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`、`PYTHONDONTWRITEBYTECODE=1`、OMP/MKL 线程数 2，再执行 `python -B -m pytest -q`。

最初全仓测试在创建 AdamW 时停顿，faulthandler 定位到 pytest 对只读系统依赖进行字节码缓存写入；禁用字节码写入后完成。没有修改或降级旧依赖，也没有修改既有训练/模型源码。检查 `git diff --check` 通过。

## 产物

本工作树 `outputs/foreground-stereo-ab-20261202/execute-001/`：

- `c0/`：source-manifest、weights-manifest、dataset-manifest、overlap-report、preflight-report、run-config、legacy-source-parity。
- `assets/`：官方检查点、download-provenance、model-load-audit、official-source-manifest。
- `pytest-final.txt`：完整测试记录；`pytest-full-verbose.txt` 保留环境停顿诊断。

运行文件没有写入旧工作树或原 models/ 目录；新权重不替换原权重。

## 后续门槛

COST0 须实际测得 REF、n-seg 原生/640 和 n-det 原生的同条件成本；RA-0 须用固定官方权重及数据运行。两者未完成前，不标记 A 整链路或 B 训练为已通过。不因缺少正式留出停止机制级工作，逐类缺标签保留未验证状态。

## 服务器继续执行

用户提供 `10.23.10.237`、账号 huangbining，并要求放在 reproduce。服务器根目录为 `/home/huangbining/reproduce/foreground-stereo-ab-20261202`；未在旧项目路径启动作业。

- 服务器专用 venv 位于新根目录 `outputs/foreground-stereo-ab-20261202/execute-server-001/venv`，继承旧解释器包的只读访问。旧 torch 2.1.2、torchvision 0.16.2、timm 0.4.12、numpy 1.24.4 均保持不变。官方包及 pytest 依赖仅装入新 venv。
- 88 帧的 176 张图像均实际读取；Object 既有解码哈希全部核对，通过后冻结新的解码清单。正式留出和三类完整标注仍未具备。
- 服务器完整测试 274 项通过，补充分项钩子后相关 4 项也通过。本地共同分支增加坐标回归用例后共 276 项通过。
- 40 帧 REF GPU 两次独立加载回放逐字段完全一致。旧 `000005_10` 原参照拥有脚本明确用 CPU，不能与 GPU 逐字节比较；补充的同 CPU 控制 9 个字段哈希全部一致。
- CPU/GPU 比较中实例 ID、Mask 有效性、视差有效性和最终前景有效性完全一致；视差最大差 0.003273px，框最大差 0.000153px。该项是跨设备数值诊断，不是视差质量验收。

### COST0 共享卡组件探针

在物理 GPU5 进行同帧交替测量。所有 GPU 在运行前均为 100% 利用率；以下为共享卡、预解码输入、含同步与 CPU 交付的组件记录，均非连续输入/部署验收。

| 配置 | 同一 Stereo40 的 P50/P95（ms） | 任务边界 |
|---|---|---|
| REF-050 | 390.05 / 628.95 | 原完整 REF，包含原距离/重复处理 |
| COST-SEG-NATIVE | 135.36 / 177.49 | 官方完整左分割前端，不含立体编码及局部视差 |
| COST-SEG-640 | 125.20 / 172.33 | 同权重完整视野缩放，不含立体后端；质量待 RA0 |
| COST-DET-NATIVE | 57.42 / 72.47 | 组件参照、任务不完整，不提供前景视差 |

共保存 304 条记录：REF 40，官方三档各 88。实际 head 全为 one_to_one，实际 NCHW 为 1×3×384×1248、1×3×224×640，Mask 为 dense_binary。没有用 det/seg 整网时间差推算纯 Mask 成本。

原 REF 的 CUDA 流区间 P50：encoder 15.08ms、detector 1.06ms、iDisp 5.67ms、decode_and_refine 253.28ms。区间有嵌套且包含等待，不能相加，也不能将 decode 区间全部归给 iDisp。共享卡证据不足以宣布重复编码或某个核函数是净成本主因，暂不进入 B 训练或 PERF-LOCAL。

采样完成后的坐标复核发现高级索引上的 `clamp_` 未写回原框数组。已加入失败回归用例并修正；RA0 从冻结的 model-space 原框恢复并显式裁到原图，16 条记录中的 18 个框需要该修正。原始 COST0 文件和时延不覆盖，也不因此重跑图像推理；后续正式测速须使用修正后的适配代码。详情见 `cost0/box-clipping-audit.json`。

### Route A 隔离

共同契约冻结后，建立独立分支 `experiment/foreground-stereo-route-a-20261203`、本地工作树 `../YOLO26-foreground-stereo-route-a-20261203`，服务器源码部署到新根目录 `route-a/`。其首个实现提交为 `b0d1e0e`，不包含 B 或训练代码。

RA0 直接复用 COST0 保存的框、类别和二值 Mask，进行固定工作点的逐 GT 评估；不重跑推理、不扫描阈值。 supplied Stereo JSON 只有 person/car/truck/bus，不将缺失的两轮车类别当负例。RA-1、B、训练、导出和板端验收尚未开始。
