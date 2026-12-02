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

当前等待可用 GPU 服务器 SSH 入口或本地可读数据目录。已有服务器数据路径和解释器仅是历史线索；未凭空构造主机地址或启动任务。COST0、RA-0/RA-1、B、训练、导出、板端验收均未执行。
