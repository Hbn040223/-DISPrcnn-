# 局部加速执行记录 — 2026-12-04

## 当前结论：本轮非板端清单执行完成，150ms尚未稳定达成

用户已明确排除板端执行。最新完整记录见[非板端结果与P0–P5清单](NONBOARD_RESULTS_20261205.md)和[21轮600帧账本](results/nonboard-evidence.md)。两臂各6000步、24检查点自动评估、TRT各精度/profile/build对照、独立无损工程、PT/TRT组合回放均已结束；条件聚合减宽训练按证据未进入，无遗留训练/推理任务。

最近TRT FP32组合：混合/真实18窗/多来源重载含排队P95=220.558/318.776/323.51ms，均600/600交付，均未达150ms。无损输入组合384对输出精确，服务P95252.896→182.442ms；不能将成对服务收益直接冒充连续流通过。Lite与FP16有具体质量问题，未替换B1；近行人/两轮GT证据不足。原代码/权重隔离核验通过，相关回归84通过、1权限跳过。以下内容为此前各阶段记录，未完成字样以本节和最新结果清单为准。

## 最新核验：两臂训练均已完成，完整MD未完成

服务器`neck-training-status.json`为completed，两臂returncode均0，各6000有效更新/6000尝试、零空监督跳步；采样顺序SHA256相同。各保留12个500步间隔检查点。两臂冻结检测器前后哈希一致，原始检测探针完全相同。结果已下载到本任务`server-evidence/neck-{control,lite}-001/`。

以下是内部32张、GT框与GT中心位移、非遮挡支持上的容量诊断；不能当作自动检测/粗匹配完整质量或独立泛化验证。EPE单位px，D1为百分比。

| 组/距离 | B1 EPE / D1 | 原Neck追加6000步 EPE / D1 | Lite6000步 EPE / D1 |
|---|---|---|---|
| vehicle/all | 0.5151 / 1.892% | 0.5452 / 1.697% | 0.4809 / 1.615% |
| vehicle/≤10m | 0.9926 / 5.087% | 0.8971 / 2.147% | 0.8471 / 2.696% |
| person/all | 0.5581 / 2.871% | 0.6182 / 2.871% | 0.5408 / 3.708% |
| two_wheeler/all | 0.4571 / 0.793% | 0.5038 / 1.133% | 0.5437 / 1.133% |

Lite车辆组指标改善，但行人D1和两轮车误差较B1更差，目前不能归类为保持原质量。近处行人支持0像素、近处两轮车仅4像素，近处结果证据不足。单seed诊断尚需完整自动链路及必要重复确认；覆盖1.0只是GT-RoI网格有效支持，绝非整物体可见覆盖100%。

新训练权重尚未完成整帧配对测速，之前裁剪/回传测量不能作为Lite训练后速度。仍未完成：新架构严格推理加载、自动GT全链路比较、Neck成本与净速度/P2重估、剩余P1优化、TRT构建与profile对照、Orin两种600帧含排队验收。聚合减宽仍为有条件任务，未启动；原B1未替换。以下启动阶段状态保留作历史。

## 新增：Neck训练作业已启动

训练源码`04bda58`，服务器监督进程799302。新增`train_local_speed_neck.py`和`speed_training.py`；控制/轻量两臂从同B1权重开始，独立新优化器、同seed17与原采样顺序，各最多6000有效更新，每500步保存架构标识/真实步数/父权重及验证记录。冻结检测器哈希与原始检测输出在更新前后检查。

监督状态：服务器本任务outputs的`neck-training-status.json`，两臂分别`neck-control-001`/`neck-lite-001`，日志`neck-control.log`/`neck-lite.log`。启动时状态control、尚未产生有效更新；启动不等于训练完成。单臂运行有时限，失败记录并继续独立另一臂，不重用旧优化器或检查点目录。

每500步先做内部32张GT-RoI非遮挡条件的逐组all/near EPE/D1/P95/有效覆盖诊断；不冒充自动发现覆盖或原质量通过。全自动GT比较与候选选择、Neck运行成本及P2重估仍须继续，保留全部检查点，原B1不自动替换。具体执行见[训练计划](neck-training-plan.md)。最新回归59 passed、1 skipped，`regressions-neck-training.xml`。

以下为先前诊断阶段记录，关于“训练未启动”的状态已由本节更新，其他未完成项仍保留。

最新状态：服务器认证与数据访问已解决，已采集真实B1 RoI输入（18/15/3窗口）；真实窗口GPU诊断、右侧裁剪及省略重复图像回传两项整帧对照均已完成。54项相关测试通过、1项Windows权限跳过。P0整体、适配训练与Orin验收尚未完成，不宣称达到150ms。详细证据见[P0服务器诊断](P0_SERVER_RESULTS.md)。此前访问受限记录保留作为历史状态。

## 前端图像回传对照及TRT准备

源码`c5c7d19`；right_trim对trim_host，各帧12组交替顺序，全部36组精确一致，72次完整返回、零失败；仍为W18/15/3，未靠改变窗口数量换时间。

| 源帧 | right_trim P50 / P95（ms） | trim_host P50 / P95（ms） |
|---|---|---|
| 000005_10 | 152.130 / 239.359 | 159.936 / 210.534 |
| 000000_10 | 188.985 / 227.129 | 171.601 / 231.220 |
| 000058_10 | 165.007 / 234.634 | 188.216 / 233.125 |

同一个right_trim在不同轮次差异很大；两次不同轮次不能直接相减归因。当前单轮配对也未证实稳定提速，仅确认该省回传实现的输出机制正确，维持可选，不替换B1。证据：`server-evidence/paired-host-001/result.json`；全部快照保留服务器同run。所有已启动有界GPU诊断均returncode0并完成，没有遗留训练任务。

新`speed_engine_manifest.py`提供独立TRT构建请求、权重/源码/ONNX/精度/profile/设备/运行时/优化级别缓存键、构建后内容校验，以及0/24/25/49窗完整分块检查。只准备构建与完整性机制，不是TRT执行器；未复用旧plan，未运行新builder，不声称缓冲/并发/实际精度已解决。最新回归54 passed、1 skipped，证据`regressions-build-manifest.xml`。

原B1清单已核验并只读复制：SHA256与原协议一致，128训练帧/995实例、32内部selection帧；历史40帧排除、drive独立性未知，不改变划分。Neck适配尚未启动，仍需工程成本与运行预检、冻结新候选选择规则；不能把旧2000步终点直接当成本轮6000步训练器。

## 整帧右裁剪配对诊断（已完成，非Orin/连续流）

源码`c65b9f0`。同一共享RTX6000Ada、FP32/TF32关闭，解码图像预先放在CPU；每帧两版本各预热4次，正式12轮交替顺序，共72次整帧调用。墙钟包含输入准备至CPU完整结果，比较与落盘不计入服务时间。

| 源帧 / 实际W / 交付实例 | 原B1 P50 / P95（ms） | 右裁剪 P50 / P95（ms） |
|---|---|---|
| 000005_10 / 18 / 18 | 45.929 / 63.570 | 41.747 / 107.696 |
| 000000_10 / 15 / 14 | 42.778 / 45.089 | 40.373 / 43.047 |
| 000058_10 / 3 / 2 | 38.971 / 43.838 | 36.655 / 43.077 |

全部36组配对精确一致：完整实例状态、候选框/分数、粗提案、选窗、几何、视差/有效性/置信度均纳入，不只比较成功子集；所有72次均complete、零failed。两版本均启用已有right-only输入转移和批量Mask采样，不能重复算作新收益。P50差约2.3–4.2ms，但重载P95本轮恶化，不能宣称尾延迟改善，也不能把服务器绝对耗时当成Orin或5Hz连续流达标。

证据：`outputs/local-speed-20261204/server-evidence/paired-frames-001/result.json`；全部逐轮张量及非计时trace保留服务器同run的`all-output-snapshots.pt`。启动时I/O等待与官方初始化NMS告警未计入稳态测量；实际窗口数与真实输入库一致。

本地原A/B/sprint的762个跟踪文件、HEAD、原有工作区状态无变化；服务器四个原实验637个源文件无变化。证据：`isolation/protected-after-final.json`及`server-evidence/isolation/server-source-after.json`（均在本任务outputs下）。

另已实现可选`HostPostprocessFrontend`：保留上传前CPU规范化/补边图像供官方后处理使用，避免把相同图像从GPU回传；独立同帧缓存和编码器引用不混用。单元检查确认后处理图像逐元素一致，并禁止读取设备图像作为CPU图像来源。最新相关回归**47 passed、1 skipped**，GPU对照另测，不预先计提速。

## 真实窗口GPU诊断（已完成，非整帧验收）

共享RTX6000Ada，PyTorch2.1.2/CUDA11.8，FP32、TF32关闭；真实18窗输入库前缀，每项4轮预热、12轮测量。墙钟仅含局部头与absolute disparity回传，不含整帧及validity/peak完整交付。

| W | 墙钟P50 / P95（ms） | CUDA事件P50 / P95（ms） |
|---|---|---|
| 1 | 4.819 / 4.956 | 4.737 / 4.889 |
| 3 | 6.392 / 6.483 | 6.314 / 6.393 |
| 5 | 8.040 / 8.703 | 7.965 / 8.636 |
| 10 | 6.626 / 6.840 | 6.554 / 6.770 |
| 18 | 6.854 / 9.414 | 6.771 / 9.324 |

证据：`outputs/local-speed-20261204/server-evidence/gpu-real-idisp-001/result.json`及`operators-W1.txt`、`operators-W18.txt`。曲线并非单调，不能两点线性外推，也不能将共享服务器结果套到Orin。GN、插值与提交开销值得进一步检查，但ATen与嵌套kernel记录会重复计时，不求和冒充耗时归属，也不据此认定存在3–4倍收益。目前没有优化前后提速结论。

新增整帧配对诊断保留全部输出状态、实例、窗口几何与视差，交替执行原B1与右侧裁剪版本；同用既有right-only输入转移和批量Mask采样控制。解码预先完成，结果比较和落盘在计时外；原有异步stage计时只作诊断，不当作互斥成本桶。最新回归**46 passed、1 skipped**（Windows符号链接权限），见`regressions-frame-probe.xml`。

## 服务器接入与实际执行更新

- 用户指定的`.ssh`目录中，ed25519密钥可认证实际账号`huangbining`。MobaXterm的`10.23.10.237 (huangbining) (1)`是保存的会话名，末尾`(1)`不是密码或Linux用户名组成部分。
- Windows OpenSSH因现有密钥ACL拒绝使用该密钥；通过现有Paramiko库正常认证成功，未输出私钥内容、未修改密钥/ACL或服务器认证配置。SSH服务端主机密钥按任务known_hosts核验。
- 服务器新目录：`/home/huangbining/reproduce/local-speed-20261204`。已上传独立源码及三份核验权重；新环境位于该目录的`outputs/local-speed-20261204/environment`，只读复用原Python3.8.20环境的依赖，配置/缓存/产物均重定向新目录。
- 服务器原A-followup、B、B-train、speed-sprint共637个源文件已记录执行前指纹，保存在服务器`outputs/local-speed-20261204/isolation/server-source-before.json`。不改旧源、旧环境、旧检查点或数据。
- 源码增补提交`455d1b2`，加入真实RoI输入库采集、验证与负载诊断。新增输入库验证测试后，本地相关回归共**44 passed**，见`outputs/local-speed-20261204/regressions-with-bank.xml`。
- 真实采集已成功：`000005_10`为18窗口、`000000_10`为15窗口、`000058_10`为3窗口。文件在服务器`outputs/local-speed-20261204/real-bank-001/`。采集含额外CPU拷贝/保存开销，不能把采集过程计时当成推理性能。
- 使用18窗口真实输入库的前缀W1/3/5/10/18进行算子诊断，禁止复制不足的窗口冒充负载；它仍是算子微基准，不是整帧或600帧连续流验收。GPU为共享RTX6000Ada，不是Orin。
- 新环境初始化及依赖读取出现较长存储等待，主机I/O压力较高。启动加载等待与稳态推理测量分开。任务状态在服务器`outputs/local-speed-20261204/p0-job-status.json`，日志为`capture-real-rois.log`和`profile-real-rois.log`。
- 真实GT质量对照、Neck适配训练、TRT opt18对照以及Orin两项连续流仍未完成。先前“账号/数据不可读”的阻碍已解除，不能继续以此作为未执行原因。

## 隔离

- 新clone：`YOLO26-route-b-local-speed-20261204`，基线`072159228ba42d9e77ae207f85c548501eb1ff0c`；分支`experiment/route-b-local-speed-20261204`。clone使用`--no-hardlinks`，不是向原工作树叠加。
- 原A、原B、speed-sprint共762个受保护跟踪文件逐文件SHA256对比无变化，HEAD和工作区状态均与开始时一致。原speed-sprint已有修改原样保留。证据：`outputs/local-speed-20261204/isolation/protected-before.json`、`protected-after.json`。
- yolo26n-seg、原B1 endpoint、best_r2复制到新assets，复制与原文件哈希一致；未改原权重。记录见`outputs/local-speed-20261204/assets/provenance.json`。
- 独立复制Python环境；Ultralytics8.4.225从新环境加载。CPU PyTorch2.1.0及基础Python仍只读复用本机现有包，不做全局安装；该依赖复用不是GPU环境。所有后续配置、临时目录与模型缓存由`local_speed_python.ps1`重定向到新命名空间，禁写pyc。
- 没有向原服务器实验写入代码、环境、优化器或缓存；本轮有界诊断作业及状态均在新目录，不改动或停止原作业。

## 已实现与验证

1. `foreground/speed_stream.py`：独立时钟生产者与串行回放、到达样本统计、排空、错误/未完成保留，服务/等待/端到端分位数、实际入队曲线、截止/最终计数及排空耗时。未完成样本不能用成功子集P95冒充完整通过。
2. `foreground/speed_candidates.py`：右骨干0–6前缀、四组匹配特征与同帧单次消费编码器、Neck-Lite及逐输入通道rank1 SVD初始化。独立诊断入口已接入右裁剪及HostPostprocessFrontend并完成三帧精确对照；原B入口及默认结构未改变。
3. `scripts/check_local_speed_cpu.py`：真实B1/前端权重、原生375×1242随机RGB，补边384×1248的CPU机制检查。右前缀s4/s8/s16与原0–10执行结果最大差均为0；实际消费的p2_left/p2_right/p3_left/p4_left最大差均为0；几何元数据相同、冻结检测器未变、缓存不可重复消费。结果：`outputs/local-speed-20261204/cpu-mechanism-002/result.json`。
4. Neck-Lite原权重SVD近似的相对卷积核误差约0.90956。它是明显的近似，不是无损替换；尚未适配训练、没有GT精度结论，不作为合格模型。
5. `scripts/profile_local_speed.py`：加载校验后的B1 iDisp，记录实际batch/shape、墙钟/CUDA事件和算子trace；已完成服务器真实RoI W1/3/5/10/18，见上表。此前CPU随机输入烟测仅为工具验证。
6. 最新相关回归 **54 passed、1 skipped**（新增测量/缓存/构建请求检查及既有Mask、局部视差/聚合、pipeline、共享编码器）。JUnit：`outputs/local-speed-20261204/regressions-build-manifest.xml`。

测试包含持续250ms服务的600帧完整P95、慢帧引起的额外等待、缺失/错误/未开始帧、重复ID/错误时钟、独立调度、精确前缀、可分离核近似、元数据和缓存生命周期。按先失败后实现/修正执行。

## 此前服务器与板端状态（已由上方更新替代）

- `10.23.10.237`网络可达。`huangbining`使用当前已有SSH密钥被拒绝（publickey）。通过用户本机已有SSH配置的`moshiling`账号成功只读连接`siton-server`，确认有RTX6000Ada。
- `moshiling`无权读取`/home/huangbining/reproduce`和`/home/huangbining/datasets/KITTI2015`。没有尝试提权绕过，也没有改权限或移动原数据。
- 现有`/home/moshiling/miniconda3/envs/torch118/bin/python`版本3.10.19可执行；导入torch的只读探测持续数分钟处于存储等待，未完成GPU环境核验。已核验所属用户和完整命令行后仅结束本次探测进程。未创建服务器训练环境或运行新训练。
- 仍缺Orin连接入口，因此没有新TRT引擎、opt8/opt18板测或两个600帧验收结果。
- 这些是访问/环境条件，不是因为质量门或150ms暂未通过而终止后续工作。

## 后续入口

服务器与数据入口现已可用，不再请求账号、密码或私钥。仍需核验Orin连接入口；无需在聊天中发送密码/私钥。

接入后优先完成真实RoI输入库与设备三点基线、opt18对照、成本归属和下一阶段分桶目标；随后依MD推进P1、Neck两臂训练与P2重估，再决定聚合优化。不用随机特征替代真实质量/重载证据，不启动整图路线。

本地复核：

```powershell
./scripts/local_speed_python.ps1 -PythonArguments @('-m','pytest','tests/test_local_speed_stream.py','tests/test_local_speed_candidates.py','-q','-p','no:cacheprovider')
./scripts/local_speed_python.ps1 scripts/check_local_speed_cpu.py --output-dir outputs/local-speed-20261204/cpu-mechanism-next
```

输出目录必须新建且位于当前实验；不复用或覆盖已有run。
