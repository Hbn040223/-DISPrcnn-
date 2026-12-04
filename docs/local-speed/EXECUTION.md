# 局部加速执行记录 — 2026-12-04

状态：已实际开始独立实现，P0本地基础与机制检查完成；真实RoI/GPU/Orin采集尚未完成，不宣称已完成P0或达到150ms。

## 隔离

- 新clone：`YOLO26-route-b-local-speed-20261204`，基线`072159228ba42d9e77ae207f85c548501eb1ff0c`；分支`experiment/route-b-local-speed-20261204`。clone使用`--no-hardlinks`，不是向原工作树叠加。
- 原A、原B、speed-sprint共762个受保护跟踪文件逐文件SHA256对比无变化，HEAD和工作区状态均与开始时一致。原speed-sprint已有修改原样保留。证据：`outputs/local-speed-20261204/isolation/protected-before.json`、`protected-after.json`。
- yolo26n-seg、原B1 endpoint、best_r2复制到新assets，复制与原文件哈希一致；未改原权重。记录见`outputs/local-speed-20261204/assets/provenance.json`。
- 独立复制Python环境；Ultralytics8.4.225从新环境加载。CPU PyTorch2.1.0及基础Python仍只读复用本机现有包，不做全局安装；该依赖复用不是GPU环境。所有后续配置、临时目录与模型缓存由`local_speed_python.ps1`重定向到新命名空间，禁写pyc。
- 没有向原服务器实验写入代码、环境、优化器或缓存；没有新训练/推理作业在后台运行。

## 已实现与验证

1. `foreground/speed_stream.py`：独立时钟生产者与串行回放、到达样本统计、排空、错误/未完成保留，服务/等待/端到端分位数、实际入队曲线、截止/最终计数及排空耗时。未完成样本不能用成功子集P95冒充完整通过。
2. `foreground/speed_candidates.py`：右骨干0–6前缀、四组匹配特征与同帧单次消费编码器、Neck-Lite及逐输入通道rank1 SVD初始化。均为独立可选模块，原B入口及默认结构未改变；尚未完成真实数据整链路接入/回归。
3. `scripts/check_local_speed_cpu.py`：真实B1/前端权重、原生375×1242随机RGB，补边384×1248的CPU机制检查。右前缀s4/s8/s16与原0–10执行结果最大差均为0；实际消费的p2_left/p2_right/p3_left/p4_left最大差均为0；几何元数据相同、冻结检测器未变、缓存不可重复消费。结果：`outputs/local-speed-20261204/cpu-mechanism-002/result.json`。
4. Neck-Lite原权重SVD近似的相对卷积核误差约0.90956。它是明显的近似，不是无损替换；尚未适配训练、没有GT精度结论，不作为合格模型。
5. `scripts/profile_local_speed.py`：可加载校验后的B1 iDisp，记录实际batch/shape、墙钟/CUDA事件和可选算子trace；当前仅实现并跑通明确标注的随机特征诊断模式。CPU W1/3烟测成功，不能当成真实RoI性能、服务器GPU速度或Orin验收。
6. 最终相关回归 **41 passed**（新增测试及既有Mask批量采样、局部视差/聚合、局部pipeline、共享编码器）。JUnit：`outputs/local-speed-20261204/regressions-final.xml`。

测试包含持续250ms服务的600帧完整P95、慢帧引起的额外等待、缺失/错误/未开始帧、重复ID/错误时钟、独立调度、精确前缀、可分离核近似、元数据和缓存生命周期。按先失败后实现/修正执行。

## 服务器与板端现状

- `10.23.10.237`网络可达。`huangbining`使用当前已有SSH密钥被拒绝（publickey）。通过用户本机已有SSH配置的`moshiling`账号成功只读连接`siton-server`，确认有RTX6000Ada。
- `moshiling`无权读取`/home/huangbining/reproduce`和`/home/huangbining/datasets/KITTI2015`。没有尝试提权绕过，也没有改权限或移动原数据。
- 现有`/home/moshiling/miniconda3/envs/torch118/bin/python`版本3.10.19可执行；导入torch的只读探测持续数分钟处于存储等待，未完成GPU环境核验。已核验所属用户和完整命令行后仅结束本次探测进程。未创建服务器训练环境或运行新训练。
- 仍缺Orin连接入口，因此没有新TRT引擎、opt8/opt18板测或两个600帧验收结果。
- 这些是访问/环境条件，不是因为质量门或150ms暂未通过而终止后续工作。

## 后续入口

需要可读取已授权训练/评估数据的SSH身份或提供给当前账号的独立数据副本，以及Orin入口。无需在聊天中发送密码/私钥；使用现成SSH别名或本机已配置的认证。

接入后优先完成真实RoI输入库与设备三点基线、opt18对照、成本归属和下一阶段分桶目标；随后依MD推进P1、Neck两臂训练与P2重估，再决定聚合优化。不用随机特征替代真实质量/重载证据，不启动整图路线。

本地复核：

```powershell
./scripts/local_speed_python.ps1 -PythonArguments @('-m','pytest','tests/test_local_speed_stream.py','tests/test_local_speed_candidates.py','-q','-p','no:cacheprovider')
./scripts/local_speed_python.ps1 scripts/check_local_speed_cpu.py --output-dir outputs/local-speed-20261204/cpu-mechanism-next
```

输出目录必须新建且位于当前实验；不复用或覆盖已有run。
