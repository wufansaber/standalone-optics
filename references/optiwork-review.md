# Optiwork 制造审查和公差分析

适用于 Optiwork v1.4.4 的顺序同轴折射模型。先在界面或 API 能力清单确认版本、计算模式和设置字段。Standalone Optics 可核对导出报告，程序的光线追迹、加工审查和公差计算由 Optiwork 执行。

## 重开同一工程复核

记录保存文件的 SHA-256、使用的材料库、工位和软件版本。重开工程检查面号、像面、光阑、视场与波长。物面不计入面号，光阑要计入。保留项目中的 manufacturingPolicy。使用请求级配置时保存实际生效的规则和来源。

1. 在 Manufacturing 中执行 Review Manufacturing，或用 auditManufacturing 取回完整 JSON。Review Solid Clearance 负责实体对和延伸区域，只有该项合格时仍需检查单片厚度和光线包络。
2. 清点物理镜片及共享面，逐面区分通光半径和机械半径。对 N 片核对 N(N−1)/2 对记录。胶合共享面须注明，不能作为空气隙。按安装外径检查延伸区域，出现干涉时给出相交半径、去料范围和成品复算。
3. 对每片分别列出中心厚度、全径轴向厚度极值、允许两面位于不同半径的最短实体面距。存在平台或倒角时，核对 finished_faces 和 finished_face_witness。下界须覆盖规定最短面距及损失预算。若工程要求成品检查但报告只含母面值，应列为缺项。
4. 非球面检查 asphere_limits 对应的最小子午曲率半径、内部极值数量和斜率上界。记录完整口径和基准球拟合方法。BFS 偏离量仅描述名义外形。工艺可达性、检测动态范围及实际面形公差需要另外的依据。
5. 针对实体光阑和隔圈配置 bore_profiles。检查锚定面、各折线的轴向位置与内半径、最差场点和光线。若切边改变了实际入瞳，另按保留瞳复算。区别标定光阑采样、物方角瞳和实体光阑边缘。不能在不同瞳定义之间直接比较余量。
6. 分列 nominalGeometry、rayEnvelope 和装配及供应商尚未完成的事项。即使名义结果通过，非轴对称切边、运动扫掠、装配路径、预紧应力仍依赖适用的三维证据。

## 单片轴移与像点漂移

在 Tolerance Analysis 中选择 Single lens，或在 computeToleranceAnalysis 的 settings.compensator 中用 lens_translation。surface 取移动单片之前的空气间隔面号 i。仅当后续 i+1、i+2 为同一独立镜片的两面且没有固定光阑时使用。核对前间隔加 Δ、后间隔减 Δ，中心厚度保持，补偿本身不会移动后续面。其他厚度误差可能改变像面绝对位置，须根据真实装配基准核对。实际驱动限位、工位本身已用行程和光路净空共同决定该工位的可用微调范围。

光线的 XY 位移相对当前工位未扰动、未补偿的名义坐标。maxChiefDriftUm 限制各场各波长主光线最大漂移，maxCentroidDriftUm 限制各场谱加权质心最大漂移。跨工位的倍率变化应按同一基准工位另算。灵敏度把每项上下端都列出。Monte Carlo 报告记录误差单位、分布、种子、样本量、失效原因和补偿到限次数。无效试次留在总分母里。单次重放用原序号，不能把重放结果拼入原统计。抽样合格比例与供应商量产良率分开。

## 检查本地报告

用真实设计的镜片数和已声明内孔数替换下列合成示例中的数字。支持直接导出的结果或单次 API batch JSON。单次 API 报告里若包含多项制造审查，数量选项对每一项生效。

```sh
python scripts/check_optiwork_review.py audit.json --pieces 3 --bores 2
python scripts/check_optiwork_review.py tolerance-report.json
```

制造报告须有严格名义检查、全部配对和有限光线追迹通过的证据。公差报告检查数据一致性，故障试次正确计数时可正常退出。查看输出中的 invalid、over_limits、nominal_status 和 replay。退出码 0 不表示所有公差样本合格。程序不会重新追迹，不能发现工程中从未声明的零件或未登记的误差源。
