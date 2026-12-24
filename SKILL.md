---
name: standalone-optics
metadata:
  version: "1.2.0"
description: Plan, initialize, optimize, and verify geometric imaging systems with project manufacturing boundaries including Optiwork manufacturing reviews and tolerance analysis (成像光学设计、初始结构、镜头优化、加工边界、实体避碰、独立光线追迹、波前、傅里叶面、正弦映射、赛德像差、切瞳 Zernike、同处方复核、可换筒镜、Zemax 多重结构). Use for new designs, redesigns, or independent checks. The standalone backend handles supported coaxial sequential refractive models and finite-conjugate seed screening. Route other geometries to a compatible solver.
---

# 成像光学设计与独立验证

按项目规定区分首装补偿、运行补偿和锁定基准。首装实测与调整只用于对应设备，冻结后各条件沿用该设定。运行时只执行获准的统一标定曲线，复核中不得逐工位重新选垫、调焦、去离焦或重配准。无首装标定记录时使用注明来源的固定基准，标为仿真筛查。

接手已有光学设计、公差、装调卡或切边物镜时，先按[处方到装调公差的复核](references/prescription-tolerance.md)区分名义设计、初装标定和运行时固定像面。跨软件复核要检查光阑插入后的面号、逐点瞳面注册及失效样本。

用 `python scripts/standalone_optics.py --version` 核对独立技能版本。复算同轴顺序折射系统的固定像面衍射 MTF 时，可按[Huygens 选项与采样验证](references/huygens-mtf.md)选择标量 Huygens、CPU 或 OpenCL GPU。

从任务类型选择路径。新设计和结构重构按[通用成像光学设计方法](references/imaging-design-method.md)执行。已有处方的计算和同处方对照按下列独立验证流程执行。跨电脑安装见[安装与使用](references/install-and-use.md)。

发现两面同向弯曲或非球面可能形成弯月时，在配置中写入有来源的 `meniscus` 厚径比、绝对厚度和损失预算。以完整成品外径求两面之间的最短实体距离。缺少外径、条件或收敛证据的弯月片不得进入合格候选。见[弯月片加工条件](references/manufacturing-boundaries.md#弯月片加工条件)。

同一镜筒采用平端隔圈时，把整组装配外径、延伸后玻璃边厚上限及厚度预算写入 `extended_edges`。按磨台前完整外径检查每片玻璃，再检查两面可由去料磨出的平台、倒角后剩余厚度和实际接触带。先重分配光焦度解决夹在两大片间的强负小片，再冻结镜片外径与隔圈。

多色在同一像面合成或需跨通道定位时，按[多色共同像面的评价函数](references/shared-image-reference.md)保留谱间相对倾斜和离焦。使用 Optiwork OPDX 时，在实际提交优化的入口检查分组，重开后核对原生参考。验收时再复核全谱像点跨度及共像面的多色 S/T MTF。

## 前组与像差分配

核对傅里叶面、角度滤片或高 NA 前组时，按[前组与切瞳复核](references/fourier-pupil.md)分别检查实光线的轴上正弦映射和同一绝对方向的跨场漂移。用相同母处方做[逐面赛德预算](references/seidel-budget.md)，核对逐片、逐组抵消和实光线三次项。切瞳波前按同一参考保留原始有符号 OPD，Zernike 分解须计入非正交交叉项和拟合残差。

## 从规格建立和优化设计

1. 固定共轭、视场坐标和半径或全幅口径、光谱、NA 或 F 数、像面和机械要求。把验收限值、优化目标和诊断量分开。先读[加工与装配边界](references/manufacturing-boundaries.md)，建立有来源的项目加工配置，确定实体、机械口径、CT/全径最薄厚度、净距、材料、面型和公差余量。对缺失规格标注假设，单独记录影响选型或验收的未决项。
2. 用一阶模型生成多个可行结构，保留不同组功率、光阑位置和镜组布局。重构已有处方时，以同一基准面上的光线映射为参照，先恢复成像、通光和实体间隙，再恢复像质。
3. 先做低采样可行性和像质粗筛，再精修入围结构。锁定已有硬约束，用精确实光线重算候选。最后独立加密视场、波长和瞳面，复核最坏工况、实体几何及项目要求的公差。
4. 按[验证记录](references/validated-scope.md)选求解器。独立 NumPy 内核用于受支持的同轴顺序折射模型。离轴、反射、自由曲面、多构型或其他超出范围的模型，调用能够完整表示相关特性的求解器。当前没有适用求解器时，交付一阶结构和待验证项，并标明完成阶段。

高 NA、宽场或有实体光阑时，可用 Off 快筛，入围后按[光线瞄准与实际通光瞳](references/imaging-design-method.md#光线瞄准与实际通光瞳)在同一处方上用 Real 复排并验收。带配套筒镜的设计按[无穷远段检查](references/microscope-structure-limits.md#无穷远段与配套筒镜)分开评价同一物点的准直度、各场主光线方向和组合像质。

候选的接受和回退使用硬几何门槛，复核完整机械径向域和内部极值。用户要求全球面时，逐面锁定圆锥常数和全部非球面项为零。通光口径扩大后重新检查实体和支承域。原项目的 0.30 mm 空气隙、厚度分档和限定材料分别保留在原项目配置，跨项目按实际工艺选择。输出光学、名义几何、安装路径及制造验收各自的完成状态。

使用加工配置按[加工边界](references/manufacturing-boundaries.md)核对生效限值。逐片、共享面及空气接口限制已执行，候选接受加入实际全路径包络检查；名义实体、有限采样通光和制造放行分别记录。历史问题和修复证据见[审查记录](references/manufacturing-audit-20261109.md)。

## 高 NA 物镜与多重结构

改 NA、共用物镜配多倍率筒镜、核查强负弯月片或排查 Zemax 多重结构叠图时，先读[高 NA 物镜设计与多重结构复核](references/uv266-multiconfiguration-review.md)。核对现行验收口径、固定像面与获准的运行补偿、全外径实体间隙、重开后的实际配置和布局选择。

## 优化算法与案例策略

需要结构/材料联合搜索、受约束精修或优化方法总结时，阅读[优化算法总结](references/reusable-optimization-method.md)。需要处理移动参考、真实材料切线、直接SOCP、工程延拓或真实瞳多色MTF时，再读[绿光案例算法与策略](references/green8-constrained-design-strategy.md)。[14片Zemax/MF案例](examples/green8-14element/README.md)给出已验证的原始绿光范围、文件下载和制造未完成项；案例数值不作为其他项目默认规格，未发布的研究求解器不能当作现有CLI。

## 可执行局部优化与材料搜索

原生 MF 膨胀、工作集简化或评价预算任务按 [MF 工作集与预算](references/merit-function-budget.md) 执行。用 `scripts/compact_merit.py` 统计并编译有序行图，区分保持目标/权重的等价编译与显式停用约束的工作集；保留行依赖和配置/主波长状态。预算超限时停止生成，不能静默删除硬门。球面冗余需匹配表达式并附证明，完整实体、物理通光及独立密采样验收始终保留。[绿光精简案例](examples/green8-mf-compact/README.md)提供可运行构建、原生核对及工作版 Zemax/MF。

需要动态加删最坏点、流式解析切线、保守秩压缩、焦点跨度O(N)表达、零空间消元、分支预算或公差场景交换时，读[六项算法实现](references/algorithm-suite.md)，使用[实际复消色差运行案例](examples/algorithm-suite-green8/README.md)。工作点、近似模型和筛选结果都不能替代冻结规格的完整验收。

接入连续精修时按[局部优化接口](references/local-optimization.md)使用 `EfficientSolveMixin`。需要直接SOCP时选择 `subproblem_backend="clarabel"` 或有记录回退的 `"auto"`，并安装可选依赖。指定 `hard_gate_keys` 保护全过程硬门；几何投影或校正后的点必须在原信赖盒内并重新追迹。解析导数要覆盖当前发射、参考球及倾斜基底变化，并做独立方向差分。

需要公差优化时用 `ScenarioProblem` 明确全部场景和可实现的补偿器行程；各场景保留全部光学与实体门，任一失败不能过滤。独立密采样通过与统计良率分别报告。工作集加密可用 `run_constraint_exchange`，更新后重建局部模型。[可运行的后端及补偿器案例](examples/runtime-upgrade-20261113/README.md)提供接口示范。

换玻璃时按[真实目录边界](references/glass-catalogs.md)冻结牌号、厂家、目录哈希及实际n(λ)，用 `standalone_glass_search.py` 编排材料分支、厚透镜恢复、连续优化和独立验收；不把可计算折射率当成采购或荧光资格。项目数值不升级为通用门槛。

## 已有处方的独立验证

使用 [standalone_optics.py](scripts/standalone_optics.py) 进行可复现的光线追迹和像差评价。脚本在普通 Python 环境中使用 NumPy。

1. 确认任务是独立计算还是与原生软件对照。对照需要同一处方的参考结果，记录其来源、版本、配置和文件哈希。读取源处方并把输出写入独立工作目录。
2. 核对顺序、同轴、折射模型是否可由脚本表达。固定材料或每波长折射率、曲面顶点与面型、孔径光阑、像面、物方发射条件和波长。遇到坐标断点、镜面反射、非顺序部件或其他未实现的面型时，先说明对应系统超出当前验证范围。
3. 运行脚本的 `--help` 查看参数。用 `--aberrations` 输出常用几何像差，用 `--mtf` 输出 MTF，追加 `--mtf-all-waves` 得到单色曲线。用 `--plot-dir` 导出各视场的点阵图和扇形图。`--model` 接受受支持的文本 ZMX 或中性处方 JSON。ZMX 需要 `--glass-dir` 指向用户自己的 AGF 目录。逐波长逐视场检查波前、光斑、焦点、失败光线面号和实际采样数。
4. 做同处方对照时，先比像面截点和方向，再比同一采样下的 RMS 波前与光斑。分别报告原始 OPD 和对齐符号、活塞、倾斜后的差值。T/S 焦面和场曲必须使用同一评价定义。
5. 使用 ZOS-API 读项目副本时，检查系统错误状态、材料名和各工作波长的实际折射率，再对照物高、像面主光线与有符号倍率。缺库时用项目提供的 AGF 核对，保护已有同名目录。温度字段全零时先标记热光数据待核，另有可靠系数才增加带来源、温区和折射率基准的热光分支。
6. 输出给暗场检测仿真时，逐路保留实际切边掩模、局部坐标轴、方向余弦、同一参考球下的有符号 OPD 和无效光线。先核对中心光线、通光角缝和边路外缘，再比较逐场波前。截断拟合在实际通光域回算残差。共用补偿器时，本台所有工况用同一个首装锁定位置复核全部约束视场，保留未补偿通道。去倾斜的结果对应像点已重对准，不能同时代表固定像元的漂移影响。
7. 默认拦截负传播段。用户要复现带符号的 Zemax 计算时，可用 `--allow-signed-segments` 并报告最短路径、目标面和 `signed_comparison_only`。把数值复现结论与实体间隙分开。检查 MTF 的方法字段、频率范围、采样收敛和输出警告，按相同频率、参考位置与坐标约定对比曲线。偏振和公差使用各自的独立验证。

## 内置初始结构和粗筛

按[初始结构与并行粗筛](references/optimization.md)使用 `scripts/optimize_optics.py`。用 `seed` 搜索有限共轭三组种子，用 `screen` 粗筛已有处方的曲率候选，用 `groups` 搜索多片组间距和配置的有界曲率模式。在 `screening.manufacturing_policy` 提供项目配置，使 CPU、CUDA 和密采样复排执行相同几何门槛。缺少机械数据的探索结果保留未完成标记。保存基线和淘汰原因。NVIDIA CUDA 环境可使用 `--backend cuda` 做粗筛，密采样决选走 CPU。先以 `--verify-serial` 核对同一候选集。

## 方法案例

结构调整、分级优化、同处方复核和显式工程边界的实际应用见 [UV355 5 mm 案例](examples/uv355-5mm/README.md)。案例区分已验证的名义性能和待完成的制造验收，处方保持私有。

## Optiwork 制造审查与公差

使用 Optiwork 复核非球面、平台倒角后的成品薄壁、隔圈通光、单片调焦和像高漂移时，按[制造审查和公差分析](references/optiwork-review.md)核对版本、真实面号和补偿范围。对导出的 JSON 可用 [check_optiwork_review.py](scripts/check_optiwork_review.py) 检查配对、数值界和样本分母。分开报告名义检查、有限采样、无效及超限试次和待验证的装配条件。

## 显微高精度加工、公差与反射镜评审

显微成像及高精度球面、非球面、反射镜任务，先读[显微加工与结构约束](references/microscope-manufacturing-constraints.md)，按其[项目登记表](references/microscope-constraint-register.example.json)逐片、逐面、逐接口分配有来源的限值。球面检查半径/曲率、面形、粗糙度、楔角与定心；非球面追加偏离、名义斜率与斜率误差、空间频率及检测基准；反射镜追加折返包络、镀后面形、支承/重力/热和反射波前预算。区分教材参考、供应商能力和项目验收限值，不自动套用统一高精度数值。

把当前运行时支持的几何项写入 `manufacturing_policy`；登记表本身不能传给该参数。其余用兼容后端或证据检查，缺失项保持 `incomplete`。名义面形斜率不等于制造斜率误差；面形 PV/RMS、粗糙度、反射波前和系统波前分别报告。此规则覆盖反射镜评审，不扩展当前折射追迹内核的计算范围。


## 自动优化的加工约束与完成审核

检查显微物镜的盖片、浸没介质和工作距离时读[显微镜结构限制](references/microscope-structure-limits.md)。有明确机械外径的球面镜片可按[厚度配置示例](references/meniscus-thickness-boundaries.md)用 [check_manufacturing.py](scripts/check_manufacturing.py)筛查。对常规磨抛件的加工轮廓、口径及装配风险，使用[工艺筛查说明](references/optical-manufacturing-guards.md)与 [optical_process_screen.py](scripts/optical_process_screen.py)。

面向制造接纳的自动优化先建立可执行的项目加工配置，再搜索像质；每个候选、局部步长和最终导出处方都执行同一硬门槛。按[自动优化加工约束与后审](references/automatic-manufacturing-review.md)核查实际OD、全径厚度/最短薄壁、间隙与公差预算、曲面与材料、支承和补偿器。未声明或求解器不能执行的条件保留为未完成，不能靠降低检查口径、删除约束或改用另一工具绕过。缺少制造资料时仍可运行明确标记的光学探索与排序，但不称为可加工设计。

优化结束后独立重开最终文件，审核可加工性与光学/结构合理性，列出实际值、限值、余量、最坏位置及缺项；不以总MF下降、名义像差达标或粗采样几何检查替代后审。发现违反条件则拒绝候选并修复/重新优化。按项目要求进行公差灵敏度和组合复核。单台用实测配片和区间扫描。采用 Monte Carlo 时报告补偿行程、全部失败样本与统计分母。用户指定计算软件时，优化、审核及公差计算沿用该软件/API；不支持的物理量明确报告，不能静默换后端。

用户指定计算软件/API时，计算、优化及验证沿用该软件/API；不能用技能默认脚本静默替代。对照时保留采样、参考及制造状态的实际差异。
