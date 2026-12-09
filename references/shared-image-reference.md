# 多色共同像面的评价函数

先按实际成像方式确定允许的补偿量。多色在同一探测器坐标系叠加或用于跨通道定位时，每个视场共用一个横向参考点及规定的探测面。保留谱间相对倾斜、横向色差和离焦。各波长可分别去除常数活塞。共同倾斜以同一物理像移拟合，换算为各色的波数时考虑波长和像方折射率。只验单色锐度时可以独立定心；硬件逐通道调焦或后处理配准时，要记录实际补偿量，同时保留补偿前的像移和焦移。

## Optiwork OPDX

原生建表器按视场产生连续 OPDX 行，组内的各波长依次排列。复制、调权或压缩时保留其物理分组。组内插入 BLNK 或其他操作数会切换参考；单色组各自选主光线并拟合倾斜，可能掩盖色间像移。逐色诊断组可以与明确的多色目标并存。

共像点项目使用 OPDX 时，在提交优化前向 [分组检查脚本](../scripts/check_optiwork_reference.py) 输入实际待发的项目或含 project 的请求 JSON。也可在调用入口引入 check_common_opdx(project)。默认检查全部正权重场和波长，显式的工作子集按实际归一化物场坐标和波长槽声明。重开模型后，用同一次 evaluateMeritFunction 返回的数据验证原生分组、参考球、主波长和固定像面。批请求应取实际生效的项目及匹配的评价响应。当前原生元数据核对支持 Optiwork 的 OPDX referenceDefinitionVersion 2。

```sh
python scripts/check_optiwork_reference.py request.json
python scripts/check_optiwork_reference.py project.json --evaluation evaluation.json
```

对其他后端核对相应的实际物理参考。按成像应用直接验证带内或合成 MTF，在固定像面、同一像方频率下比较中心及边场的 S/T 曲线与采样收敛。多色非相干强度像在频域按实际谱权重合成复 OTF 后取模。逐色 RMS 用于诊断，另外报告谱间像移和需要时的轴向最佳焦点差。频点、波长、权重及限值由当前项目确定。

## 共同像面的多色验收

固定实际探测面，核对所有要求的视场、有效波长和权重。每个场报告任意两工作波长的最大实主光线像面距离，保留最差场和波长对。Optiwork 的 Lateral Color 用 `fieldSpans` 和 `maxSpectralSpanUm` 读全谱跨度，`maxPrimaryOffsetUm` 用于诊断相对主波长的偏移。Zemax 同处方比较时采用相同的实光线与波长范围。

按项目规定的像方频率分别复验多色弧矢和子午 MTF。项目给出色差和两向 MTF 限值时，可用 `optiwork_audit_polychromatic_quality` 或本地 API `auditPolychromaticQuality` 提交同处方审核。最终判断时检查实际频率、所有要求的场和波长以及瞳面采样收敛。题面只给波前和色差限值时，记录多色 MTF 作为诊断，达标判断采用题面已规定的限值。

逐色 PV 或 RMS 通过后仍须检查共同像面的全谱像点跨度。只给出单波长、缺少某场结果或算法报告无法可靠计算时，标明相应的验收项待复验。
