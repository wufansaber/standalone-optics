# 薄弯月片的项目边界

适用于同轴球面/平面玻璃折射元件，特别是显微镜方面的薄弯月片。各片按真实机械外径D计算，不能拿CA代替D。数字由项目/工艺选择，未指定时不自动继承本示例。

CT、轴向径向最薄处和两面间最短实体距离是不同量。深弯月可能CT/轴向ET合格，实体薄壁仍不合格；接受候选前同时检查。逐片保存实际D、CT/D、最短距离/D、材料、上下限及见证位置。特殊轮廓/异径/非球面超出本脚本支持范围时标未核实，不用缩径绕过。

`scripts/check_manufacturing.py MODEL --policy POLICY --out REPORT`支持可选`diameter_scaled_thickness`：`center_floor_mm`/`center_fraction`限制CT，`face_floor_mm`/`face_fraction`限制最短曲面间距；`diameter_break_mm`与`radial_floor_small_mm`/`radial_floor_large_mm`对成品径向最薄处作两档限制；`supported_min_diameter_mm`/`supported_max_diameter_mm`限定工艺范围。下限均与原全局/逐片限制取最大值，不能通过旧局部覆盖减薄。

独立门会按输入实际OD展开逐片覆盖值，返回`effective_policy`。`process_screen`也直接执行这些尺度限值。`max_clear_to_mechanical_diameter_ratio`与`min_optical_edge_reserve_mm`同时检查。优化中OD扩大时立即重算厚度和曲率；先恢复几何/通光，只有所有硬门通过的状态才进入光学排名和新光路推荐。未通过的试算保存为明确标识的拒绝/探索记录。

本10X显微镜项目的示例工程分配：CT>=max(1.5mm,0.10D)，最短曲面间距>=max(1.5mm,0.08D)，D<20mm时径向最薄>=1.5mm、20–50mm时>=2mm；CA/OD<=0.95，CA外径向余量>=0.5mm。这些值在项目明确启用后作为硬限，并非通用ISO或供应商保证。当前Ohara各牌号共用保守分档，材料身份逐片保留，未确认工艺不得单片减薄。原O7身份或其他项目限值更严格时保持较大值。

可复制[配置示例](meniscus-thickness-policy.example.json)并按项目改值。普通负片厚径比、不同口径边厚的经验语境见[加工与装配边界](manufacturing-boundaries.md)；不能把经济经验线说成物理可制造性极限。弯月定心、倒角、接触带、装入顺序及制造公差仍需相应证据，不由本几何检查代替。
