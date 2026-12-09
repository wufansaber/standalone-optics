# 固定像面的 Huygens MTF

在支持的同轴顺序折射模型上，使用实际出射方向与光程在探测平面叠加标量子波。各有效波长共享像面坐标，各波长的强度按权重叠加，保留横向色差。该方法基于 [Optiwork v1.4.0 的传播内核](https://github.com/wufansaber/optiwork/blob/v1.4.0/backend/huygens.py)，处方由本技能的独立光线追迹器计算。

在技能根目录运行以下示例。输出频率单位为 lp/mm。

```sh
python scripts/standalone_optics.py --model examples/local-optimizer-20261109/best-model.json --mtf --mtf-method huygens --mtf-samples 256 --huygens-image-samples 256 --mtf-max-frequency 50 --huygens-device cpu --out output/huygens.json
```

- `--mtf-samples` 控制入瞳采样。`--huygens-image-samples` 选择每边 64、128、256、512 或 1024 个像素。`--huygens-image-delta-um` 以 µm 指定像素间距，默认 0 表示按视场自动设置。
- `--huygens-device auto` 在小任务上使用 CPU，较大任务可使用支持双精度和 64 位原子操作的 OpenCL GPU。显式选择 `gpu` 时，设备不可用会报告失败。CPU 可仅安装 NumPy，另安装 Numba 可以加速网格累加。报告的 `propagationBackend` 给出实际设备。
- 用 `--mtf-all-waves` 同时输出各波长的单色结果。多色合成后才对 OTF 取模，逐色 MTF 幅值的加权平均会丢失色间位移。
- 收敛检查先固定像素间距、窗口和视场，加密入瞳。再把像素间距减半、每边像素数加倍，最后固定间距扩大窗口。检查报告里的弧矢和子午曲线、边缘能量以及采样警告。瞳相位欠采样时该组结果标记失败。
