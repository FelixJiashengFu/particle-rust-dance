# 引擎检查 / Engine checks

Windows 用户在解压目录中用 PowerShell 运行以下命令。源码构建时可把 `.\particle-dance.exe` 替换为 `cargo run --release --locked -p hive-app --`。每次输出请使用新的文件名。

Run the commands in PowerShell in the extracted folder. On Unix use `./particle-dance`. From the repository use `cargo run --release --locked -p hive-app --`. Choose a fresh name for each output.

## 核对一帧 / Check a frame

```powershell
.\particle-dance.exe check-forces tools/examples/coordination.yml --start-from tools/examples/coordination.xyz --backend cpu --strict --out-json cluster.json
.\particle-dance.exe check-forces tools/examples/finite-range/17_dynamic_ion_traps.yml --backend gpu --steps 20 --seed 42 --out-json traps.json
```

工具按原始粒子编号抽样。在每个坐标轴上，分别向正负方向移动 $h$ 和 $h/2$。两次中心差分经过外推后与实际引擎力比较。参考势能用双精度直接计算，独立于 CPU 和 GPU 的求力及邻居搜索代码。两边共享 YAML 到参数表的转换，因此需要另外检查参数和单位。旧轨迹帧中的力会重新计算。

Particles are sampled by original ID. Along each axis two central differences at $h$ and $h/2$ are extrapolated and compared with the engine force. The reference evaluates double-precision energy directly, independently of the CPU and GPU neighbor searches and force implementations. Both sides share the configuration parser and packed parameters. Check input coefficients and units separately. Forces in imported frames are recomputed.

对简单径向势，每个抽样粒子直接检查其余全部粒子。对于配位势和多体势，还需要重新计算受影响邻居的局部能量。默认最多 1024 个粒子时另做全体系检查，较大体系可加 `--bulk`。应变作用于周期镜像与盒子，压强包含动量项和内部相互作用的维里，不计墙壁和外场。全体系计算量至少随粒子数的平方增长。

Each sampled particle is checked against every other particle. Coordination and angular terms also require the affected neighbors' site energies. Global checks run by default for up to 1,024 particles and can be requested with `--bulk` for larger frames. The reference strains periodic images and the box together. Pressure includes kinetic and internal virial terms, excluding external fields and walls. The global check takes at least quadratic work.

| 结果 / Status | 解释 | Interpretation |
| --- | --- | --- |
| `pass` | 所检分量在当前容差内 | Checked components agree at the chosen tolerance |
| `mismatch` | 差分稳定，但至少一个分量超差 | At least one resolved difference exceeds tolerance |
| `inconclusive` | 差分精度不足或抽样力太小 | The differences are uncertain or all sampled forces are too small |

若出现偏差，先看 `notes`、`near_force_cap` 和 `near_velocity_cap`。这两个计数只反映本帧中接近上限的粒子，无法统计以前发生的裁剪。再改变 `--displacement`，用 `--ids 2,4` 定点检查。切勿通过放宽容差掩盖网格漏算。磁场和涡旋需要单独的动力学检查。

Inspect `notes`, `near_force_cap` and `near_velocity_cap`. These counts describe only the current frame and cannot count earlier clipping. Vary `--displacement` and select specific atoms with `--ids 2,4`. Check the physical range before changing the tolerance. Magnetic and vortex forces need separate tests.

参考计算按原始粒子编号累加，避免 CPU 与 GPU 的空间排序改变差分结果。检查仍逐一访问所有粒子，只在确认某个粒子对在全部探针位置都没有贡献时跳过重复求值。若示例中只有少数分量的差分不确定，先保持容差不变，把位移减半后再次检查，保留两次结果。

The reference sums in original particle ID order so that storage order cannot change a derivative. It visits every other particle and skips repeated energy evaluations only for pairs that cannot contribute at any probe position. If a few differences are uncertain, halve the displacement while retaining the same tolerance, then compare both reports.

## 监测中间帧 / Monitoring intermediate frames

```powershell
.\particle-dance.exe check-forces tools/examples/coordination.yml --start-from tools/examples/coordination.xyz --backend cpu --steps 1000 --monitor-every 16 --reject-caps --max-energy-change-per-particle 0.0001 --strict --out-json monitored.json
```

`--monitor-every` 从起始帧开始，每隔指定步数读取一次全体粒子，也包含不足一个间隔的末帧。上例共检查 64 帧。每帧以双精度累加报告的粒子势能、动能和动量，记录相对初始帧的最大 $|E-E_0|/N$ 和 $|\mathbf P-\mathbf P_0|/N$ 以及对应步数。汇总不保留整段轨迹。GPU 每次采样都要回读，测速度时请关闭监测。

The interval starts at the initial frame. The last frame is always included, even for a short final interval. This example samples 64 frames. Each sample reduces reported particle potential energies, kinetic energies and momenta in double precision. The summary retains peak $|E-E_0|/N$ and $|\mathbf P-\mathbf P_0|/N$ and their steps without storing the full trajectory. GPU monitoring requires a readback per sample. Disable it for timing.

`--reject-caps` 在任一观测帧有粒子受力或速度达到相应上限的 99.999% 时返回失败。即使每步采样，也看不到单步内部的所有裁剪。`--max-energy-change-per-particle` 指定允许的每粒子能量变化峰值，示例阈值只适用于本次数值实验。控温、控压、反应、外力或墙壁可能改变能量或动量。仅末帧进行受力差分。判断结果请同时看 `report.outcome`、`monitor.summary` 和 `failures`。监测阈值独立于 `--strict`，超出阈值时仍写出报告。

`--reject-caps` returns failure if a particle reaches 99.999% of a force or speed limit in any sampled frame. Sampling every step can still miss clipping within a step. The energy threshold in the example applies only to this numerical test. Thermostats, barostats, reactions, fields or walls may change energy or momentum. The final frame alone receives the force derivative check. Read `report.outcome`, `monitor.summary` and `failures` together. The monitoring limits operate independently of `--strict` and preserve the report on threshold failure.

## 解析轨迹与守恒性 / Analytic trajectories and conservation

```powershell
.\particle-dance.exe run tools/examples/compensated-drift.yml --start-from tools/examples/compensated-drift.xyz --steps 1024 --backend cpu --out-xyz flight.xyz
.\particle-dance.exe run tools/examples/cyclotron.yml --start-from tools/examples/cyclotron.xyz --steps 10000 --thermo-every 25 --backend gpu --out-csv orbit.csv
```

自由飞行的末坐标应为 $(8192.25,11999.75,15360.125)$。回旋运动的理论动能为 0.5，半径为 0.5。用相同总模拟时间将步长减半检查相位。积分步长、限力、初始排布与模型范围都会影响结果。请使用同版本的检查点续算。详见[理论](THEORY.md)。

Free flight ends at $(8192.25,11999.75,15360.125)$. The cyclotron test has kinetic energy 0.5 and radius 0.5. Check phase error by halving the step at fixed physical duration. Time step, clipping, placement and range all affect the result. Resume checkpoints with the same version. See [theory](THEORY.md).

## 重复计时 / Repeated timings

```powershell
.\particle-dance.exe bench --config tools/examples/switched-morse.yml --backend gpu --warmup 20 --steps 500 --repeats 5 --out-json timing.json
```

每次重复从同一份预热状态出发，在计时结束后核对完整终态摘要。比较两台设备时，应对照受力、守恒误差和统计量。不同硬件及驱动的浮点运算次序可能不同。

Every repeat starts from one warm state. The complete final state is hashed after timing. Compare forces, conserved quantities and observables across devices. Hardware and drivers can round floating-point operations differently.

## 十万粒子对照 / A large-system control

预设 10 用于测吞吐量。大量粒子达到限速时，受力核对仍可能通过。下面的有限作用范围示例和[低密度晶格](../tools/examples/morse-sheet-100k.yml)都启用位移补偿，粒子数、Morse 系数、步长和上限相同，但密度、初温及排布不同。请分别查看两份报告中的限速计数。该规模默认只核对抽样力。

Preset 10 measures throughput. Correct force derivatives can coexist with many particles hitting the speed cap. The finite-range example and the [lower-density sheet](../tools/examples/morse-sheet-100k.yml) both enable compensated drift and use the same particle count, Morse coefficients, time step and limits. Their density, temperature and placement differ. Inspect the near-limit counts in both reports. Only sampled forces are checked by default at this size.

```powershell
.\particle-dance.exe check-forces tools/examples/finite-range/10_benchmark_100k.yml --backend gpu --steps 20 --sample 256 --monitor-every 1 --out-json throughput.json
.\particle-dance.exe check-forces tools/examples/morse-sheet-100k.yml --backend gpu --steps 20 --sample 256 --monitor-every 1 --out-json sheet.json
```
