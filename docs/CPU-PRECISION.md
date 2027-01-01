# CPU 计算精度与性能 / CPU precision and throughput

[中文](#中文) · [English](#english) · [示例 YAML / Example](../tools/examples/cpu-f64.yml) · [复测脚本 / Reproduction](cpu-validation/reproduce.py)

## 中文

| 需要解决的问题 | 推荐选择 | 代价和范围 |
| --- | --- | --- |
| 交互运行、批量筛选、已有轨迹对照 | `cpu` 或 `cpu-sparse` | 保留原有单精度计算路径。CPU 自动选择只在两种网格间切换。 |
| 大坐标下小位移、长时间守恒、独立力校验 | `cpu-f64` | 双精度力和积分。适用于支持的定体积模型。 |
| 光滑周期势的定能量积分误差 | `cpu-yoshida4` | 同一套双精度计算，每个外步求力三次。关闭温控、控压和去漂移。 |

在工作室载入 [32 号预设](../presets/32_nve_precision.yml)，然后在左侧「引擎」旁点击「…」，可以查看各项的适用条件。命令行可在同一目录运行以下示例。使用全新的输出路径。

```sh
./particle-dance run tools/examples/cpu-f64.yml --backend cpu-f64 \
  --steps 1000 --checkpoint nve.ckpt --out-f64 step1000.json
./particle-dance run tools/examples/cpu-f64.yml --backend cpu-f64 \
  --steps 2000 --checkpoint nve.ckpt --resume --out-f64 step2000.json
./particle-dance check-forces tools/examples/cpu-f64.yml --backend cpu-yoshida4 \
  --steps 1000 --monitor-every 4 --reject-caps --strict --out-json check.json
```

前两条命令的终点分别是第 1,000 和 2,000 步。续算时保持输入、种子和后端一致。`--out-f64` 写入新的原生末态 JSON，保留粒子编号、物种、质量、位置、跨周期坐标、速度、力、势能、系统总量和压力张量。张量顺序为 xx、yy、zz、xy、xz、yz。旧的显示、XYZ 和通用统计接口仍有单精度字段，续算请使用检查点。

第三条命令在相同的物理时长下采集 251 帧，检查总能量和总动量相对初态的最大变化，并用独立能量差分检查末帧受力、维里和压力张量。不要用受力接近零的对称初态代替动态测试。采样无法排除帧间出现限幅的可能。

### 适用范围

- 两种双精度后端都支持径向势、Sutton–Chen 金属、Ewald、反应场、阻尼力平移、重力、电场和谐振阱。配置参数和共用初态来自单精度格式。两种双精度模式之间直接切换保留全部工作位，切换到其他引擎时则使用单精度显示帧。
- `cpu-f64` 支持速度 Verlet、Langevin BAOAB、周期和两种墙面边界。速度 Verlet 可关闭温控或使用 Berendsen、Langevin、随机速度重标定。变体积、反应和转化、键级与角势、磁场、涡旋、Nosé–Hoover 和最小化请使用原有引擎。
- `cpu-yoshida4` 需要 `velocityVerlet`、周期边界、固定体积、`thermostat: none` 和 `removeDrift: 0`。中间子步为负，过大的时间步可能造成不稳定。硬截断、力或速度限幅以及施力笔刷都会破坏理想的四阶精度。
- 双精度后端对未截断的势计算全部粒子对。此时耗时随粒子数的平方增长，工作室限制为 4,096 个粒子。对大体系请设置合适的有限截断，并按模型选择 `neighborSkin`。不要仅为加速而任意截短长程力。

## English

Start with [preset 32](../presets/32_nve_precision.yml) or launch `gui --engine cpu-f64` to run it directly. For routine screening use the standard CPU grid or sparse grid. Select **CPU · Double precision** for fixed-volume radial models, or **CPU · NVE order 4** for smooth periodic systems without a thermostat, barostat or drift removal. The example above shows how to run to step 1,000, resume to step 2,000, then check a separate fourth-order trajectory. Keep the seed, model and backend fixed on resume.

### Arithmetic and state

The shared YAML parameters, initialization and viewport enter at single precision. Both new backends keep native doubles for subsequent wrapped and unwrapped motion, velocities, force evaluation, per-atom potential energy and reductions. They support radial interactions, Sutton–Chen metals, Ewald or cutoff electrostatics, gravity, electric fields and harmonic traps. The standard double-precision mode accepts velocity Verlet or Langevin BAOAB, including periodic, reflecting and soft-wall boundaries. Available Verlet thermostats are Berendsen, Langevin and stochastic velocity rescaling. Use existing engines for angular forces, bond orders, reactions, conversions, magnetic fields, vortices, Nosé–Hoover, variable volume or minimization.

The cell index holds positions, species and indices. Ordered rows make the order of addition independent of list rebuilds and Rayon scheduling. A positive skin permits reuse while the displacement bound fits the remaining buffer. Oversized rows fall back to direct evaluation. With an unbounded interaction the entire search is quadratic and includes tails that the legacy grids can omit. Studio allows at most 4,096 particles for that case. Choose a physically appropriate finite range before scaling up.

For `cpu-yoshida4`, one public step advances three velocity Verlet stages with relative lengths $w$, $1-2w$ and $w$, where $w=1/(2-2^{1/3})$. The coefficients sum to one, and the sum of their cubes vanishes. The middle stage runs backwards. Check for close contacts, discontinuities, clipping and step-size instability. Fourth-order convergence requires sufficiently smooth forces. A time-step study and a separate electrostatic tolerance study establish different sources of error.

### Reading results

- `--out-f64` writes a new JSON document with schema `particle-dance.cpu-f64.v1`. The backend field distinguishes the integrators. The particle array includes persistent IDs and zero-based species indices. Pressure components follow xx, yy, zz, xy, xz, yz.
- `--checkpoint` saves the working state for exact continuation. Switching directly between the two double-precision modes keeps all working bits. A switch through a different engine or an XYZ round trip has single-precision resolution. Shared reports also retain single-precision fields.
- `check-forces` differentiates an independent energy at the native coordinates. It reports force RMS, virial and pressure errors and flags inconclusive differences. Monitoring samples energy and momentum on the requested frames. A symmetric lattice at rest may give no measurable force signal. Compare later frames and halve the time step over a fixed physical duration.

## v0.25.0 实测 / Measurements

[逐次记录 / Timings and errors](cpu-validation/results-m2.json) · [OpenMM 对照 / Cross-check](cpu-validation/openmm-reference.json)

**Apple M2 · macOS arm64 · 4 Rayon threads · Rust release build.** The baseline is [0f9a5eb](https://github.com/FelixJiashengFu/particle-rust-dance/commit/0f9a5eb9d3568754fbcb2b2cc6f6fd0b58e34b75), the integrated main branch before this work. It identifies as 0.24.0 and includes changes made after that tag. These headless measurements exclude rendering. Each binary warmed up for 40 steps with seed 42. Four alternating invocations per binary each timed three repeats from a saved state. The table reports median milliseconds per step. Every final state hash matched across both builds within each row.

基线为此次优化前已合并的主分支 `0f9a5eb`，版本号仍为 0.24.0，包含原发布标签之后的改动。下表不计绘图。固定种子 42，预热 40 步，每个程序交替调用四轮，每轮从同一存档计时三次。每行取各 12 次的中位数，新旧程序末态哈希逐一相同。系统负载会影响结果，几个百分点的差异不宜解读为稳定提速。

| 场景 / Workload | 粒子 / Atoms | 原版 ms/step | 新版 ms/step | 吞吐比 / Speedup |
| --- | ---: | ---: | ---: | ---: |
| Morse · 2D | 100,000 | 38.772 | 21.132 | 1.83× |
| Morse mixture · 2D | 2,048 | 1.0133 | 0.5598 | 1.81× |
| LJ · grid | 32,768 | 16.462 | 14.307 | 1.15× |
| LJ · sparse grid | 32,768 | 16.863 | 14.465 | 1.17× |
| LJ · neighbor list | 32,768 | 5.743 | 5.601 | 1.03× |
| LJ · small | 216 | 0.0842 | 0.0832 | 1.01× |
| Morse · switched | 216 | 0.1168 | 0.1143 | 1.02× |

### 定能量对照 / Fixed-time NVE comparison

The 216-particle LJ example uses a 0.4 skin. Each run covers two reduced time units with 251 samples and no sampled caps. Values below are the medians for seeds 42, 43 and 44. The peak energy and momentum changes are measured per particle relative to each run's initial state. The force column is the RMS difference from independent energy derivatives at the final native frame, sampled on 12 atoms. Step sizes are rounded to the input format.

采用 216 粒子 LJ 示例、0.4 的邻居表缓冲层、相同名义物理时长 2 和 251 个采样点。种子为 42、43、44，表中为三次结果的中位数。没有采样帧接近限幅。能量和动量列为相对于各自初态的每粒子最大偏差。最后一列在各自的末态抽取 12 个粒子，用独立能量差分求受力均方根误差。步长会按输入格式舍入。

| 后端 / Backend | 步数 / Steps | 求力次数 / Force calls¹ | 最大能量偏差 / Peak ΔE/N | 最大动量偏差 / Peak Δp/N | Force RMS |
| --- | ---: | ---: | ---: | ---: | ---: |
| cpu | 1,000 | 1,000 | 9.54e-5 | 1.90e-7 | 1.31e-5 |
| cpu-f64 | 1,000 | 1,000 | 9.36e-5 | 2.90e-16 | 3.44e-11 |
| cpu-f64 | 3,000 | 3,000 | 1.04e-5 | 8.05e-16 | 3.51e-11 |
| cpu-yoshida4 | 1,000 | 3,000 | 3.04e-7 | 5.25e-16 | 3.53e-11 |
| cpu-yoshida4 | 2,000 | 6,000 | 1.52e-8 | 5.57e-16 | 4.00e-11 |
| cpu | 64,000 | 64,000 | 1.07e-5 | 2.12e-6 | 1.26e-5 |
| cpu + compensatedDrift | 64,000 | 64,000 | 2.60e-6 | 2.19e-6 | 1.04e-5 |
| cpu-f64 | 64,000 | 64,000 | 2.28e-8 | 2.18e-15 | 4.66e-11 |

¹ 不计共同的初态求力。Excludes the common initial evaluation.

- 在步长 0.002 下，双精度改善了受力与动量，单独提高浮点精度对能量偏差影响较小。固定 3,000 次求力时，四阶模式的能量偏差约为二阶双精度的 1/34。步长缩小至 0.00003125 后，双精度 Verlet 相比常规 CPU 的能量偏差约缩小 469 倍。不同体系不能直接套用这些倍数。
- At a 0.002 step, integration error dominates the energy change. At equal cost in force evaluations, the fourth-order mode reduces this example's peak error about 34-fold versus double Verlet. At 0.00003125, ordinary Verlet shows a roundoff floor while double Verlet still benefits from step refinement. Timing on this same 216-particle list was 0.0396, 0.1034 and 0.2810 ms per outer step for `cpu`, `cpu-f64` and `cpu-yoshida4`, respectively.
- 每个外步的时间分别为 0.0396、0.1034 和 0.2810 毫秒。四阶方法适合时间积分误差占主导的光滑定能量模型，常规模式更适合快速筛选。
- Ewald accuracy also depends on the reciprocal-space plan. Tightening the configured tolerance from 1e-4 to 1e-8 reduced the measured force RMS from 1.23e-4 to 8.13e-8 in the molten salt and from 5.67e-4 to 6.67e-8 in the planar salt at step 6. The tolerance is relative, while these measured differences are absolute. Ewald 截断与浮点舍入是不同的误差来源，需单独做收敛测试。

### 外部对照 / OpenMM Reference

OpenMM 8.6.1 independently differentiated the shifted pair energy. Across the two double-precision engines and three seeds, the largest absolute position and velocity component differences after 100 independently integrated steps were 3.56e-15 and 3.25e-14 or less. Re-evaluating the step-1,000 frames gave maximum force component and total potential differences of 2.46e-13 and 2.62e-12 or less. These compare the 216-atom LJ example only.

两种双精度模式各测三个种子。OpenMM Reference 独立推进 100 步，对照跨周期位置与速度。第 1,000 步使用同一份末态坐标重新求力与势能。两个检查分别验证积分过程和定帧计算，不据此推断长时间轨迹完全重合。

### 复测 / Reproduce

Build both revisions separately with `cargo build --release --locked -p hive-app`. Run from the source checkout, replacing the baseline path. The last command needs NumPy and OpenMM. 两次构建请使用独立的目标目录，替换基线路径并选择新的输出文件。

```sh
python3 docs/cpu-validation/reproduce.py \
  --baseline ../baseline/target/release/particle-hive-rs \
  --candidate target/release/particle-hive-rs --threads 4 --out results.json
python3 docs/cpu-validation/openmm_check.py \
  --candidate target/release/particle-hive-rs --out openmm.json
```
