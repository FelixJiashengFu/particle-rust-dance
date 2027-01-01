# 引擎新方法 / Newer engine methods

本页说明四组可选设置：邻居表、静电、`velocityRescale` 控温与 `fire` 最小化、金属的 `suttonChen` 势。不写这些设置时，模拟结果与 v0.19.0 逐位相同。CPU 与 GPU 引擎都支持全部设置。算法来自公开论文，代码为独立实现。

This page describes four groups of optional settings: neighbor lists, electrostatics, the `velocityRescale` thermostat with the `fire` minimizer, and the `suttonChen` potential for metals. Files without them give the same bits as v0.19.0. Both engines support all of them. The algorithms come from published papers and the code is an independent implementation.

| 设置 / Setting | 用途 / Purpose | 示例 / Example |
| --- | --- | --- |
| `simulation.neighborSkin` | 复用邻居表以加速 / Reuses neighbor lists for speed | [neighbor-list.yml](../tools/examples/neighbor-list.yml) |
| `electrostatics` | 带电粒子的长程作用 / Long-range forces between charges | [molten-salt.yml](../tools/examples/molten-salt.yml), [planar-ions.yml](../tools/examples/planar-ions.yml) |
| `thermostat: velocityRescale`, `removeDrift` | 正则系综控温 / Canonical temperature control | [velocity-rescale.yml](../tools/examples/velocity-rescale.yml) |
| `integrator: fire`, `forceTolerance` | 快速结构弛豫 / Fast relaxation of a structure | [fire-quench.yml](../tools/examples/fire-quench.yml) |
| `interactions.suttonChen` | 面心立方金属与合金 / Fcc metals and alloys | [metals/](../tools/examples/metals/copper.yml) |

<a id="neighbor-list"></a>

## 邻居表 / Neighbor list

`neighborSkin` 是一段长度，默认 0，即每步都搜索网格。取正值 $s$ 时，引擎保存距离小于 $r_c+s$ 的粒子对。截断半径为 2.5 时可从 0.3 到 0.5 开始试。

`neighborSkin` is a length and defaults to 0, which searches the grid at every step. For a positive value $s$, the engine stores pairs closer than $r_c+s$. With a cutoff of 2.5, try 0.3 to 0.5.

GPU 使用半缓冲距离判据（[Verlet，1967](https://doi.org/10.1103/PhysRev.159.98)）。CPU 在每次求力前计算粒子相对上次建表位置的位移。任意两粒子的相对位移有两个上界，分别为最大的两个位移长度之和，以及所有位移向量的轴对齐包围盒对角线长度。只要较小的上界仍在剩余缓冲距离内，CPU 就可以复用邻居表。这对整体平移或只有少数粒子移动较快的体系尤其有用。周期边界按最小镜像处理，盒子缩小时扣除收缩量，两种判据都留有舍入余量。

The GPU uses the half-skin criterion ([Verlet, 1967](https://doi.org/10.1103/PhysRev.159.98)). Before evaluating forces the CPU bounds relative motion since the last build in two ways. One bound is the sum of the two largest displacement lengths. The other is the diagonal of the axis-aligned bounding box of all displacement vectors. The list can be reused while the smaller bound fits the remaining skin, including for a translating system or a single fast particle. Displacements use the minimum image on periodic axes. Both checks account for box contraction and rounding.

```yaml
simulation:
  minGridSize: 2.5
  neighborSkin: 0.4
```

粒子对的力先舍入为整数再相加，因此结果与求和次序无关（思路见 [Le Grand 等，2013](https://doi.org/10.1016/j.cpc.2012.09.022)）。同一引擎上，任意正的 `neighborSkin`、线程数、批长和检查点续算都给出逐位相同的轨迹。有化学反应时，只有 `neighborSkin` 相同才保证这一点。使用与不使用邻居表的两次运行会在末位舍入上不同，因此长轨迹会逐渐分开。GPU 记录的压强张量仍按单精度累加，末位数字可能随 `neighborSkin` 变化，但不影响轨迹。

Pair forces are rounded to integers before they are added, so the result does not depend on the order of the sum (the idea is described by [Le Grand et al., 2013](https://doi.org/10.1016/j.cpc.2012.09.022)). On one engine, any positive `neighborSkin`, number of threads, batch length or restart from a checkpoint gives the same bits. With reactions this holds only for equal values of `neighborSkin`. Runs with and without a list round differently in the last digit, so long trajectories separate. The pressure tensor recorded on the GPU is still added in single precision. Its last digits can depend on `neighborSkin`, without any effect on the trajectory.

要求每种相互作用都有有限截断，且 `minGridSize` 不小于最长截断。`suttonChen` 与静电可以使用邻居表，Stillinger–Weber 和 Tersoff 会被拒绝。整数单位由 `maxForce` 决定。若 `maxForce` 远大于模型中的常见力，单个势的力会在约 $2.6\times10^5$ 倍常见力处限幅，`validate` 会报告这个数值。只有重叠的粒子会达到它。对 Yukawa 势和很陡的指数排斥，参数本身不能给出常见力的大小，限幅值可能过高。此时请把 `maxForce` 保持在默认的 $10^5$ 附近，取 $10^9$ 或更大会损失有效数字，可用 `check-forces` 检查。

Every interaction needs a finite cutoff, and `minGridSize` must be at least the longest one. Lists work with `suttonChen` and electrostatics. Stillinger–Weber and Tersoff potentials are refused. The integer unit follows from `maxForce`. If `maxForce` is far above the ordinary forces of the model, the force of a single potential is capped at about $2.6\times10^5$ times such a force, and `validate` reports the value. Only overlapping particles reach it. For Yukawa pairs and very steep exponential repulsion the parameters do not tell how large ordinary forces are, and the cap can be far too high. Keep `maxForce` near its default of $10^5$ there. Values of $10^9$ and more cost digits, which `check-forces` shows.

下表为 Apple M2 上每步的毫秒数，体系为截断 2.5 的 Lennard-Jones 流体，三种情形交替运行，取五轮中最快的一次。密度为 0.8，温度为 1，用朗之万动力学，步长 0.004，从晶格出发并预热 40 步。`neighborSkin` 在三维中 GPU 取 0.4、CPU 取 0.3，二维中取 0.5。测量时机器上还有其他程序在运行。CPU 上不用邻居表的求力代码也比 v0.19.0 快，结果逐位不变。

The table gives milliseconds per step on an Apple M2 for a Lennard-Jones fluid with a cutoff of 2.5. The three variants ran in turn, and the fastest of five rounds is shown. The density is 0.8 and the temperature 1, with Langevin dynamics, a time step of 0.004 and 40 warm-up steps from a lattice. `neighborSkin` was 0.4 on the GPU and 0.3 on the CPU in 3D, and 0.5 in 2D. Other programs were running at the time. On the CPU the force code without a list is also faster than in v0.19.0, with the same bits.

| 体系 / System | 引擎 / Engine | v0.19.0 | 无邻居表 / No list | 邻居表 / List | 加速 / Speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| 3D, 97,336 | GPU | 5.07 | 5.11 | 1.70 | 3.0 |
| 3D, 32,768 | GPU | 1.77 | 1.78 | 0.64 | 2.8 |
| 3D, 4,096 | GPU | 0.46 | 0.46 | 0.12 | 4.0 |
| 2D, 99,856 | GPU | 1.61 | 1.59 | 0.69 | 2.3 |
| 3D, 97,336 | CPU | 43.0 | 23.4 | 8.9 | 4.9 |
| 3D, 32,768 | CPU | 25.7 | 14.2 | 5.4 | 4.8 |
| 3D, 4,096 | CPU | 4.16 | 2.44 | 0.85 | 4.9 |
| 2D, 99,856 | CPU | 16.1 | 12.5 | 5.8 | 2.8 |

每个邻居表条目占 4 字节，三维中 97,336 个粒子约需 42 MiB 显存。局部密集处会让邻居行变长，增长上限通常为 512 MiB，超出的粒子改为搜索网格。

Each listed neighbor takes 4 bytes, and 97,336 particles in 3D need about 42 MiB on the GPU. A dense spot makes the rows longer, usually up to 512 MiB in total. Particles beyond that search the grid instead.

<a id="electrostatics"></a>

## 静电 / Electrostatics

顶层 `electrostatics` 块让所有带电粒子两两相互作用，电荷取自 `particles.<名称>.charge`。无需再写 `coulomb` 规则。两者并用会重复计算，校验会给出警告。二维模拟使用同样的 $1/r$ 作用，相当于一层离子，而不是对数形式的二维库仑气体。

The top-level `electrostatics` block makes all charged particles interact, with the charges from `particles.<name>.charge`. It needs no `coulomb` rule. Using both counts the interaction twice, and the validator warns. Two-dimensional runs use the same $1/r$ interaction, as in a layer of ions, not the logarithmic form of a 2D Coulomb gas.

```yaml
electrostatics:
  method: ewald        # ewald | reactionField | dampedShiftedForce
  constant: 30.0
  cutoff: 3.0          # <= minGridSize, < L/2
  tolerance: 1.0e-4
```

| 字段 / Key | 默认 / Default | 含义 / Meaning |
| --- | --- | --- |
| `method` | 必填 / required | 见下文 / See below |
| `constant` | 1 | 库仑常数 $k_e$，两个单位电荷相距 1 时的能量 / Coulomb constant: energy of two unit charges at distance 1 |
| `cutoff` | 必填 / required | 对项的截断半径 / Range of the pair term |
| `tolerance` | 1e-4 | 仅 Ewald。力的均方根误差，以平均离子间距处的典型力为单位 / Ewald only. RMS force error in units of the force between typical charges at the mean ion spacing |
| `alpha` | 自动 / automatic | 屏蔽电荷的宽度倒数 / Inverse width of the screening charges |
| `kmax` | 自动 / automatic | 仅 Ewald。沿最短边的最大波数 / Ewald only. Largest wave number along the shortest edge |
| `dielectric` | 导体 / conductor | 仅反应场。截断外的相对介电常数 / Reaction field only. Relative permittivity beyond the cutoff |

**Ewald** 对全部周期镜像求和。波矢与 $\alpha$ 由 `tolerance` 按 [Kolafa 与 Perram（1992）](https://doi.org/10.1080/08927029208049126)的误差估计选取，净电荷由均匀背景抵消。

**Ewald** sums over all periodic images. The wave vectors and $\alpha$ follow from `tolerance` through the error estimates of [Kolafa and Perram (1992)](https://doi.org/10.1080/08927029208049126). A uniform background cancels any net charge.

```math
E=k_e\sum_{i<j,\,r<r_c}q_iq_j\frac{\mathrm{erfc}(\alpha r)}{r}
+\frac{k_e}{2V}\sum_{\mathbf k\ne0}\frac{4\pi}{k^2}e^{-k^2/4\alpha^2}\,|\rho(\mathbf k)|^2
-\frac{\pi k_e}{2V\alpha^2}Q^2-k_e s\sum_iq_i^2,
\qquad \rho(\mathbf k)=\sum_iq_ie^{i\mathbf k\cdot\mathbf r_i}.
```

$s$ 在波矢取全时为 $\alpha/\sqrt\pi$，引擎按实际使用的波矢修正它。二维时倒空间权重为 $`(2\pi/k)\mathrm{erfc}(k/2\alpha)`$，$V$ 为面积，背景项变为 $`-\sqrt\pi\,k_eQ^2/(\alpha V)`$。

$s$ is $\alpha/\sqrt\pi$ for a complete set of wave vectors, and the engine corrects it for the set in use. In 2D the weight in reciprocal space is $`(2\pi/k)\mathrm{erfc}(k/2\alpha)`$, $V$ is the area, and the background term becomes $`-\sqrt\pi\,k_eQ^2/(\alpha V)`$.

**`reactionField`** 与 **`dampedShiftedForce`** 只计算截断内的粒子对，更快，但属于近似。在一个热扰动的岩盐晶体中，截断为 4.9 倍最近邻距离时，力的相对误差为 6% 至 7%。不要用它们测量离子体系的压强。

**`reactionField`** and **`dampedShiftedForce`** use only the pairs within the cutoff. They are faster, but approximate. In a thermally displaced rock-salt crystal with a cutoff of 4.9 nearest-neighbor distances the relative force error was 6 to 7%. Do not use them to measure pressures of ionic systems.

```math
u_{\rm RF}=k_eq_iq_j\left[\frac1r+k_{\rm rf}r^2-\frac1{r_c}-k_{\rm rf}r_c^2\right],\quad
k_{\rm rf}=\frac{\varepsilon-1}{(2\varepsilon+1)r_c^3};\qquad
u_{\rm DSF}=k_eq_iq_j\left[\varphi(r)-\varphi(r_c)-\varphi'(r_c)(r-r_c)\right],\quad \varphi=\frac{\mathrm{erfc}(\alpha r)}{r}.
```

程序给出的势能还包含每个离子的常数项，它不产生力，也不影响压强：

The reported energy also contains a constant for every ion, which has no effect on forces or pressure:

```math
u_{{\rm RF},i}=-\frac{k_eq_i^2}2\left[\frac1{r_c}+k_{\rm rf}r_c^2\right],\qquad
u_{{\rm DSF},i}=-k_eq_i^2\left[\frac{\varphi(r_c)-r_c\varphi'(r_c)}2+\frac\alpha{\sqrt\pi}\right].
```

Ewald 是直接求和，运算量正比于粒子数乘波矢数。在 Apple M2 上，CPU 约 5,000 个离子、GPU 约 20,000 个离子以内较实用。没有网格方法（PME）。截断可取约 $0.9N^{1/6}$ 倍离子间距。启用邻居表时可以更长，几千个离子取 5 到 6 倍间距。GPU 使用单精度坐标，长盒子中 `tolerance` 低于约 1e-5 时请用 CPU。异号离子需要排斥核，例如 `wca`。

The Ewald sum is a direct one, with a cost proportional to the number of particles times the number of wave vectors. On an Apple M2 it is practical for up to about 5,000 ions on the CPU and about 20,000 on the GPU. There is no mesh method (PME). A cutoff of about $0.9N^{1/6}$ ion spacings is a good choice. With a neighbor list it can be longer, 5 to 6 spacings for a few thousand ions. The GPU stores coordinates in single precision, so use the CPU for a `tolerance` below about 1e-5 in long boxes. Ions of opposite charge need a repulsive core, for instance `wca`.

恒压运行沿用开始时选定的波矢，为盒边增长约 5% 留有余量。盒子再增大，误差就会超过 `tolerance`，达到其四倍以上时程序警告一次。运行途中才打开的控压器没有这份余量，重新开始运行后才有。设定了 `kmax` 时没有余量，也不警告。

A constant-pressure run keeps the wave vectors chosen at its start, with room for box edges that grow by about 5%. In a larger box the error exceeds `tolerance`, and the program warns once when it is more than four times as large. A barostat that is switched on during a run gets this room only when the run is started again. With `kmax` there is neither room nor a warning.

<a id="velocity-rescale"></a>

## 控温与守恒量 / Thermostat and conserved energy

`velocityRescale` 是 [Bussi、Donadio 与 Parrinello（2007）](https://doi.org/10.1063/1.2408420)的随机速度缩放，配合 `integrator: velocityVerlet` 使用。每步所有速度乘以同一个随机因子 $\alpha$，动能因此服从正则分布。`thermostatTau` 为弛豫时间，默认 0.5。

`velocityRescale` is the stochastic rescaling of [Bussi, Donadio and Parrinello (2007)](https://doi.org/10.1063/1.2408420) and works with `integrator: velocityVerlet`. In every step all velocities are multiplied by one random factor $\alpha$, which gives the kinetic energy its canonical distribution. `thermostatTau` is the relaxation time and defaults to 0.5.

```math
\alpha^2=c+(1-c)\frac{\bar K}{N_fK}\left(R_1^2+S\right)+2R_1\sqrt{c(1-c)\frac{\bar K}{N_fK}},\qquad
c=e^{-\Delta t/\tau},\quad \bar K=\tfrac12N_fT_*.
```

$R_1$ 为标准正态数，$S$ 为 $N_f-1$ 个标准正态数的平方和。与按均方速率缩放的 Berendsen 不同，它按动能控温，混合体系中的轻重粒子温度相同。它也适合与 `barostat: cellRescale` 合用。

$R_1$ is a standard normal number and $S$ the sum of the squares of $N_f-1$ others. Unlike the Berendsen mode, which scales by the mean squared speed, it controls the kinetic energy, so light and heavy particles in a mixture have the same temperature. It also works well with `barostat: cellRescale`.

- 总动量守恒时 $N_f=d(N-1)$。报告的温度仍为 $2K/(dN)$，因此读数低 $1/N$。JSON 给出 `degrees_of_freedom`。
- `removeDrift: n` 每 $n$ 步去除质心运动。用 `--start-from` 载入整体漂移的帧时需要它，否则漂移会算作热量，程序会给出警告。
- 完全静止的粒子无法被加热，请设 `initTemperature`。
- 电中性体系处于均匀电场时，总动量不变而程序不知道这一点，温度会偏高约 $1/N$。

- With a conserved total momentum $N_f=d(N-1)$. The reported temperature remains $2K/(dN)$ and therefore reads lower by $1/N$. The JSON summary gives `degrees_of_freedom`.
- `removeDrift: n` removes the motion of the center of mass every $n$ steps. It is needed after `--start-from` with a frame that drifts as a whole. The thermostat would otherwise take the drift for heat, and the program warns.
- Particles at rest cannot be heated. Set `initTemperature`.
- In a neutral system under a uniform electric field the total momentum stays fixed without the program knowing it. The temperature is then too high by about $1/N$.

程序记录控温、去漂移与体积移动交换的能量。总能量减去这一部分应当守恒，可用来检查时间步长。加上 `--out-csv` 或 `--out-json` 后，`run` 会打印其最大变化，CSV 增加 `conserved_energy` 列。`check-forces --monitor-every` 也使用该量。

The program books the energy exchanged by the thermostat, the drift removal and the volume moves. The total energy less this amount should be conserved, which is a check of the time step. With `--out-csv` or `--out-json`, `run` prints its largest change, and the CSV gains a column `conserved_energy`. `check-forces --monitor-every` uses the same quantity.

简化的 `noseHoover` 模式保持不变，用于复现旧结果。它不保证采样正则分布。在 216 个粒子的 Lennard-Jones 流体中，从目标温度起步时动能方差为正则值的 1.4 倍。起始温度偏离目标时，温度振荡衰减很慢，20 万步的后半段方差仍为正则值的 13 至 51 倍。测量热容或涨落时请改用 `velocityRescale` 或 Langevin，前者在同一测试中为 0.99 倍。

The simplified `noseHoover` mode is unchanged so that older results can be repeated. It does not guarantee a canonical distribution. In a Lennard-Jones fluid of 216 particles started at the target temperature, the variance of the kinetic energy was 1.4 times the canonical one. After a start at another temperature the oscillation of the temperature decays slowly, and in the second half of 200,000 steps the variance was still 13 to 51 times too large. Use `velocityRescale`, which gave 0.99 in the same test, or Langevin dynamics to measure heat capacities or fluctuations.

<a id="fire"></a>

## FIRE 最小化 / FIRE minimization

`integrator: fire` 使用 FIRE 2.0（[Guénolé 等，2020](https://doi.org/10.1016/j.commatsci.2020.109584)）。粒子沿力的方向加速，一旦上坡就停下并缩短步长。最大受力降到 `forceTolerance` 时结束，`run` 会打印结果和求力次数。未设 `forceTolerance` 时只在受力为零或无法继续下降时结束。

`integrator: fire` uses FIRE 2.0 ([Guénolé et al., 2020](https://doi.org/10.1016/j.commatsci.2020.109584)). The particles accelerate along the forces, and the search stops them and shortens its step whenever it goes uphill. It ends when the largest force falls to `forceTolerance`, and `run` prints the outcome with the number of force evaluations. Without `forceTolerance` it ends only at zero force or when it finds no way down.

```yaml
simulation:
  integrator: fire
  forceTolerance: 0.001
```

在含空位的 213 原子硅中，`dT` 取 0.005，从八组随机位移出发，把最大受力降到 0.001，`fire` 需要 98 到 126 次求力，`minimize` 需要 319 到 378 次。容差宽松时两者相近。搜索中所有粒子质量按 1 处理，过程中的速度和温度没有物理意义。它不能与恒压、反应、`convertTo` 或磁场合用。

In silicon with vacancies (213 atoms, `dT` 0.005) and from eight sets of random displacements, `fire` needed 98 to 126 force evaluations to reach a largest force of 0.001, and `minimize` needed 319 to 378. With a loose tolerance the two are similar. The search treats all masses as 1, and velocities and temperatures have no physical meaning while it runs. It cannot be combined with a barostat, reactions, `convertTo` or a magnetic field.

<a id="metals"></a>

## 金属 / Metals

`suttonChen` 是 Finnis–Sinclair 型多体势。每个原子的吸引能取决于周围电子密度的平方根，因此能给出对势无法描述的弹性常数 $C_{12}\ne C_{44}$ 和较低的空位能。

`suttonChen` is a many-body potential of the Finnis–Sinclair type. The attraction of an atom follows from the square root of the electron density around it. This gives elastic constants with $C_{12}\ne C_{44}$ and low vacancy energies, which pair potentials cannot describe.

```math
E=\sum_i\left[\frac12\sum_{j\ne i}S(r_{ij})\,\epsilon\left(\frac a{r_{ij}}\right)^n-c\,\epsilon\sqrt{\rho_i}\right],\qquad
\rho_i=\sum_{j\ne i}S(r_{ij})\left(\frac a{r_{ij}}\right)^m .
```

$S$ 为[平滑截断](THEORY.md#switching)函数，`switchOn` 与 `switchOff` 必填。它同时作用于排斥项和密度，力是能量的精确梯度。合金写 `A-B: {}`，即按 [Rafii-Tabar 与 Sutton（1991）](https://doi.org/10.1080/09500839108205994)混合：$\epsilon$ 与 $a$ 取几何平均，$n$ 与 $m$ 取算术平均。

$S$ is the [smooth cutoff](THEORY.md#switching) function, and `switchOn` and `switchOff` are required. It acts on the repulsion and on the density, so the force is the exact gradient of the energy. For an alloy, `A-B: {}` mixes the parameters as in [Rafii-Tabar and Sutton (1991)](https://doi.org/10.1080/09500839108205994), with geometric means for $\epsilon$ and $a$ and arithmetic means for $n$ and $m$.

| 金属 / Metal | $\epsilon$ (eV) | $a$ (Å) | $n$ | $m$ | $c$ |
| --- | --- | --- | --- | --- | --- |
| Ni | 0.015707 | 3.52 | 9 | 6 | 39.432 |
| Cu | 0.012382 | 3.61 | 9 | 6 | 39.432 |
| Rh | 0.0049371 | 3.80 | 12 | 6 | 144.41 |
| Ag | 0.0025415 | 4.09 | 12 | 6 | 144.41 |
| Pt | 0.019833 | 3.92 | 10 | 8 | 34.408 |
| Au | 0.012793 | 4.08 | 10 | 8 | 34.408 |

参数取自 [Çağin 等（1997）](https://arxiv.org/abs/cond-mat/9709114)的表 1。示例使用 eV、Å 和 ps，质量单位为 9648.533 u，300 K 对应 $T_*=0.025852$。`copper.yml` 与 `copper-nickel.yml` 的截断窗口为 $2.1a$ 到 $2.4a$，此时铜的结合能约低 0.9%。`copper-melting.yml` 的窗口较短，为 $1.7a$ 到 $1.94a$，约低 1.9%。比较能量时请保持窗口一致。该模型按 0 K 数据拟合，会高估热膨胀，也没有角度项。

The parameters are those of table 1 in [Çağin et al. (1997)](https://arxiv.org/abs/cond-mat/9709114). The examples use eV, Å and ps with masses in units of 9648.533 u, and 300 K corresponds to $T_*=0.025852$. `copper.yml` and `copper-nickel.yml` use a window from $2.1a$ to $2.4a$, which lowers the cohesive energy of copper by about 0.9%. `copper-melting.yml` has a shorter one from $1.7a$ to $1.94a$, which lowers it by about 1.9%. Keep one window when comparing energies. The model was fitted to data at 0 K, overestimates the thermal expansion and has no angular terms.

## 检查方法 / How to check

`check-forces` 对这四组设置都适用。它用自己的双精度 Ewald 求和与金属能量作参考，不使用引擎的求力代码。

`check-forces` covers all four groups. Its references are an Ewald sum and a metal energy of its own in double precision, without the force code of the engines.

```sh
./particle-dance check-forces tools/examples/molten-salt.yml --backend gpu --steps 200 --strict
./particle-dance check-forces tools/examples/metals/copper-nickel.yml --backend cpu --steps 200 --strict
./particle-dance run tools/examples/molten-salt.yml --steps 2000 --set simulation.neighborSkin=0.3
```

测试还对照了下列已知结果。

The tests also compare with these known results.

- NaCl、CsCl、ZnS 与平面棋盘格的 Madelung 常数，能量误差在 2e-6 以内。 / Madelung constants of NaCl, CsCl, ZnS and a planar checkerboard, energies within 2e-6.
- 剑桥团簇数据库中 3、4、6、13 个原子的 Sutton–Chen 团簇能量，相对误差在 5e-7 以内。 / Energies of Sutton–Chen clusters of 3, 4, 6 and 13 atoms in the Cambridge Cluster Database, within 5e-7.
- 质量为 1 和 5 的混合物中两种粒子的温度，以及动能的正则方差。 / Equal temperatures of both species in a mixture of masses 1 and 5, and the canonical variance of the kinetic energy.
- 理想气体在恒压下的精确平均体积。 / The exact mean volume of an ideal gas at constant pressure.

源码 / Sources：[neighbor_list.rs](../crates/hive-core/src/cpu_sim/neighbor_list.rs) · [list_forces.wgsl](../crates/hive-gpu/src/shaders/list_forces.wgsl) · [electrostatics](../crates/hive-core/src/electrostatics/mod.rs) · [kspace.wgsl](../crates/hive-gpu/src/shaders/kspace.wgsl) · [dynamics.rs](../crates/hive-core/src/dynamics.rs) · [fire.rs](../crates/hive-core/src/fire.rs) · [metal.rs](../crates/hive-core/src/potentials/metal.rs)
