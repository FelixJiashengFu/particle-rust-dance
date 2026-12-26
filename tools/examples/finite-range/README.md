# Finite-range examples / 有限作用范围示例

These variants keep the particle counts, boxes, species, time steps and force limits of the corresponding files in `presets/`. The new models change the trajectory. To reproduce older runs use the original files. All seven are numerical examples in reduced units. They have no new experimental fit.

这些变体保留 `presets/` 中同名原文件的粒子数、盒子、物种、步长及限力。新模型会改变轨迹。复现旧结果时请使用原文件。七个例子均使用约化单位，未重新拟合实验参数。

| ID | Change | 改动 |
| --- | --- | --- |
| 05 | Differentiate the simplified coordination energy, keeping the original start | 对简化配位能求全导数，保留原初态 |
| 09 | Switch Morse for A–C from 5.5 to 7 | A–C 的 Morse 平滑区间为 5.5 至 7 |
| 10 | Switch Morse from 8 to 10 and compensate drift across the large periodic box | 十万粒子 Morse 平滑区间为 8 至 10，启用大盒子位移补偿 |
| 14 | Switch Lennard–Jones from 3.5 to 4.5 | 氩薄膜的 LJ 平滑区间为 3.5 至 4.5 |
| 17 | Switch Morse for Li–Site from 6 to 8 | Li–Site 的 Morse 平滑区间为 6 至 8 |
| 19, 20 | Switch every Morse pair from 2.2 to 3 | 两个薄膜例子中的全部 Morse 项从 2.2 至 3 平滑归零 |

Use **10 for throughput only**. In its dense box, many particles reach the speed limit even after changing the cutoff. For a separate free-dynamics check, try [the 100,000-particle Morse sheet](../morse-sheet-100k.yml). Both use compensated drift, identical pair coefficients, time step and limits. The sheet uses a larger box, a triangular lattice and a lower initial temperature. These are different physical initial conditions.

**10 仅用于吞吐测试**。高密度盒子中有大量粒子达到限速，改变截断方式后仍然如此。需要单独观察自由动力学时，可使用[十万粒子 Morse 薄层](../morse-sheet-100k.yml)。两者都启用位移补偿，使用相同的粒子对参数、步长和限值。薄层使用更大的盒子、三角晶格与较低初温，两者初始物理条件不同。

Except for 05, each file sets `simulation.initialCoreScale: 1.0`. During random initialization the minimum distance of a pair is its largest positive Lennard–Jones, WCA or Mie sigma multiplied by this scale. When none is present, the diameter is the sum of the two configured radii. Periodic faces are included. If a particle cannot be placed in 2,048 trials the run stops before stepping. Use a larger box, a lower scale or a prepared lattice.

除 05 外，所有变体都启用 `simulation.initialCoreScale: 1.0`。随机初始化时，最小间距等于粒子对的 Lennard–Jones、WCA 或 Mie 势中最大的正 σ 乘以该系数。若没有上述 σ，则用两个配置半径之和作为直径。检查包含周期边界另一侧的粒子。单个粒子尝试 2048 次后仍无法放置，程序会在积分前报错。可增大盒子、降低系数或改用预先构建的晶格。

Run from the source tree or extracted archive. / 从源码根目录或解压目录运行。

```sh
./particle-dance check-forces tools/examples/finite-range/17_dynamic_ion_traps.yml \
  --backend cpu --steps 20 --seed 42 --sample 8 --strict --out-json trap-check.json
./particle-dance run tools/examples/finite-range/17_dynamic_ion_traps.yml \
  --backend gpu --steps 1000 --out-xyz trap.xyz
```

Repeat checks with different seeds, displacements and times. A successful check of one frame does not determine a suitable time step, range, equilibration time or thermostat for a real material. Comparing different windows requires repeating the physical analysis.

请改变种子、差分步长和采样时刻复查。单帧通过无法确定真实材料所需的积分步长、作用范围、平衡时间或控温方法。改变窗口后，应重新核对所研究的物性。
