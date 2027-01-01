# 切换模拟引擎 / Switching dynamics engines

[English](#english) · [中文指南](USER-GUIDE.zh-CN.md) · [示例 YAML](../tools/examples/engine-switch.yml)

## 中文

正常打开工作室时，**Particle/Dance · wgpu 永远是第一个选项，也是默认引擎**。选择只对本次会话生效。工作台标签栏下方有「引擎」菜单，旁边的「…」打开详细设置。可以先按空格暂停，切换后按 `.` 检查单步结果，再按空格继续。回放时请先回到实时模式。

| 选项 | 适用场景 | 工作室启动参数 |
| --- | --- | --- |
| Particle/Dance · wgpu | 原生 wgpu 计算，默认选择 | `--engine native` |
| Particle/Dance · CUDA | 自研 CUDA 求力与积分，实时或暂停时按 F8 切换 | `--engine cuda` |
| CPU · 自动选择 | 按当前帧的实际占用率选择常规或稀疏网格 | `--engine cpu-auto` |
| CPU · 常规网格 | Rayon 并行计算，用相邻网格寻找粒子对 | `--engine cpu` |
| CPU · 稀疏网格 | 只索引有粒子的网格，适合稀疏体系 | `--engine cpu-sparse` |
| CPU · 逐对计算 | 小体系核对，工作室最多 4,096 个粒子 | `--engine cpu-direct` |
| CPU · 双精度 | 定体积径向相互作用、金属和静电，原生双精度积分 | `--engine cpu-f64` |
| CPU · 四阶 NVE | 周期性定能量模拟，每步三次力计算 | `--engine cpu-yoshida4` |
| OpenMM | 默认用 Reference，可显式使用 CUDA | `--engine openmm` |
| LAMMPS | 默认用 CPU，可通过 Kokkos 指定 CUDA | `--engine lammps` |

**自研 CUDA**　按 **F8** 切换两个内置 GPU 后端。无需重载预设。首次启用时工作室在后台加载驱动，确认接收当前帧后才切换。按住 F8 不会连续切换。默认选择 CUDA 设备 0。[显卡要求、外部加速与复测](CUDA.md) · [RTX 2080 实测图](RTX2080-Comparison.zh-CN.html)

**CPU 精度**　需要保留低位时，载入 [216 粒子示例](../tools/examples/cpu-f64.yml)，选择「CPU · 双精度」。工作室绘图及跨引擎交接使用单精度帧，求解器在本次运行中保留双精度状态。做长时间定量比较时，建议从同一种子独立启动，使用命令行的 `--checkpoint` 续算和 `--out-f64` 导出。平滑的周期性定体积体系若关闭温控和去漂移，还可以选择「CPU · 四阶 NVE」。[误差、成本与限制](CPU-PRECISION.md)

**CPU 自动选择**　切换到该模式或重建求解器时，程序按当前模拟盒和粒子位置统计网格占用率。网格不超过 64 格或占用至少一半时，优先用常规网格。其余情况下，网格总数至少是粒子数的四倍或占用不超过八分之一时，优先用稀疏网格。

对其他分布，若粒子数不超过 4,096，程序会按常规、稀疏、稀疏、常规的顺序各取同一帧的副本试算一步。稀疏耗时总和低于常规的 95% 时选用稀疏。更大体系的占用率低于四分之一时选用稀疏。试算不会消耗模拟步数。引擎栏会显示选择结果。由于逐对计算的远程相互作用可能不同，自动模式只在两种网格间选择。

**第一次尝试外部引擎**

已按[显卡设置](CUDA.md)准备两个外部环境时，双击 Windows 发行包里的 `Try-GPU-Engines.cmd`。它会打开一个独立的 216 粒子示例窗口，初始引擎仍是 wgpu。OpenMM 使用所选 Windows Python。LAMMPS 使用 WSL 里的独立环境，无需 Windows 版 MPI。

![工作室的引擎选择界面。Particle/Dance 的 wgpu 与 CUDA 位于第一行，最后一排内置选项为 CPU 双精度和四阶 NVE。](assets/engines-zh.png)

**Windows 上的 LAMMPS**　[PyPI 预编译包](https://pypi.org/project/lammps/2025.7.22.4.0/)需要 [Microsoft MPI 运行库](https://www.microsoft.com/en-us/download/details.aspx?id=105289)中的 `msmpi.dll`。如果缺少运行库，请从微软下载并运行 `msmpisetup.exe`，然后重新执行可选安装脚本完成核验。此运行库由用户自行安装。OpenMM 和内置引擎可以独立使用。Linux 和 macOS 的对应预编译包使用 MPICH，可通过 `pip install "lammps[mpi]"` 一并安装。

Windows 用户可先把 ZIP 完整解压到有写入权限的文件夹。`Studio-zh.cmd` 用中文打开原生引擎。`Try-Engines.cmd` 直接打开对比示例及引擎设置，仍从 Particle/Dance 开始。若本机安装了 64 位 Python 3.12，可自选运行 `Install-Engines.cmd`，从 PyPI 下载固定版本的 NumPy、OpenMM 和 LAMMPS 到程序旁的 `.engine-env`。两个启动脚本都会使用该环境，普通的 `particle-dance.exe` 也可通过「选择 Python」指向其中的 `Scripts\python.exe`。无需为内置引擎运行安装脚本。

1. 在可信的本地 Python 环境中安装所需软件包。若已有对应环境，可直接进入下一步。[安装命令](#setup)
2. 点击「引擎」旁的「…」，选取该环境中的 Python 解释器。也可在启动前把环境变量 `PARTICLE_DANCE_PYTHON` 设为解释器的绝对路径。常规启动不会导入外部引擎。
3. 若当前模型不兼容，可点击「载入 LJ 示例 · 216 个粒子」。**载入示例会替换当前模拟和历史记录。** 如需保留数据，请先导出。尚有 YAML 修改或正在录制时，载入按钮会禁用。
4. 选择 OpenMM 或 LAMMPS。核对第一帧期间可以取消。切换成功后菜单显示实际引擎，详细设置中可看到提供程序与版本。之后可直接从菜单换回 Particle/Dance。

**Linux 与 macOS**　如果系统找不到指定版本的 MPICH 动态库，工作室会在你选的 Python 环境的 `lib` 目录中查找它。无需修改系统库路径。Linux 上的 LAMMPS 进程只使用一个 MPI 进程，默认将 [UCX 通信方式](https://openucx.readthedocs.io/en/master/faq.html)限制为 `self,sm,tcp`，保留已有的 `UCX_TLS` 设置。

**兼容范围与实验记录**

- 工作室始终需要支持 wgpu 的图形设备。CPU 和外部引擎会根据上一批耗时调低每帧步数上限，以便响应操作。积分步长 `dT` 保持不变。
- 普通网格和稀疏网格共用力场及积分器，访问相同的邻近单元。逐对搜索会检查远处粒子，未明确截断的势可能改变受力和能量。启用 `neighborSkin` 时，搜索方法用来构建可复用的邻居表。
- 两个外部引擎支持 1 至 8,192 个粒子、二维或三维周期性定容 NVE、速度 Verlet 和多物种。每对物种需给出带 `shiftedForceCutoff` 的 Lennard-Jones 势或 WCA 势。截断半径须不大于 `minGridSize` 且小于最短有效盒边的一半。二维帧应在 z = 0 平面。导入帧的粒子 ID 必须唯一，质量必须与物种一致。
- 外部引擎不接收其他势、外场、反应、退火、静电、控温控压、去漂移、补偿漂移或磁场旋转。编辑物理模型、重置、替换帧、生成粒子或使用施力工具会让外部计算返回原生引擎并提示。
- 成功切换会保留粒子身份、位置、速度、未折回位移、步数、时间和时间线。目标引擎拒绝交接时，原模拟不变。外部运行中断时会暂停在最后一个已确认帧，可用原生引擎继续。浮点求和、作用范围和限幅策略可能不同。记录切换步数与引擎版本，定量比较时建议从同一个初始帧分别运行。

**v0.23.0 性能与复测**　小网格可在一个 GPU 工作组中完成分箱。稀疏 CPU 索引按占用位图定位非空网格。外部引擎在传输数值时保留双精度位置、单精度速度和受力，工作室继续核对每帧的力和势能。自动播放时，如果外部引擎单步尚未返回，工作室可先显示上一个完整帧。暂停期间的单步会接收等待中的那一步。显式手动单步和快速引擎的多步批次仍可能等待计算完成。

从终端运行 `particle-dance engine-bench --engine native --side 10 --steps 1000 --batch 4`，然后只改变引擎参数。单次输出为包含交回帧和统计回读的模拟吞吐量。[六引擎实测说明](release-notes/v0.23.0.md)列出了复测命令，完整协议和逐次记录见[原始数据包](https://github.com/FelixJiashengFu/particle-rust-dance/releases/download/v0.23.0/Particle-Dance-v0.23.0-Engine-Data.zip)。

**上一版离线对比图**　双击解压目录下的 `docs/Engine-Comparison.zh-CN.html`，可以按规模和交帧频率查看六种选择的性能、五次实测范围和能量变化。

## English

**Particle/Dance · wgpu is first in the list and starts every normal Studio session.** Find **Engine** below the Workbench tabs. Click **…** for details. To compare engines pause with Space, switch, step with `.`, then press Space to continue. Leave replay before switching. Studio always uses wgpu to draw the scene.

Press **F8** to switch the built-in solvers without a restart. [CUDA and GPU provider setup](CUDA.md#english)

Once both external CUDA environments are ready, run `Try-GPU-Engines.cmd` in the Windows release. It opens a separate 216-particle example on wgpu. OpenMM uses the selected Windows Python. WSL LAMMPS uses its own interpreter and requires no Windows MPI.

![Studio with CPU double precision selected next to the fourth-order NVE solver.](assets/engines-en.png)

Studio has eight built-in options and two optional external engines. The standard choices include wgpu (`native` or `wgpu`), CUDA (`cuda`), CPU Auto (`cpu-auto`), the parallel CPU cell grid (`cpu`), an occupied-cell index (`cpu-sparse`) and a quadratic reference search (`cpu-direct`, up to 4,096 particles in Studio). The two grid searches share a stencil. The all-pairs search also includes distant interactions when no cutoff was defined, so forces and energy can change. With a positive `neighborSkin`, wgpu and CPU searches can build a reusable list. CUDA rebuilds its grid each step. CPU and external runs adapt their batch sizes to keep the interface responsive without changing the integration time step.

**Double precision.** Load the [216-atom example](../tools/examples/cpu-f64.yml) and choose `cpu-f64` for native double-precision dynamics or `cpu-yoshida4` for fourth-order NVE. The latter requires periodic velocity Verlet, a fixed volume, no thermostat and no drift removal. Both retain native doubles between steps. Display and handoff frames remain single precision. For quantitative comparisons start each solver from the same seed and use `--checkpoint` and `--out-f64` in batch runs. [Accuracy, costs and limits](CPU-PRECISION.md#english)

**CPU Auto.** On entry or after rebuilding, the current grid occupancy guides the choice. Tiny grids (up to 64 cells) and grids at least half occupied use the regular grid. Otherwise four or more cells per particle or occupancy up to 1/8 selects the sparse index. For remaining cases above 4,096 particles, sparse wins below 1/4 occupancy. At or below 4,096 particles, the two paths each take two timed steps on fresh copies in ABBA order. Sparse must take less than 95% of the regular grid time. The live clock never advances during calibration. The picker displays the selected index.

**OpenMM and LAMMPS.** Choose the Python interpreter in **…** or set `PARTICLE_DANCE_PYTHON` to its absolute path before launch. Open the compatible 216-particle example if needed. **Loading the example replaces the simulation and timeline.** Export valuable data first. Studio blocks this action during recording or with unapplied YAML edits. Select the engine. You can cancel while Studio checks the first frame. Go back to **Particle/Dance · wgpu** from the same menu at any time.

Both adapters accept 1–8,192 particles in periodic 2D or 3D NVE dynamics with fixed volume and velocity Verlet. Every species pair needs a force-shifted LJ interaction (`shiftedForceCutoff`) or WCA. Each cutoff must fit `minGridSize` and be less than half the shortest active box edge. Imported positions must be in the box, IDs unique and masses consistent with species. Use z = 0 for a plane. External runs exclude other potentials, fields, reactions, annealing, electrostatics, thermostats, barostats, drift removal, compensated drift and magnetic rotation. Changing the physical model, resetting, replacing a frame, spawning or actuating a brush returns external runs to Particle/Dance with a notice.

Switches retain particle identities, positions, full-step velocities, unwrapped displacement, step, time and timeline. An unsuccessful switch keeps the current solver. A worker failure pauses at the last accepted frame, ready to resume on the native engine. Rounding, force limits and interaction ranges can differ. Record the switch step and versions, and use separate runs from one initial frame for quantitative comparisons.

**Performance in v0.23.0.** Small grids can bin particles in one GPU workgroup. The sparse CPU index uses occupancy bits to locate nonempty ranges. The Studio bridge streams float64 positions and float32 velocities and forces, retaining the force and energy checks. If an external single step is slow, automatic playback can show the last committed frame while waiting. A manual step consumes an outstanding step exactly once. Explicit manual steps and fast-provider multi-step batches can still wait for the provider.

Run `particle-dance engine-bench --engine native --side 10 --steps 1000 --batch 4` and vary only the engine to compare completed simulation steps including frame delivery and statistics readback. See the [six-engine study notes](release-notes/v0.23.0.md) for examples and the [data archive](https://github.com/FelixJiashengFu/particle-rust-dance/releases/download/v0.23.0/Particle-Dance-v0.23.0-Engine-Data.zip) for the full protocol and individual trials.

## Setup

The [LAMMPS Python wheel](https://pypi.org/project/lammps/2025.7.22.4.0/) on Windows needs [Microsoft MPI](https://www.microsoft.com/en-us/download/details.aspx?id=105289). Choose the runtime installer `msmpisetup.exe`. If Studio reports a missing runtime, install it and repeat the optional package check. The setup script leaves system-wide runtime installation to you. OpenMM and all built-in engines work independently of MPI. The Linux and macOS wheels use MPICH.

On Windows, extract the entire ZIP to a writable folder. `Try-Engines.cmd` opens the comparison example and engine settings with Particle/Dance active. `Studio-zh.cmd` starts Studio in Chinese. The optional `Install-Engines.cmd` uses 64-bit Python 3.12 to download pinned NumPy, OpenMM and LAMMPS wheels into a dedicated `.engine-env` next to the executable. Both launchers recognize that environment. When starting `particle-dance.exe` directly, choose `.engine-env\Scripts\python.exe` in the engine settings.

The four native engines need no Python packages. The optional engines use a local Python child process only after explicit selection. Install one or both providers with NumPy. LAMMPS needs the EXTRA-PAIR package.

On Linux and macOS, if the loader cannot find the required MPICH library, Studio checks the selected Python environment's `lib` folder. System library paths stay unchanged. The single-rank Linux worker defaults to [UCX transports](https://openucx.readthedocs.io/en/master/faq.html) `self,sm,tcp` and respects an existing `UCX_TLS` setting.

```powershell
# Windows, PowerShell
python -m venv .engine-env
.\.engine-env\Scripts\python.exe -m pip install numpy openmm lammps
$env:PARTICLE_DANCE_PYTHON = (Resolve-Path .\.engine-env\Scripts\python.exe).Path
.\particle-dance.exe gui --lang zh --config tools/examples/engine-switch.yml
```

```sh
# Linux / macOS
python3 -m venv .engine-env
.engine-env/bin/python -m pip install numpy openmm "lammps[mpi]"
export PARTICLE_DANCE_PYTHON="$PWD/.engine-env/bin/python"
./particle-dance gui --config tools/examples/engine-switch.yml --engine openmm
```

For a source checkout the binary is `target/release/particle-hive-rs` (add `.exe` on Windows). The optional Python extra is `.[engines]`. The local interpreter runs in isolated mode, so use an environment with packages installed in its own site-packages.

**Batch runs.** Use `--backend gpu`, `cpu`, `cpu-sparse` or `cpu-direct` for `run`, `bench`, `sweep`, `fluid` and `check-forces`. For supported models, `cpu-f64` and `cpu-yoshida4` also work in `run`, `bench`, `sweep` and `check-forces`. OpenMM and LAMMPS are Studio options. Checkpoints and sweep resumes require the original backend. Keep all-pairs benchmark counts small.

```sh
./particle-dance run tools/examples/engine-switch.yml --backend cpu-sparse --steps 40 --seed 42
./particle-dance check-forces tools/examples/engine-switch.yml --backend cpu-direct --steps 12 --strict
./particle-dance bench --backend cpu-direct --counts 64,216,512 --steps 10
```

**Numerical conventions.** OpenMM uses a [custom pair energy](https://docs.openmm.org/latest/api-python/generated/openmm.openmm.CustomNonbondedForce.html) and [full-step velocity Verlet](https://docs.openmm.org/latest/api-python/generated/openmm.openmm.CustomIntegrator.html) on the Reference platform. LAMMPS uses [force-shifted LJ](https://docs.lammps.org/pair_lj_smooth_linear.html) and gathers records [in atom ID order](https://docs.lammps.org/Python_scatter.html). WCA uses the potential minimum as the cutoff. Reduced values map numerically to nm, ps, dalton and kJ/mol in OpenMM and LJ units in LAMMPS. This mapping does not establish physical units for the original model. The selected worker takes the integration steps. At returned frames Particle/Dance recomputes per-particle energy and virial for display and checks forces and potential energy before accepting the frame. Force and speed limits are checked at those frames and are not enforced on intermediate external steps.

**Testing.** From a source checkout run the following with the optional packages available. The Rust integration test requires a wgpu device and `HIVE_ENGINE_TEST_PYTHON` set to the absolute interpreter path.

```sh
"$PARTICLE_DANCE_PYTHON" crates/hive-app/src/studio/engines/worker_test.py
HIVE_ENGINE_TEST_PYTHON="$PARTICLE_DANCE_PYTHON" cargo test --locked -p hive-app --bin particle-hive-rs studio::engines:: -- --test-threads=1
```
