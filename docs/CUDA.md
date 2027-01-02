# 在 wgpu 与 CUDA 之间切换 / Switching between wgpu and CUDA

[使用指南](USER-GUIDE.zh-CN.md) · [English](#english) · [引擎选单](ENGINE-SWITCHING.md) · [离线比较](RTX2080-Comparison.zh-CN.html)

## 直接切换内置引擎

正常启动时使用 **Particle/Dance · wgpu**。在左侧「引擎」中选 **Particle/Dance · CUDA**，或在实时模拟中按 **F8**。再次按 F8 返回 wgpu。两种方式在播放和暂停时都可用。输入文字、操作弹窗和回放时不会触发快捷键。每次重新打开工作室都从 wgpu 开始。

切换仅改变下一步由谁计算。应用按粒子标识保留坐标、速度、周期穿越位移、当前盒子、步数、模拟时间和时间线。新引擎用自己的计算顺序重算力。不同的浮点舍入会使后续轨迹逐渐分离。切换中途取消或目标初始化失败时，当前模拟会保留。若运行中发生错误，工作室会暂停在已提交的帧上。

内置 CUDA 直接加载 NVIDIA 驱动。发行包带有从本项目 CUDA 源码生成的 PTX，目标为计算能力 7.5 或更高的设备。需要能加载 CUDA 12.9 工具链所生成 PTX 的驱动，默认选 CUDA 设备 0。内置路径无需安装 Python、外部模拟引擎或 CUDA 编译器。macOS 及无兼容 NVIDIA 驱动的机器请使用 wgpu 或 CPU。工作室始终使用 wgpu 绘制场景。

### 复测同一个任务

从发行目录执行。Windows 上把 `./particle-dance` 换成 `.\particle-dance.exe`。每次使用新的输出文件名。

```sh
./particle-dance engine-bench --engine wgpu --side 10 --seed 42 --warmup 20 --steps 1000 --batch 4 --coordinates --out-json wgpu.json
./particle-dance engine-bench --engine cuda --side 10 --seed 42 --warmup 20 --steps 1000 --batch 4 --coordinates --out-json cuda.json
```

`native` 和 `gpu` 仍指 wgpu。此处的 `--engine` 适用于 `gui` 和 `engine-bench`。`run`、`sweep` 与 `bench` 的原有 `--backend` 语义不变。只看 `adapter` 无法确认实际计算引擎，需同时看 `provider`。命令包含每批交帧、外部校验和统计回读，不绘图。

## 两种外部 CUDA 后端

外部引擎需要单独配置。准备好后可双击 `Try-GPU-Engines.cmd`，在独立窗口中打开兼容的 216 粒子示例和切换菜单。该入口忽略保存的界面偏好，不覆盖原设置。Windows 发行版的 `Studio-CUDA.cmd` 以中文打开，初始仍为 **wgpu**，在选择外部引擎时才要求使用 CUDA。若没有匹配的 CUDA 平台或 Kokkos 设备实现，应用会报告切换失败。普通 `Studio-zh.cmd` 保留原有 OpenMM Reference 与本地 LAMMPS 配置。

**OpenMM**　在 Windows 命令提示符中，从解压目录运行 `Install-Engines.cmd --cuda`。它使用可信的 64 位 Python 3.12 在本目录的独立环境安装 NumPy、OpenMM 及 CUDA 12 插件和 Windows LAMMPS 包。其他系统可在选定环境中安装 `openmm[cuda12]==8.6.1` 与 `numpy==2.5.5`。只有 Windows 原生 LAMMPS 包需要 Microsoft MPI。OpenMM 不依赖 MPI。

**LAMMPS**　本次使用 Ubuntu WSL2 中的 Kokkos CUDA 版，固定使用单 GPU、一个进程，以及 `lj/smooth/linear/kk/device` 和 `nve/kk/device`。普通的 Windows Python 包不包含这条路径。请在 Ubuntu 终端运行 `nvidia-smi`，确认与工作室看到同一张 NVIDIA 显卡。需要 CUDA 工具链、兼容的 GCC、CMake、Make、Git 和支持 venv 的 Python 3.12。构建前请先阅读 [数据包与源码中的安装说明](https://github.com/FelixJiashengFu/particle-rust-dance/releases/download/v0.24.0/Particle-Dance-v0.24.0-RTX2080-Data.zip)。

在解压后的**数据包目录**或源码的 `benchmarks/v0.24.0` 目录中执行以下命令。示例使用 CUDA 12.8 和 RTX 2080。其他设备应按 Kokkos 对应架构设置 `PD_ARCH`。构建只写入指定的构建目录及用户运行目录，下载官方 LAMMPS 源码并检查提交号。请使用独立目录并保留 CUDA 工具链的运行库。

```sh
export CUDA_HOME=/usr/local/cuda-12.8
export PD_ARCH=TURING75
bash setup.sh mixed
# 可选的双精度对照
bash setup.sh double
```

WSL 发行版名称为 `Ubuntu`。默认运行目录为 Linux 用户主目录下的 `.local/share/particle-dance/lammps-kk-20260930`。设置 `PARTICLE_DANCE_LAMMPS_WSL=home` 即可选用它。选择这条路径时，LAMMPS 不依赖 Windows 上的 Python 或 MPI。也可指定只含英文字母、数字、点、下划线、斜线及短横线的可信 Linux 绝对路径。请不要指定他人提供的未审阅运行目录。此目录包含会执行的本地代码。工作室不允许模型文件设置可执行路径。

### Windows 命令提示符示例

```bat
set "PARTICLE_DANCE_PYTHON=%CD%\.engine-env\Scripts\python.exe"
set "PARTICLE_DANCE_OPENMM_PLATFORM=CUDA"
set "PARTICLE_DANCE_OPENMM_PRECISION=mixed"
set "PARTICLE_DANCE_LAMMPS_WSL=home"
set "PARTICLE_DANCE_KOKKOS_MODE=mixed"
particle-dance.exe engine-bench --engine openmm --side 10 --seed 42 --warmup 20 --steps 1000 --batch 4 --coordinates --out-json openmm.json
particle-dance.exe engine-bench --engine lammps --side 10 --seed 42 --warmup 20 --steps 1000 --batch 4 --coordinates --out-json lammps.json
```

在菜单「…」里可载入相同的 216 粒子 LJ 示例。**载入示例将替换当前模拟和历史记录**，只切换引擎则保留进度。外部模型限制见[配置说明](ENGINE-SWITCHING.md)。从单一起点分别运行才适合做定量比较。

## English

Studio starts on **Particle/Dance · wgpu** every time. Select **Particle/Dance · CUDA** under **Engine**, or press **F8** to switch either way during playback or while paused in live mode. Leave replay and close popups before using the shortcut. The receiving solver uses the last committed state. Initialization is transactional. A failed request leaves the previous solver available. Positions, velocities, identities, the clock, unwrapped displacement, box, thermostat and history continue across a switch. Floating-point trajectories can diverge after handover.

The built-in CUDA solver loads the NVIDIA driver only upon selection. The embedded CUDA 12.9 PTX targets compute capability 7.5 and above. No Python or CUDA toolkit is needed for built-in integration. It evaluates the pair forces, grids, integration and thermostat on the NVIDIA device. It rebuilds cell ranges even if a saved neighbor skin was set. The FIRE controller and scheduled reaction or volume decisions use shared host routines. For all engines wgpu presents the frame. The benchmark model has no thermostat, reactions or barostat. For a small fixed Verlet system with larger batches, Studio can replay a CUDA graph of up to 16 integration steps at a time. Set `PARTICLE_DANCE_CUDA_GRAPHS=0` to use individual launches.

For CUDA in the two **optional** providers, follow the commands above. Once prepared, `Try-GPU-Engines.cmd` opens the compatible example on wgpu in a separate window with the picker open. With the Windows launch script `Studio-CUDA.cmd`, Studio still starts on wgpu. Selecting OpenMM requests CUDA from the chosen Python environment. Selecting LAMMPS launches the opt-in Kokkos worker in Ubuntu WSL2. That path uses the official LAMMPS pair and integration device styles and requires the separate Linux setup. Check `provider` for the actual calculation device. Use `PARTICLE_DANCE_OPENMM_PRECISION` and `PARTICLE_DANCE_KOKKOS_MODE` to select a prepared precision. The default GPU comparison uses mixed precision. For a direct Linux installation, run the matching shared library and Python module in the selected interpreter and set `PARTICLE_DANCE_KOKKOS_CUDA=mixed` without the WSL variable.

The CUDA source files live in `crates/hive-app/src/studio/engines/cuda/`. Regenerate the embedded kernels with `python .github/scripts/compile-studio-cuda.py` using NVRTC 12.9 (`nvidia-cuda-nvrtc-cu12==12.9.86`). The `--verify` option checks the source, flag parity, kernel symbols, and uncompressed PTX digests without using a GPU; CI runs `--check` on Linux pull requests to compile all 7 `.cuh` headers with NVRTC 12.9 (CPU-only) and assert exact PTX parity against `studio.ptx.gz` and `studio.sha256`. GPU-free CUDA tests (missing-driver fallback, setup validation, team selection, PTX decompression, and struct layout checks) run by default in `cargo test --locked -p hive-app`. Hardware-dependent CUDA tests are marked `#[ignore]` and can be run on an NVIDIA GPU with `cargo test --locked -p hive-app studio::engines::cuda::tests:: -- --ignored` (set `HIVE_ENGINE_TEST_PYTHON` and prepare the OpenMM/LAMMPS providers before running the four-way handover test).

[OpenMM CUDA platform](https://docs.openmm.org/latest/userguide/library/04_platform_specifics.html) · [LAMMPS Kokkos](https://docs.lammps.org/Speed_kokkos.html) · [Force shift](https://docs.lammps.org/pair_lj_smooth_linear.html) · [NVE](https://docs.lammps.org/fix_nve.html) · [NVIDIA PTX compilation](https://docs.nvidia.com/cuda/nvrtc/index.html)
