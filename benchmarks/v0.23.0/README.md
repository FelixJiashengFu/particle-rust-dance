# Particle/Dance v0.23.0 | 同任务六引擎测试

[中文报告](https://github.com/FelixJiashengFu/particle-rust-dance/releases/download/v0.23.0/Particle-Dance-v0.23.0-Engine-Comparison-zh-CN.pdf) · [原始数据与复现脚本](https://github.com/FelixJiashengFu/particle-rust-dance/releases/download/v0.23.0/Particle-Dance-v0.23.0-Engine-Data.zip) · [引擎配置](https://github.com/FelixJiashengFu/particle-rust-dance/blob/v0.23.0/docs/ENGINE-SWITCHING.md)

## 每次启动都保留自研引擎为默认选项

工作室在普通启动时使用 **Particle/Dance · GPU**。左侧的「引擎」菜单可以切换另外五种选择。点击「…」载入 216 粒子示例会替换当前模拟及其历史记录，Windows 也可用 `Try-Engines.cmd` 另开一个示例窗口。

本报告比较工作室的六条计算路径。其中 CPU 常规网格、稀疏网格和逐对计算共用力场与积分器。外部引擎分别使用 OpenMM Reference 和 LAMMPS 的单进程接口。每种路径均提交帧到同一个 wgpu 显示后端，计时截止到统计结果回读完成。命令不创建窗口，不包含绘图，也不使用交互时的动态批量调整。结果适用于这里的集成方式和硬件。

### 最短复现实验

在解压目录执行。Windows 把 `./particle-dance` 换成 `.\particle-dance.exe`。不写 `--coordinates` 可以省略首尾坐标。改用另一引擎时需给输出文件换名。

```sh
./particle-dance engine-bench --engine native --side 10 --seed 42 --warmup 20 --steps 1000 --batch 4 --coordinates --out-json gpu-1000.json
./particle-dance engine-bench --engine cpu-sparse --side 10 --seed 42 --warmup 20 --steps 1000 --batch 4 --coordinates --out-json sparse-1000.json
```

可用引擎为 `native`、`cpu`、`cpu-sparse`、`cpu-direct`、`openmm` 和 `lammps`。外部引擎需用 `--python` 明确指定可信解释器的绝对路径，或设置 `PARTICLE_DANCE_PYTHON`。没有外部包的电脑可以只测四种内置模式。

## 数据与复现

- 双击 `Engine-Comparison.zh-CN.html` 打开离线图表。切换测试规模、交帧频率或指标，选择引擎行可以查看五次运行及首轮能量曲线。表格可直接导出为 CSV。各平台软件包也在 `docs` 目录包含这个文件。
- `runs.csv` 保留各次计时、启动成本、进程内存采样和首尾摘要。
- `summary.csv` 每个设置一行，报告重复运行的中位数、速度四分位数与极值。
- `accuracy.csv` 依据主测试第一次重复的首尾帧，按稳定粒子 ID 对齐后计算坐标和速度差。另以独立的 NumPy 双精度逐对循环重算初末总能量。坐标为未折回周期盒的轨迹坐标。
- `raw/comparison`、`raw/long` 以及 `raw/batch` 包含按进程隔离的 JSON 记录。每个批次记录截至当前步的能量、步数、发出计算并提交帧的耗时及完成回读的总耗时。`.mem.json` 来自外部采样器，记录宿主与子进程工作集之和的采样峰值，含进程启动与输出环节。它不等于独占内存或显存。
- `executables.json` 记录测量二进制的 SHA-256。控制组 [a99cda4](https://github.com/FelixJiashengFu/particle-rust-dance/commit/a99cda41657f785c1d3749dd1441f13f752aace2) 是 v0.22.1 加入同一测试入口后的源码，旧版发行包本身没有此命令。优化组对应 [25fe374](https://github.com/FelixJiashengFu/particle-rust-dance/commit/25fe374d4d9e80df1fd4deb9405f22c79adcd3e5)。报告测量本地优化构建，正式发行包由 GitHub Actions 独立构建。
- `engine-bench` 报告里的 `phase_sha256` 按原始 ID 排序，每个粒子以小端 uint32 ID、3 个 float32 未折回坐标及 3 个 float32 速度计算摘要，仅用于验证该字段集是否一致。能量、受力和时间需要单独核验。

### 完整测试矩阵

从数据包解压目录执行。使用 Python 3.12、psutil 7.2.2 和 NumPy 2.5.5。外部引擎解释器需安装 NumPy、OpenMM 8.6.1、LAMMPS 2025.7.22.4.0 及对应系统的 MPI 运行库。两个二进制可分别从上述提交用 `cargo build --release --locked -p hive-app` 构建。设置 `NEW`、`BASE` 和 `PY` 指向对应程序和外部引擎解释器。

```sh
python run.py --exe "$NEW" --before "$BASE" --python "$PY" --out results/comparison --steps 1000 --warmup 20 --sides 6 10 16 --batches 4 --threads 8 --repeats 5 --seed 42
python run.py --exe "$NEW" --python "$PY" --out results/batch --steps 256 --warmup 16 --sides 10 --batches 1 4 16 64 --threads 8 --repeats 5 --seed 42 --no-coordinates
python run.py --exe "$NEW" --python "$PY" --out results/long --steps 1000 --warmup 20 --sides 6 10 16 --batches 250 --threads 8 --repeats 5 --seed 42
python summarize.py results --out recomputed
```

如只想复算已附数据，执行 `python summarize.py raw --out checked`。脚本要求目标目录尚不存在。它检查矩阵、起点摘要、时钟、实际步数和常规网格与稀疏网格的终态。用 `--engines native cpu cpu-sparse cpu-direct` 可运行内置引擎子集，子集无需 `--python`。汇总脚本针对完整协议，子集可直接查看每次生成的 JSON。

### 补充诊断

`raw/kernels` 中的 `bench` 记录仅适用于内置计算后端。单次进程先预热 8 步再从同一状态重复 5 次。三组分别为默认的 2,048 粒子二维 Morse、8,000 粒子稀疏 LJ 以及 100,000 粒子二维 Morse。稀疏示例的盒长为 150。这些模型与主测试分开解读。运行下列命令复测，将 `SOURCE` 指向仓库或解压目录。

```sh
python kernel.py --exe "$NEW" --before "$BASE" --source "$SOURCE" --out results/kernels
"$PY" -I worker_io.py --worker "$SOURCE/crates/hive-app/src/studio/engines/worker.py"
```

`worker_io.py` 只在可信源码目录上使用。它按相同粒子数另外生成规则晶格和去除均值的正态速度，取每 4 步一帧。28 帧中去掉头 4 帧，统计余下单帧编码时间及长度的中位数。旧版记录 JSON 转码，新版为内存流写入，不含实际管道和 GPU 传输。报告引用的旧实现来自 v0.22.1，优化后的写入器来自提交 `8448717`。

`diagnostics.json` 另含两组同版本的局部诊断。GPU 测试用 4 轮交错的通用和小网格路径，每轮预热 40 步再计时 600 步，核对完整状态。事件循环测试对比同步单步与后台等待，每组从相同初态预热 4 步，随后推进 24 步。若尚未完成，调用方间隔 8 毫秒再查。每种方式两轮，记录实际用时与调用方忙碌时间。复测命令在源码根目录执行。

```sh
cargo test --release --locked -p hive-gpu --lib measure_compact_grid -- --ignored --nocapture --test-threads=1
HIVE_ENGINE_TEST_PYTHON="$PY" cargo test --release --locked -p hive-app --bin particle-hive-rs measure_external_ui_wait -- --ignored --nocapture --test-threads=1
```

### 解读范围

使用同一个三维周期性、定容 NVE 体系。粒子质量、σ、ε 都为 1，截断半径为 2.5，力平移截断，速度 Verlet 步长 0.002。每边粒子数为 6、10 或 16，盒长为 7.6 乘以该数再除以 6。只改变每边粒子数时密度不变。比较相同粒子数时，所有重复沿用同一个种子和初始状态。重复反映计时波动，不是独立的物理样本。

软件传入的相互作用和单位映射见[实现说明](https://github.com/FelixJiashengFu/particle-rust-dance/blob/v0.23.0/docs/ENGINE-SWITCHING.md)。OpenMM 采用 [CustomNonbondedForce](https://docs.openmm.org/latest/api-python/generated/openmm.openmm.CustomNonbondedForce.html) 和 [CustomIntegrator](https://docs.openmm.org/latest/api-python/generated/openmm.openmm.CustomIntegrator.html)。LAMMPS 采用 [lj/smooth/linear](https://docs.lammps.org/pair_lj_smooth_linear.html) 与 [fix nve](https://docs.lammps.org/fix_nve.html)。不变模型的后续批次按 [run](https://docs.lammps.org/run.html) 的连续运行规则复用准备状态。

## English

The Chinese report includes both short and long batches, resource use, startup costs, numerical checks and limitations. `run.py` rotates workloads and alternates the order of the paired executables. Each run launches a fresh process. The same six paths are timed through Studio's live engine layer with a common blocking statistics readback. Device setup, engine activation, warmup, file output and drawing are excluded from timed throughput. Read `runs.csv` for individual trials, `summary.csv` for medians and `accuracy.csv` for the first-trial endpoint checks. Run `python summarize.py raw --out checked` in the extracted data archive to validate and recompute the tables.
