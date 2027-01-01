# Particle/Dance v0.24.0 · RTX 2080 四引擎对比

[中文 PDF](https://github.com/FelixJiashengFu/particle-rust-dance/releases/download/v0.24.0/Particle-Dance-v0.24.0-RTX2080-Comparison-zh-CN.pdf) · [完整数据 ZIP](https://github.com/FelixJiashengFu/particle-rust-dance/releases/download/v0.24.0/Particle-Dance-v0.24.0-RTX2080-Data.zip) · [工作室配置](https://github.com/FelixJiashengFu/particle-rust-dance/blob/v0.24.0/docs/CUDA.md) · [English](#english)

解压数据包，双击 `RTX2080-Comparison.zh-CN.html` 即可离线阅读和导出 CSV。只看结果不需要 Python、CUDA 或 WSL。源码目录还提供报告、压缩包、生成测量的脚本和 `artifacts.json`。下载的 ZIP 内有逐文件 `SHA256SUMS.txt`，请先用发行页的清单核对 ZIP。

## 实测范围

基准使用 [4a99cf79 的求解器源码](https://github.com/FelixJiashengFu/particle-rust-dance/tree/4a99cf79db131d615c06ef5856021932131bd650)，Windows 11、Ryzen 9 9950X3D、GeForce RTX 2080 8 GiB、驱动 621.47。Windows 和 Ubuntu WSL2 看到的唯一 GPU 已按硬件标识比对。数据包不含个人文件路径或显卡唯一标识。

本地优化构建 SHA-256 为 `0a5b4bedfca9be7e384c60c94bcaacdb983e1e9f0db0d2caff769692a51550db`。发行服务另行编译，分发文件应核对发行页上的校验值。

| 图中名称 | 求力与积分 | 主测试精度 |
| --- | --- | --- |
| 内置 wgpu | 默认路径，Vulkan 独立显卡，WGSL | FP32 |
| 内置 CUDA | 自研内核，CUDA Driver API，PTX 目标 compute_75 | 此 LJ 任务为 FP32 |
| OpenMM | 8.6.1，Windows，CUDA 0，自定义力和全步速度 Verlet | mixed，单精度求力，双精度积分 |
| LAMMPS | 30 Sep 2026 Update 2，WSL2，Kokkos 5.2.1 CUDA 0 | mixed，位置和速度为单精度，力和能量累加为双精度 |

四条路径均把每批完成的状态交回同一工作室，执行统计读回，计入相关同步。包含外部进程通信、WSL 边界开销、主机侧逐帧受力与势能复核以及维里计算。工作室 CPU 不会替外部引擎再推进一次。没有窗口渲染。切换激活、预热和进程总耗时分列。不同后端的同一批量可直接比较端到端模拟吞吐量。结果无法单独衡量纯内核速度或屏幕帧率。

## 同一个任务如何定义

以 [engine-switch.yml](https://github.com/FelixJiashengFu/particle-rust-dance/blob/v0.24.0/tools/examples/engine-switch.yml) 为基准。三维周期性立方盒，单组分 NVE，质量、σ、ε 为 1，力平移截断 2.5，固定步长 0.002。采用约化单位，初始晶格和温度参数 0.7。边长为 `7.6 × side / 6`，粒子数为 `side³`。力和速度保护上限分别为 100000 和 100。所有计算路径均保留全步速度。

- 同一规模和种子使用唯一的初始相空间。程序按编号升序序列化小端 uint32 编号、3 个 float32 未折返坐标和 3 个 float32 速度分量，计算 SHA-256。每种条件第一轮及全部长轨迹附坐标，资源测量除外。
- 主测试均为种子 42，预热 20 步后计时 1,000 步。每 4、250 或 1,000 步交帧。1,000 粒子额外测每 1、16 或 64 步交帧。最后不足一批时只推进余下步数。
- 各后端依次执行。每轮打乱条件，四个后端按 Williams 平衡顺序轮换，8 轮覆盖两次完整循环。没有删慢值。用每轮计时步数除以该轮批次实耗之和，再报告中位数。P95 用经验分布逆函数，Q1、Q3 用线性插值。按同轮配对重采样 20,000 次，种子 208042。置信区间只反映这些重复的计时波动。
- `peak_drift_pct` 是每个已采样批次相对第 0 步的 |ΔE| / |E₀| 峰值乘 100。逐批统计来自工作室同步读回。终点总能量另按每粒子贡献累加。外部端逐粒子势能由工作室复算，批次总势能使用外部返回值。
- 工作室交换坐标用 float64，力与速度用 float32。统一交接帧采用工作室精度。两种外部双精度对照仍受这一输出精度限制。不同的运算顺序可使后续轨迹分离。
- 外部 CPU 对照为 OpenMM Reference 与同一份 Linux LAMMPS 库的普通样式，单进程，不启用 Kokkos。CPU 自动选择单独做功能测试，不属于四条 GPU 路径。

| 目录 | 次数 | 设计 |
| --- | ---: | --- |
| `raw/main` | 480 | 15 条件 × 4 后端 × 8 轮 |
| `raw/memory` | 32 | 1,000 和 4,096 粒子，每次计时 4,000 步，4 轮 |
| `raw/long` | 36 | 216、1,000、4,096 粒子，种子 42、137、9001，每条从第 0 步推进 50,000 步，每 100 步采样 |
| `raw/control` | 48 | 3 种规模 × 2 个外部引擎 × CPU 和 CUDA 双精度 × 4 轮 |
| `raw/reference` | 1 | 8,000 粒子 OpenMM Reference 数值参照 |
| 合计 | 597 | 2,457,000 个计时步，预热另计 |

## 如何查原始证据

- `runs.csv` 对应 597 个新进程。`summary.csv` 包含 93 组中位数、四分位数、最小值、最大值。`comparisons.csv` 为 75 个配对比较。`resources.csv` 为 8 个整卡采样汇总。子目录 `plan.json` 记录顺序和实测程序指纹。每个试验的 JSON 保存全部批次，配套 `.measurement.json` 保存进程总耗时、整卡起止读数和试验文件校验值。进程总耗时包括写文件。
- `accuracy.csv` 按第一轮终态对照 OpenMM Reference，用双精度最小镜像独立遍历所有唯一粒子对复算能量。`rms_pos` 与 `rms_vel` 是三维向量差的均方根。`long.csv` 用终帧和每条轨迹末 80% 的批次。`rdf.csv` 每条轨迹保留 70 个终帧径向分布点。球壳宽 0.025，归一化用 N(N−1)/2 乘壳体积再除以总体积。邻居数按距离小于 1.5 计算。
- NVML 读数为整卡全局值，含桌面负载。每轮读取后等待约 48 ms，使用读取前后的中间时间。功率、活跃度与核心频率按计时段选取。显存增量和峰温采用进程监测区间。采样计时与主测试分开。
- `evidence` 包含实际硬件核验、Kokkos Tools 跟踪、内置 PTX 直接复核、外部混合与双精度复核、严格测试差异、预设、特殊模型、跨引擎接力以及往返时间。硬件跟踪在主测试以外执行。`lanes.csv` 和 `submission.csv` 是种子 1789 的独立开发调参结果，使用各表标注的开发构建，未计入 597 次。
- 旧的 CPU 精度测试原样用于 OpenMM CUDA mixed 时，7 项中 2 项力比较未达到小数点后六位。误差约为 1.32 × 10⁻⁶ 和 2.52 × 10⁻⁶。原测试仍在，另设显卡测试，详情见 PDF 和 `evidence/mixed-strict.json`。

### 整卡功率波动的补充分析

主表仍包含全部 480 次记录。观察到整卡读数分层后，另做一次事后敏感性分析，见 `sensitivity.csv`。12 次测量启动前整卡读数超过 100 W，分布在 5 个条件与轮次的组合里。仅在这张补充表中，对每个受影响组合同时排除四个后端的该轮，保留 460 条配对数据。所有 15 种条件的吞吐中位数第一名保持不变。这一阈值仅用于观察结果对分组的敏感程度。读数可能包含前一个任务的余效，无法据此判断其他进程的影响。

`resource-runs.csv` 保存 32 次整卡采样的逐次指标。以功率读取的中间时间为横轴，在计时边界线性插值，边界超出采样范围时使用最近值，按梯形法估算每千步的整卡焦耳数。未扣除空闲功率或其他负载，不可解释为单个引擎的耗电量。

## 复测前准备

普通内置 CUDA 用户不需要下列环境。运行脚本前请自行检查内容，只使用可信的本地运行目录。数据包中没有 Windows 可执行程序、第三方引擎二进制或 Python 环境。

1. 解压 Windows 发行包，用 64 位 Python 3.12 运行 `Install-Engines.cmd --cuda`。本次使用 Python 3.12.10、NumPy 2.5.5 与 OpenMM 8.6.1 的 CUDA 12 插件。内置 CUDA 直接加载 NVIDIA 驱动。WSL LAMMPS 不需要 Windows 版 MPI。
2. 在 Ubuntu WSL2 中用 `nvidia-smi` 验证设备。需 Git、CMake、Make、CUDA Toolkit、兼容 C++20 的主机编译器和可创建 venv 的 Python 3.12。实测 CUDA 12.8.93、GCC 14.4、Ubuntu 26.04。若使用不同的工具链，请把 `CUDA_HOME` 改成实际路径。
3. 在解压后的**数据包根目录**或仓库的 `benchmarks/v0.24.0` 目录，从 Ubuntu 执行。安装程序获取并检查官方 [LAMMPS 源码](https://github.com/lammps/lammps/tree/22e282cb80458039bbbab247e624564556e347b7)，开启 EXTRA-PAIR、KOKKOS、CUDA 和共享库，关闭 MPI 与 OpenMP。默认使用两个编译任务。

```sh
export CUDA_HOME=/usr/local/cuda-12.8
export PD_ARCH=TURING75
bash setup.sh mixed
bash setup.sh double
```

默认构建目录为 `$HOME/.cache/particle-dance/lammps-20260930`，运行目录为 `$HOME/.local/share/particle-dance/lammps-kk-20260930`。它会复用相同文件，遇到内容不一致的已安装文件时停止。自定义目录可指定 `PD_BUILD_DIR`、`PD_RUNTIME_DIR`。使用默认目录时，Windows 中 `--wsl home` 会通过 Ubuntu 启动实际的 Kokkos worker。自定义时传入可信 Linux 绝对路径。保留构建时的 CUDA 运行库。

## 从 Windows 复测

以下 PowerShell 命令在数据包或基准目录运行。把 `$app` 改成解压后的程序目录。脚本要求 RTX 2080、单卡、驱动可读 NVML，GPU 或提供者不符时停止。不要用 `python -O` 禁用断言。使用新的空目录存储结果。

```powershell
$app = 'C:\Particle-Dance-v0.24.0-windows-x86_64'
$py = Join-Path $app '.engine-env\Scripts\python.exe'
$bin = Join-Path $app 'particle-dance.exe'
& $py -B run_suite.py smoke --exe $bin --wsl home --out check --side 6 --batch 4 --steps 1000
foreach ($s in @('main','memory','long','control','reference')) {
    & $py -B -u run_suite.py $s --exe $bin --wsl home --out "retest/$s"
    if ($LASTEXITCODE) {throw "Trial interrupted in $s"}
}
& $py -B summarize.py retest --out new-tables
```

仅重算压缩包内的表格时，使用 `python -B summarize.py raw --out recomputed`，需要 NumPy，推荐本次的 2.5.5，无需 GPU。重算会检查计划、步数、能量、计时、初态、终态及文件摘要。运行各套测试时只复用匹配计划及校验值的完整记录。中断记录会明确报错，检查后再用新目录复测。主测试不并发执行其他基准。

如需复核力与内核，可从新的空目录调用数据包中的 `force_proof.py openmm mixed`、`force_proof.py lammps mixed`、将 `mixed` 改为 `double`，以及 `cuda_smoke.py`。脚本从其所在目录的 `raw/main` 读取已存初态。自定义原始数据可设置 `PD_RAW`。`compare_submission.py --exe <路径> --out <新目录>` 对比内置 CUDA 两种提交方式。`trace_kokkos.cpp` 是非计时的 Kokkos Tools 回调，只记录操作名和设备类别。`evidence/trace-mixed.tsv` 中空间编号 2 对应 CUDA，设备编号为 0。

用工作室实际传输的参数核对单组分和双组分时，在单独的输出目录执行数据包里的 `check_precision.py`，对比第 0、1、15 步。原始双组分输入和按工作室精度舍入后的输入各自保留。运行 `worker_test.py` 的可选 CUDA 测试时设置 `HIVE_TEST_OPENMM_CUDA=1`，其余测试保留默认 Reference 配置。

## English

Unpack the versioned data ZIP before using these scripts. Open `RTX2080-Comparison.zh-CN.html` locally or use `python -B summarize.py raw --out recomputed` with NumPy 2.5.5 to reconstruct the nine CSV tables without a GPU. The Windows commands above reproduce the study on an RTX 2080. The optional Kokkos build uses the official pinned source in Ubuntu WSL2. Set `CUDA_HOME` to a supported toolkit, install a compatible C++20 host compiler and review `setup.sh` first. LAMMPS requires the mixed build for the main run and the double build for precision controls.

All engines start from a common phase state. The measured interval includes integration, frame transfers, Studio force and energy checks for external engines, and a synchronized statistics readback. It excludes rendering, initialization, warm-up and result serialization. The WSL process boundary is included. The 480 counterbalanced runs form the primary comparison. The remaining 117 runs cover resource sampling, three-seed long trajectories, precision and CPU controls. Pilot results are kept separately. Read the tables as machine- and workload-specific observations.

[OpenMM CUDA](https://docs.openmm.org/latest/userguide/library/04_platform_specifics.html) · [LAMMPS precision](https://docs.lammps.org/stable/Build_extras.html) · [Shifted force](https://docs.lammps.org/pair_lj_smooth_linear.html) · [Kokkos](https://docs.lammps.org/Speed_kokkos.html) · [NVML](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html)
