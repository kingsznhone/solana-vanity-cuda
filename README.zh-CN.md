# Solana Vanity CUDA

[English](README.md) | **中文**

基于 CUDA 加速的 Solana 靓号地址搜索器，采用高度激进优化的 Ed25519 GPU 搜索流水线。本项目用于暴力生成标准 Solana Ed25519 密钥对（`32字节 seed -> SHA-512 -> clamp 标量 -> 公钥`），直到其 Base58 地址匹配一个或多个固定前缀。输出的 64 字节 `[seed || pubkey]` 私钥 **100% 兼容 Phantom、Solflare、`solana-keygen` 等标准钱包**。

v1.0.0 搜索引擎面向极致 GPU 吞吐进行了全面重构：
- **8×32-bit PTX 硬件进位链域运算**（`mad.lo.cc.u32` / `madc.hi.cc.u32` + $2^{256} \equiv 38 \pmod{2^{255}-19}$ 约简），取代 10-limb CPU `ref10` 实现。
- **3 阶段零溢出 CUDA 流水线**（SHA-512 → Ed25519 有符号窗口标量乘 → Montgomery 批量求逆与 64-bit 前缀过滤），单翻译单元内联编译，热路径寄存器零溢出。
- **Montgomery 批量求逆**（默认每批 128 个候选共享 1 次模逆），同时热路径跳过 `x` 坐标恢复与最后一步 `p1p1_to_p3`（省 4 次域乘），仅在极少数命中候选上做完整验签编码。
- **GPU 端直建有符号宽窗口预计算表**（支持 `W ∈ {11..18, 20, 21, 23}`），采用无分支混合点加、把 clamping 常量 $2^{254}B$ 直接烘焙进顶窗口表，并内置**启动自动选窗（约 0.7 秒）**，换任意显卡都能自动测出当前卡最快窗口。
- **SHA-512 前缀状态复用**（循环外预计算前 3 轮与常量填充）+ **64-bit 前导范围粗筛**（零漏报），大幅削减无效比较开销。

这种优化策略具有明确的专用性。**不支持后缀搜索。** 当前只支持固定的 Base58 前缀搜索。

> ⚠️ **安全提示：** 搜索算法基于启动时随机盐做种子递增，并采用非恒定时间的靓号搜索优化，而非为每个候选单独调用 CSPRNG。生成的密钥对为标准 RFC 8032 Ed25519 Solana 密钥对，但仍属于实验性结果，使用前请自行独立验证。**请自行承担使用风险。**

## 已测试性能

在 **NVIDIA GeForce RTX 3070 Ti Laptop GPU（`sm_86`）**、默认 `r128*b512` 构建下同机实测对比：

- **v1.0.0**：持续吞吐约 **130 MH/s**（单轮 **~133 MH/s**，自动选窗峰值 **~141 MH/s**，`W=21`、`Batch=128`，GPU 端建表仅需 **60–95 ms**）
- **v0.1.0 基线**（同显卡）：约 **21.6 MH/s**（CPU 建表 + 上传约 852 ms）
- **综合提升**：吞吐 **~6.0x**，启动建表快 **~9x**

*(v0.1.0 在 RTX 5090 上此前实测约 220 MH/s；v1.0.0 启动时会自动对比驻留 L2 与宽窗口候选档位，为每张显卡自动锁定最快窗口。)* 实际性能仍会受显卡型号、CUDA Toolkit、驱动、频率与功耗墙、编译参数及可见 GPU 数量影响。

默认编译配置 `r128*b512`（`VANITY_MAX_REGISTER_COUNT=128`、`VANITY_THREADS_PER_BLOCK=512`）在 3 个核心内核上均可实现零寄存器溢出，适用于 Maxwell 到 Blackwell 全系显卡。

## 环境要求

- 安装 NVIDIA 驱动的 Linux 或 Windows 系统
- 支持 CUDA 的 NVIDIA GPU
- CUDA Toolkit，包括 `nvcc`
- CMake 3.22 或更高版本
- 支持 C17/C++17 的主机编译器
- `pkg-config`（Linux）
- OpenSSL 开发文件（Debian/Ubuntu 上通常为 `libssl-dev`，用于 `fixed16_table_tool`）
- `nvidia-smi` 位于 `PATH` 中

在 CMake 3.24 及更高版本中，启动脚本会自动使用本机 CUDA 架构。对于更早版本，脚本会通过 `nvidia-smi` 查询第一块可见 GPU。也可以通过 `CUDA_ARCHITECTURES` 手动覆盖该行为。

## 直接使用 Release 二进制

可以从 [Releases 页面](https://github.com/kingsznhone/solana-vanity-cuda/releases)
下载 Linux 和 Windows 的预编译 universal 二进制。下载对应平台的文件后即可直接运行。
Linux 文件下载后需要先添加可执行权限：

```bash
chmod +x solana-vanity-cuda-linux-x86_64
./solana-vanity-cuda-linux-x86_64 --help
./solana-vanity-cuda-linux-x86_64 --prefix SoL --stop-after 1
```

Windows PowerShell 中可以直接运行 `.exe`：

```powershell
.\solana-vanity-cuda-windows-x86_64.exe --help
.\solana-vanity-cuda-windows-x86_64.exe --prefix SoL --stop-after 1
```

可以重复指定多个 `--prefix`，也可以通过 `--max-iterations COUNT` 限制搜索
次数。Release 二进制不需要安装 `nvcc`、CMake 或 OpenSSL 开发包，但运行时仍然
需要兼容的 NVIDIA 驱动和支持 CUDA 的 GPU。生成的密钥对和结果文件请妥善保管。

## 编译

仓库提供了统一的构建脚本，会自动检测 CUDA 并集中管理构建配置：

```bash
bash ./run build
```

在进入 CMake 配置之前，启动脚本会检查 Linux 发行版、CMake、GCC/G++、
Make、`nvcc`、`pkg-config`、OpenSSL 开发文件，以及用于本机架构检测的 GPU
环境。可以只运行预检而不编译：

```bash
bash ./run doctor
```

Ubuntu 22.04/24.04 通常需要安装以下主机依赖：

```bash
sudo apt update
sudo apt install --no-install-recommends build-essential cmake pkg-config libssl-dev
```

NVIDIA Driver 和 CUDA Toolkit 需要单独安装。如果机器没有可见 GPU，也可以
显式指定目标架构进行交叉编译，例如：

```bash
CUDA_ARCHITECTURES=86 bash ./run build
```

Linux 和 Windows 的发布工作流统一固定使用 CUDA Toolkit 12.9.1，每个平台只
编译一个 universal 二进制。`CUDA_ARCHITECTURES=universal` 会展开为从
`sm_50` 到 `sm_121` 的 CUDA 12.9 标准架构列表。之所以固定使用 CUDA 12.9.x，
是为了保留 Maxwell 支持；CUDA 13.x 不再提供 `sm_50` 目标。

主程序生成于：

```text
build/release/solana-vanity-cuda
```

### 版本控制

程序版本定义在 `CMakeLists.txt` 中，默认版本为 `1.0.0`。查看已编译程序
的版本：

```bash
build/release/solana-vanity-cuda --version
```

可以在编译时通过 `VANITY_VERSION` 覆盖版本号：

```bash
cmake -S . -B build-version \
	-DCMAKE_BUILD_TYPE=Release \
	-DVANITY_VERSION=1.0.0
```

发布版本遵循语义化版本规范。Git tag（例如 `v1.0.0`）应当与程序版本
`1.0.0` 保持一致。在 GitHub 手动发布 Release 时，会自动触发 Linux 与 Windows
构建工作流，并将编译好的双端 universal 二进制自动附加到该 Release 中。

Windows 发布版本会使用静态 OpenSSL 和 MSVC runtime，并在支持的情况下静态
链接 CUDA runtime。运行时仍然需要安装 NVIDIA 驱动，因为 `nvcuda.dll` 由显卡
驱动提供，不能打包进可执行文件。

可以指定 CUDA 编译器、架构、构建目录和并行编译数量：

```bash
CUDACXX=/usr/local/cuda/bin/nvcc \
CUDA_ARCHITECTURES=86 \
BUILD_DIR=build \
BUILD_JOBS=16 \
bash ./run build
```

## 重要编译参数

以下环境变量会传递给 CMake：

| 变量 | 可选值 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `CUDA_ARCHITECTURES` | CUDA 架构、`native` 或 `universal` | `native` | 目标 GPU 架构，例如 RTX 3070 Ti 使用 `86`、RTX 5090 使用 `120`；`universal` 会将所有固定 Toolkit 支持的标准架构编译进一个二进制。 |
| `VANITY_MAX_REGISTER_COUNT` | `auto`、`64`、`80`、`96`、`112` 或 `128` | `128` | CUDA 寄存器上限。`auto` 启用 launch bounds；数值模式使用 `--maxrregcount=N`。 |
| `VANITY_THREADS_PER_BLOCK` | `128`、`256` 或 `512` | `512` | 每个线程块的 CUDA 线程数。 |
| `VANITY_ATTEMPTS_PER_EXECUTION` | 正整数 | `10000` | 每个线程在一次 kernel 启动中处理的候选密钥数量。 |
| `BUILD_TYPE` | CMake 构建类型 | `Release` | 启动脚本使用的构建配置。 |
| `BUILD_DIR` | 目录路径 | `./build` | CMake 构建目录。 |
| `BUILD_JOBS` | 正整数 | 自动检测 CPU 数量 | 并行编译任务数。 |

显式使用推荐的 `r128*b512` 配置：

```bash
VANITY_MAX_REGISTER_COUNT=128 \
VANITY_THREADS_PER_BLOCK=512 \
bash ./run build
```

## 启动搜索

使用 `src/config.h` 中配置的默认前缀启动搜索：

```bash
bash ./run start
```

搜索一个或多个自定义 Base58 前缀：

```bash
bash ./run start --prefix SoL --prefix CUDA
```

### 命令行参数

| 参数 | 取值 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--prefix PREFIX` | 有效 Base58 字符串（1–44 字符） | `src/config.h`（`"AAAA"`） | 搜索固定的 Base58 前缀。可以重复指定，最多支持 16 个前缀。 |
| `--stop-after COUNT` | 正整数 | `1` | 找到指定数量的匹配密钥后停止。 |
| `--max-iterations COUNT` | 正整数 | `100000` | 达到指定搜索迭代次数后停止。 |
| `--window-bits W` | `11`–`18`、`20`、`21`、`23` | 自动选窗 | 显式指定有符号预计算表的窗口位数，跳过启动自动测速（优先级高于 `VANITY_WINDOW_BITS`）。 |
| `--no-auto-tune` | 开关 | 关闭（默认开启自动选窗） | 跳过启动时约 0.7 秒的 GPU 实测选窗，改为按显存/L2 启发式直接建表启动。 |
| `--version`、`-V` | 开关 | 不适用 | 输出程序版本并退出。 |
| `--help`、`-h` | 开关 | 不适用 | 输出命令行帮助并退出。 |

### 运行期环境变量

| 环境变量 | 取值 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `VANITY_WINDOW_BITS` | `11`–`18`、`20`、`21`、`23` | 未设置（自动选窗） | 等价于 `--window-bits`（优先级低于命令行参数）。 |
| `VANITY_BATCH_SIZE` | `1`–`256` | `128` | Montgomery 批量求逆每批候选数；显存紧张时会自动减半以不超过剩余显存的 25%。 |
| `VANITY_RESULT_DIR` | 目录路径 | `./result` | 命中密钥 CSV 文件的输出目录。 |
| `CUDA_VISIBLE_DEVICES` | GPU 编号列表（如 `0`、`0,1`） | 全部可见 GPU（最多 8 张） | CUDA 标准多卡选择环境变量。 |

每个前缀必须非空，只能包含有效的 Base58 字符，长度不能超过 44 个字符。如果至少指定一个 `--prefix`，本次运行会使用命令行前缀替代 `src/config.h` 中的默认前缀列表。

示例：

```bash
# 启动自动选出当前卡最快窗口，找到一个匹配密钥后退出。
bash ./run start --prefix SoL --stop-after 1

# 搜索两个前缀，最多执行 500 次迭代。
bash ./run start --prefix GPU --prefix CUDA --max-iterations 500

# 已知最优窗口，跳过启动测速直接开跑。
bash ./run start --prefix SoL --window-bits 21 --stop-after 1
```

按下 `Ctrl+C` 可以安全停止搜索并释放 GPU 资源。

## 结果文件

每次运行都会在当前工作目录下的 `result/` 目录中创建带时间戳的 CSV 文件：

```text
result/YYYY-MM-DDTHH-MM-SS.mmmZ.csv
```

搜索开始时会通过 `RESULT_FILE,path=...` 输出结果文件路径。设置 `VANITY_RESULT_DIR` 可以将结果写入其他目录：

```bash
VANITY_RESULT_DIR=/secure/path/vanity-results bash ./run start --prefix SoL
```

CSV 文件包含：

```text
time,pubkey,privkey
```

`pubkey` 和 `privkey` 字段均使用 Base58 编码。私钥高度敏感：程序会以严格权限创建结果文件，但仍需自行保护结果目录，并安全备份密钥。

## 旧版 Fixed16 表工具

独立的 `fixed16_table_tool` 工具仍保留用于生成和验证旧版固定位置 16 位表文件（v1.0.0 GPU 搜索器已改为在 GPU 端直接构建有符号窗口表，运行时不再需要该文件）：

```bash
bash ./run precompute16
bash ./run verify-precompute16
```

## 参考项目
https://github.com/WincerChan/SolVanityCL

https://github.com/ChorusOne/solanity

https://github.com/vikulin/ed25519-gpu-vanity
