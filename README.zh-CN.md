# Solana Vanity CUDA

[English](README.md) | **中文**

基于 CUDA 加速的高吞吐 Solana 靓号地址生成器。暴力搜索标准 Solana Ed25519 密钥对（`32字节 seed -> SHA-512 -> 公钥`），直到 Base58 地址匹配指定前缀。生成的 64 字节 `[seed || pubkey]` 私钥 **100% 兼容 Phantom、Solflare、`solana-keygen` 等标准钱包**。

**仅支持固定前缀搜索，不支持后缀搜索。**

> ⚠️ **安全提示：** 本工具基于启动随机盐递增种子，并使用非恒定时间 GPU 加速优化，而非为每个候选单独调用 CSPRNG。输出的密钥对为标准 RFC 8032 Ed25519 Solana 密钥对，但仍属于实验性结果，使用前请自行独立验证。**请自行承担使用风险。**

---

## 快速上手（直接运行预编译二进制）

运行预编译 universal 二进制**不需要**安装 CUDA Toolkit、CMake 或任何第三方库，只需要支持 CUDA 的 NVIDIA 显卡及较新版本的 NVIDIA 驱动。

前往 [Releases 页面](https://github.com/kingsznhone/solana-vanity-cuda/releases) 下载对应平台文件：

**Windows（PowerShell）：**

```powershell
.\solana-vanity-cuda-windows-x86_64.exe --prefix SoL --stop-after 1
```

**Linux：**

```bash
chmod +x solana-vanity-cuda-linux-x86_64
./solana-vanity-cuda-linux-x86_64 --prefix SoL --stop-after 1
```

程序启动时会自动花 `< 1 秒` 测速选出当前显卡最快的窗口参数，然后直接全速搜索。随时按 `Ctrl+C` 可安全退出并释放显存。

## 参数与用法

### 命令行参数

| 参数 | 取值 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--prefix PREFIX` | 有效 Base58 字符串（1–44 字符） | `src/config.h`（`"AAAA"`） | 目标地址前缀，可重复指定，最多 16 个。 |
| `--stop-after COUNT` | 正整数 | `1` | 累计找到 `COUNT` 个匹配密钥后退出。 |
| `--max-iterations COUNT` | 正整数 | `100000` | 最大搜索轮数上限。 |
| `--window-bits W` | `11`–`18`、`20`、`21`、`23` | 自动选窗 | 显式指定预计算表窗口位数并跳过启动测速（优先级高于 `VANITY_WINDOW_BITS`）。 |
| `--no-auto-tune` | 开关 | 关闭 | 跳过启动测速，按显存/L2 启发式直接建表启动。 |
| `--version` / `-V` | 开关 | — | 输出版本号并退出。 |
| `--help` / `-h` | 开关 | — | 输出帮助并退出。 |

### 运行期环境变量

| 环境变量 | 取值 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `VANITY_WINDOW_BITS` | `11`–`18`、`20`、`21`、`23` | 未设置（自动选窗） | 等价于 `--window-bits`（优先级低于命令行参数）。 |
| `VANITY_BATCH_SIZE` | `1`–`256` | `128` | Montgomery 批量求逆每批候选数（显存紧张时自动减半）。 |
| `VANITY_RESULT_DIR` | 目录路径 | `./result` | 命中密钥 CSV 文件的输出目录。 |
| `CUDA_VISIBLE_DEVICES` | GPU 编号列表（如 `0`、`0,1`） | 全部可见 GPU（最多 8 张） | 指定参与搜索的显卡。 |

### 常用示例

```bash
# 同时撞多个前缀，找满 5 个自动停止
./solana-vanity-cuda-linux-x86_64 --prefix SoL --prefix Pump --prefix 11A --stop-after 5

# 固定已知最优窗口，跳过启动测速直接开跑
./solana-vanity-cuda-linux-x86_64 --prefix SoL --window-bits 21 --stop-after 1

# 将结果保存到指定目录
VANITY_RESULT_DIR=/secure/path ./solana-vanity-cuda-linux-x86_64 --prefix SoL
```

## 输出结果文件

每次运行会在 `result/` 下生成带时间戳的 CSV（启动时以 `RESULT_FILE,path=...` 打印路径）：

```text
result/YYYY-MM-DDTHH-MM-SS.mmmZ.csv
```

列格式（均为 Base58 编码）：

```text
time,pubkey,privkey
```

> `privkey` 为完整的 64 字节 Solana 私钥，请妥善保护输出目录并做好安全备份。

## 实测性能

在 **NVIDIA GeForce RTX 3070 Ti Laptop GPU（`sm_86`）**、默认 `r128*b512` 下同机对比：

| 版本 | 持续吞吐 | 启动建表 | 提升 |
| --- | --- | --- | --- |
| v0.1.0 | ~21.6 MH/s | ~852 ms | 1.0x |
| **v1.0.0** | **~130 MH/s**（选窗峰值 ~141 MH/s） | **~60–95 ms**（+ ~0.7s 自动选窗） | **~6.0x** |

实际吞吐取决于显卡型号、驱动、频率/功耗墙及显卡数量。

---

## 开发者指南

### 核心架构（v1.0.0）

- **8×32-bit PTX 硬件进位链域运算**（`src/search/ed25519_fe256.cuh`）：原生 `mad.lo.cc.u32` / `madc.hi.cc.u32` + $2^{256} \equiv 38 \pmod{2^{255}-19}$ 约简（域乘 64 次 vs `ref10` 100 次，兼容 `sm_50..sm_121`）。
- **3 阶段零溢出 CUDA 流水线**（`src/search/vanity_kernel.cu`）：单翻译单元内联编译，拆分为 `phase1_sha512` → `phase2_ed25519<W>` → `phase3_inv_check`，热路径全零寄存器溢出（`0 spill stores / 0 spill loads`）。
- **Montgomery 批量求逆**：默认每线程 128 个候选共享 1 次模逆（SoA `uint4` 合并访存），热路径跳过 `x` 坐标恢复与最后一步 `p1p1_to_p3`。
- **GPU 端直建有符号窗口表**（`src/search/ed25519_ge256.cuh`）：有符号重编码（`W ∈ {11..18, 20, 21, 23}`）、无分支混合点加、烘焙 clamping 常量 $2^{254}B$，启动时用 `cudaEvent` 自动为每张卡选出最优 `W`。
- **SHA-512 前缀状态复用与 64-bit 粗筛**（`src/search/sha512_fast.cuh`、`src/search/base58_prefix.cuh`）：将计数器置于 `W[3]` 复用前 3 轮与常量零填充，直接对规范化 `y[0..7]` 做零漏报 64-bit 范围过滤。

### 从源码编译

**零第三方库依赖**——只需标准 C++17 编译器、CMake 3.22+ 和 CUDA Toolkit。

**Linux：**

```bash
sudo apt update
sudo apt install --no-install-recommends build-essential cmake

bash ./run doctor   # 可选：检查环境
bash ./run build    # 输出 build/release/solana-vanity-cuda
bash ./run start --prefix SoL --stop-after 1
```

无可见 GPU 时交叉编译：

```bash
CUDA_ARCHITECTURES=86 bash ./run build
```

**Windows（MSVC 开发者 PowerShell）：**

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
.\build\release\solana-vanity-cuda.exe --prefix SoL --stop-after 1
```

### 编译参数

| 变量 | 可选值 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `CUDA_ARCHITECTURES` | 架构列表、`native` 或 `universal` | `native` | 如 `86`（RTX 3070 Ti）、`120`（RTX 5090）或 `universal`（`sm_50..sm_121`，需 CUDA 12.9.x）。 |
| `VANITY_MAX_REGISTER_COUNT` | `auto`、`64`、`80`、`96`、`112`、`128` | `128` | CUDA 寄存器上限（`--maxrregcount=N`，`auto` 启用 launch bounds）。 |
| `VANITY_THREADS_PER_BLOCK` | `128`、`256`、`512` | `512` | 每个线程块的线程数。 |
| `VANITY_ATTEMPTS_PER_EXECUTION` | 正整数 | `10000` | 单次 kernel 启动每线程处理的候选数。 |
| `BUILD_TYPE` / `BUILD_DIR` / `BUILD_JOBS` | CMake 构建项 | `Release` / `./build` / CPU 核数 | 启动脚本构建控制。 |

### 版本控制与 Release 自动化

- 默认版本定义在 `CMakeLists.txt`（`1.0.0`，编译时可用 `-DVANITY_VERSION=X.Y.Z` 覆盖）。
- 双端 Release 工作流固定使用 **CUDA 12.9.1** 编译 `universal`（`sm_50..sm_121`，保留 Maxwell 支持；Windows 静态链接 MSVC runtime）。
- 在 GitHub 手动发布 Release 时，会自动触发 Linux 与 Windows 工作流，并将 `solana-vanity-cuda-linux-x86_64` 与 `solana-vanity-cuda-windows-x86_64.exe` 直接附加到该 Release 中。

## 参考项目

- https://github.com/WincerChan/SolVanityCL
- https://github.com/ChorusOne/solanity
- https://github.com/vikulin/ed25519-gpu-vanity
