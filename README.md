# Solana Vanity CUDA

[中文文档](README.zh-CN.md) | **English**

GPU-accelerated Solana vanity address search with an aggressively optimized CUDA
Ed25519 pipeline. This project brute-forces standard Solana Ed25519 keypairs
(`32-byte seed -> SHA-512 -> clamped scalar -> pubkey`) until the Base58 address
matches one or more fixed prefixes. Generated keypairs are standard 64-byte
`[seed || pubkey]` secrets directly importable into Phantom, Solflare, and
`solana-keygen`.

The v1.0.0 search engine is engineered for maximum GPU throughput:
- **8×32-bit PTX carry-chain field arithmetic** (`mad.lo.cc.u32` / `madc.hi.cc.u32` + $2^{256} \equiv 38 \pmod{2^{255}-19}$ folding), replacing 10-limb CPU `ref10` math.
- **3-phase zero-spill CUDA pipeline** (SHA-512 → Ed25519 signed-window scalar mult → Montgomery batch inversion & 64-bit prefix filter) with single-TU inlining and zero register spills.
- **Montgomery batch inversion** (default batch size 128) that amortizes modular inversion across candidates while skipping `x`-coordinate recovery and final `p1p1_to_p3` on the hot path.
- **GPU-built signed wide-window precomputation tables** (`W ∈ {11..18, 20, 21, 23}`) with branchless mixed additions, folded clamping constant $2^{254}B$, and **built-in startup auto-tuning** (~0.7 s per GPU) to lock the fastest window width automatically on any card.
- **Fast SHA-512 prefix reuse** (hoisting rounds 0–2 and constant padding across inner-loop counter increments) and **64-bit leading range filtering** before exact Base58 verification.

This optimization strategy is intentionally specialized. **Suffix searches are
not supported.** Only fixed leading Base58 prefixes are supported.

> ⚠️ **Security warning:** The search algorithm increments candidate seeds from
> a launch-time random salt and uses non-constant-time vanity optimizations
> rather than a CSPRNG per key. Generated keypairs are standard RFC 8032 Ed25519
> Solana keypairs, but treat them as experimental and verify them independently
> before use. **Use at your own risk.**

## Reported Performance

Measured on an **NVIDIA GeForce RTX 3070 Ti Laptop GPU (`sm_86`)** with the
default `r128*b512` build:

- **v1.0.0**: **~130 MH/s** sustained (**~133 MH/s** full iteration, **~141 MH/s** auto-tune probe) with `W=21` and `Batch=128` (~60–95 ms GPU table build)
- **v0.1.0 baseline** (same GPU): ~21.6 MH/s (~852 ms CPU table build + upload)
- **Speedup**: **~6.0x** throughput and **~9x** faster startup

*(On v0.1.0, an RTX 5090 previously measured ~220 MH/s; v1.0.0 automatically
benchmarks L2-resident and wide-window candidates at startup to select the best
window for each GPU.)* Actual performance depends on the GPU model, CUDA
toolkit, driver, clock/thermal limits, build parameters, and visible GPU count.

The default `r128*b512` build configuration (`VANITY_MAX_REGISTER_COUNT=128`,
`VANITY_THREADS_PER_BLOCK=512`) achieves zero register spills across all three
hot kernels and works well across Maxwell through Blackwell GPUs.

## Environment Requirements

- Linux or Windows with a working NVIDIA driver
- NVIDIA GPU with CUDA support
- CUDA Toolkit, including `nvcc`
- CMake 3.22 or newer
- A C17/C++17-capable host compiler
- `pkg-config` (Linux)
- OpenSSL development files (`libssl-dev` on Debian/Ubuntu; required for `fixed16_table_tool`)
- `nvidia-smi` available in `PATH`

The launcher automatically uses the native CUDA architecture with CMake 3.24+
and newer. With older CMake versions it queries the first visible GPU through
`nvidia-smi`. You can override this behavior with `CUDA_ARCHITECTURES`.

## Use a Release Binary

Prebuilt Linux and Windows universal binaries are available from the
[Releases page](https://github.com/kingsznhone/solana-vanity-cuda/releases).
Download the binary for your platform and run it directly. The Linux binary
must be marked executable after downloading:

```bash
chmod +x solana-vanity-cuda-linux-x86_64
./solana-vanity-cuda-linux-x86_64 --help
./solana-vanity-cuda-linux-x86_64 --prefix SoL --stop-after 1
```

On Windows PowerShell, run the `.exe` directly:

```powershell
.\solana-vanity-cuda-windows-x86_64.exe --help
.\solana-vanity-cuda-windows-x86_64.exe --prefix SoL --stop-after 1
```

You can provide more than one `--prefix`, or use `--max-iterations COUNT` to
bound a search. Release binaries do not require `nvcc`, CMake, or OpenSSL
development packages, but runtime use still requires a compatible NVIDIA
driver and CUDA-capable GPU. Keep generated keypairs and result files secure.

## Build

The repository includes a build launcher that detects CUDA and keeps the build
configuration in one place:

```bash
bash ./run build
```

Before configuring CMake, the launcher checks the Linux distribution, CMake,
GCC/G++, Make, `nvcc`, `pkg-config`, OpenSSL development files, and the GPU
environment used for native architecture detection. Run the checks without
compiling with:

```bash
bash ./run doctor
```

On Ubuntu 22.04/24.04, the usual host dependencies are:

```bash
sudo apt update
sudo apt install --no-install-recommends build-essential cmake pkg-config libssl-dev
```

The NVIDIA Driver and CUDA Toolkit are installed separately. A build without a
visible GPU is supported when `CUDA_ARCHITECTURES` is set explicitly, for
example `CUDA_ARCHITECTURES=86 bash ./run build`.

The Linux and Windows release workflows pin CUDA Toolkit 12.9.1 and build one
universal binary per platform. `CUDA_ARCHITECTURES=universal` expands to the
standard CUDA 12.9 targets from `sm_50` through `sm_121`. CUDA 12.9.x is used
because the release must retain Maxwell support; CUDA 13.x no longer supports
`sm_50` targets.

The main executable is written to:

```text
build/release/solana-vanity-cuda
```

### Versioning

The application version is defined in `CMakeLists.txt` and defaults to
`1.0.0`. Check the version of a built executable with:

```bash
build/release/solana-vanity-cuda --version
```

To override the version for a build, pass `VANITY_VERSION` to CMake:

```bash
cmake -S . -B build-version \
	-DCMAKE_BUILD_TYPE=Release \
	-DVANITY_VERSION=1.0.0
```

Use Semantic Versioning for releases. Keep a release tag such as `v1.0.0`
consistent with the executable version `1.0.0`. Publishing a GitHub Release
automatically triggers the Linux and Windows build workflows and attaches both
universal binaries to that Release.

Windows release builds use static OpenSSL and MSVC runtime libraries, and CUDA
runtime libraries are linked statically where supported. The NVIDIA driver is
still required at runtime because `nvcuda.dll` is supplied by the installed
GPU driver and cannot be bundled into the executable.

To select a specific CUDA compiler, architecture, build directory, or build
parallelism:

```bash
CUDACXX=/usr/local/cuda/bin/nvcc \
CUDA_ARCHITECTURES=86 \
BUILD_DIR=build \
BUILD_JOBS=16 \
bash ./run build
```

## Important Build Parameters

These environment variables are passed through to CMake:

| Variable | Values | Default | Description |
| --- | --- | --- | --- |
| `CUDA_ARCHITECTURES` | CUDA architecture, `native`, or `universal` | `native` | Target GPU architecture, for example `86` for an RTX 3070 Ti, `120` for an RTX 5090, or `universal` for one binary containing all standard targets supported by the pinned CUDA Toolkit. |
| `VANITY_MAX_REGISTER_COUNT` | `auto`, `64`, `80`, `96`, `112`, or `128` | `128` | CUDA register limit. `auto` enables launch bounds; numeric values apply `--maxrregcount=N`. |
| `VANITY_THREADS_PER_BLOCK` | `128`, `256`, or `512` | `512` | CUDA threads per block. |
| `VANITY_ATTEMPTS_PER_EXECUTION` | Positive integer | `10000` | Candidate keys processed by each thread per kernel launch. |
| `BUILD_TYPE` | CMake build type | `Release` | Build configuration used by the launcher. |
| `BUILD_DIR` | Directory path | `./build` | CMake build directory. |
| `BUILD_JOBS` | Positive integer | Detected CPU count | Number of parallel build jobs. |

For example, to build the recommended `r128*b512` configuration explicitly:

```bash
VANITY_MAX_REGISTER_COUNT=128 \
VANITY_THREADS_PER_BLOCK=512 \
bash ./run build
```

## Running a Search

Start the search with the default prefix configured in `src/config.h`:

```bash
bash ./run start
```

Search one or more custom Base58 prefixes:

```bash
bash ./run start --prefix SoL --prefix CUDA
```

### Command-Line Options

| Option | Values | Default | Description |
| --- | --- | --- | --- |
| `--prefix PREFIX` | Valid Base58 string (1–44 chars) | `src/config.h` (`"AAAA"`) | Search for a fixed leading Base58 prefix. Repeatable, up to 16 prefixes. |
| `--stop-after COUNT` | Positive integer | `1` | Stop after the requested number of matching keys have been found. |
| `--max-iterations COUNT` | Positive integer | `100000` | Stop after the requested number of search iterations. |
| `--window-bits W` | `11`–`18`, `20`, `21`, `23` | Auto-tuned | Explicitly select the signed precomputation window width, skipping startup auto-tuning (overrides `VANITY_WINDOW_BITS`). |
| `--no-auto-tune` | Flag | Off (auto-tune enabled) | Skip the ~0.7 s startup GPU benchmark and select a window via L2/VRAM heuristic. |
| `--version`, `-V` | Flag | N/A | Print the executable version and exit. |
| `--help`, `-h` | Flag | N/A | Print command-line usage and exit. |

### Runtime Environment Variables

| Variable | Values | Default | Description |
| --- | --- | --- | --- |
| `VANITY_WINDOW_BITS` | `11`–`18`, `20`, `21`, `23` | Unset (auto-tune) | Same as `--window-bits` (lower priority than the CLI flag). |
| `VANITY_BATCH_SIZE` | `1`–`256` | `128` | Montgomery batch inversion size per thread; automatically reduced if needed to stay within 25% of free VRAM. |
| `VANITY_RESULT_DIR` | Directory path | `./result` | Output directory for timestamped CSV result files. |
| `CUDA_VISIBLE_DEVICES` | GPU index list (e.g. `0`, `0,1`) | All visible GPUs (up to 8) | Standard CUDA device filter for single- or multi-GPU selection. |

Each prefix must be non-empty, contain only valid Base58 characters, and be no
longer than 44 characters. Supplying at least one `--prefix` replaces the
prefix list from `src/config.h` for that run.

Examples:

```bash
# Auto-tune the fastest window on startup, find one matching key, then exit.
bash ./run start --prefix SoL --stop-after 1

# Search two prefixes for at most 500 iterations.
bash ./run start --prefix GPU --prefix CUDA --max-iterations 500

# Lock a known-optimal window width and skip startup auto-tuning.
bash ./run start --prefix SoL --window-bits 21 --stop-after 1
```

Press `Ctrl+C` to stop the search cleanly and release GPU resources.

## Results

Every run creates a timestamped CSV file in the `result/` directory relative
to the current working directory:

```text
result/YYYY-MM-DDTHH-MM-SS.mmmZ.csv
```

The output path is printed as `RESULT_FILE,path=...` when the search starts.
Set `VANITY_RESULT_DIR` to write results somewhere else:

```bash
VANITY_RESULT_DIR=/secure/path/vanity-results bash ./run start --prefix SoL
```

The CSV contains:

```text
time,pubkey,privkey
```

The `pubkey` and `privkey` fields are Base58-encoded. Treat the private key as
highly sensitive: result files are created with restrictive permissions, but
you are responsible for protecting the directory and backing up keys securely.

## Legacy Fixed16 Table Utilities

The standalone `fixed16_table_tool` utility remains available for generating
and verifying legacy fixed-position 16-bit table artifacts (the v1.0.0 GPU
searcher builds its signed tables directly on the GPU and does not require this
file):

```bash
bash ./run precompute16
bash ./run verify-precompute16
```

## References
https://github.com/WincerChan/SolVanityCL

https://github.com/ChorusOne/solanity

https://github.com/vikulin/ed25519-gpu-vanity
