# Solana Vanity CUDA

[中文文档](README.zh-CN.md) | **English**

High-throughput CUDA vanity address generator for Solana. Brute-forces standard
Solana Ed25519 keypairs (`32-byte seed -> SHA-512 -> pubkey`) until the Base58
address matches one or more fixed prefixes. Output keys are standard 64-byte
`[seed || pubkey]` secrets directly importable into Phantom, Solflare, and
`solana-keygen`.

**Prefix-only by design.** Suffix searches are not supported.

> ⚠️ **Security warning:** The searcher increments seeds from a launch-time
> random salt and uses non-constant-time GPU optimizations instead of calling a
> CSPRNG per candidate. Generated keys are valid RFC 8032 Ed25519 Solana
> keypairs, but treat them as experimental and verify them independently before
> use. **Use at your own risk.**

---

## Quick Start (Prebuilt Binaries)

No CUDA Toolkit, CMake, or extra libraries are needed to run the prebuilt
universal binaries — only a CUDA-capable NVIDIA GPU and a recent NVIDIA driver.

Download the latest Linux or Windows binary from the
[Releases page](https://github.com/kingsznhone/solana-vanity-cuda/releases).

**Windows (PowerShell):**

```powershell
.\solana-vanity-cuda-windows-x86_64.exe --prefix SoL --stop-after 1
```

**Linux:**

```bash
chmod +x solana-vanity-cuda-linux-x86_64
./solana-vanity-cuda-linux-x86_64 --prefix SoL --stop-after 1
```

On startup, the tool spends `< 1s` auto-benchmarking candidate table widths on
each GPU to pick the fastest setting automatically. Press `Ctrl+C` at any time
to stop cleanly.

## Usage & Options

### Command-Line Arguments

| Option | Values | Default | Description |
| --- | --- | --- | --- |
| `--prefix PREFIX` | Base58 string (1–44 chars) | `src/config.h` (`"AAAA"`) | Leading Base58 prefix to match. Repeatable, up to 16 prefixes. |
| `--stop-after COUNT` | Positive integer | `1` | Exit after finding `COUNT` matching keys. |
| `--max-iterations COUNT` | Positive integer | `100000` | Maximum search iterations before exiting. |
| `--window-bits W` | `11`–`18`, `20`, `21`, `23` | Auto-tuned | Fix the signed table window width and skip startup auto-tuning (overrides `VANITY_WINDOW_BITS`). |
| `--no-auto-tune` | Flag | Off | Skip startup benchmark and pick a window via L2/VRAM heuristic. |
| `--version`, `-V` | Flag | — | Print version and exit. |
| `--help`, `-h` | Flag | — | Print usage and exit. |

### Runtime Environment Variables

| Variable | Values | Default | Description |
| --- | --- | --- | --- |
| `VANITY_WINDOW_BITS` | `11`–`18`, `20`, `21`, `23` | Unset (auto-tune) | Same as `--window-bits` (lower precedence than CLI flag). |
| `VANITY_BATCH_SIZE` | `1`–`256` | `128` | Montgomery batch inversion size per thread (auto-reduced if VRAM is tight). |
| `VANITY_RESULT_DIR` | Directory path | `./result` | Output directory for matched keypair CSV files. |
| `CUDA_VISIBLE_DEVICES` | GPU index list (e.g. `0`, `0,1`) | All visible GPUs (up to 8) | Restrict execution to specific GPUs. |

### Examples

```bash
# Search multiple prefixes and stop after 5 matches
./solana-vanity-cuda-linux-x86_64 --prefix SoL --prefix Pump --prefix 11A --stop-after 5

# Lock a known-optimal window width (skipping startup auto-tune)
./solana-vanity-cuda-linux-x86_64 --prefix SoL --window-bits 21 --stop-after 1

# Write output CSV to a custom directory
VANITY_RESULT_DIR=/secure/path ./solana-vanity-cuda-linux-x86_64 --prefix SoL
```

## Output Files

Each run creates a timestamped CSV file (printed as `RESULT_FILE,path=...` on startup):

```text
result/YYYY-MM-DDTHH-MM-SS.mmmZ.csv
```

Columns (Base58-encoded):

```text
time,pubkey,privkey
```

> Keep output files and directories protected — `privkey` is the full 64-byte Solana secret key.

## Performance

Measured on an **NVIDIA GeForce RTX 3070 Ti Laptop GPU (`sm_86`)** with default `r128*b512`:

| Version | Sustained Speed | Startup Init | Improvement |
| --- | --- | --- | --- |
| v0.1.0 | ~21.6 MH/s | ~852 ms | 1.0x |
| **v1.0.0** | **~130 MH/s** (probe peak ~141 MH/s) | **~60–95 ms** (+ ~0.7s auto-tune) | **~6.0x** |

Actual throughput varies with GPU model, driver, clock/thermal limits, and visible GPU count.

---

## For Developers

### Engine Architecture (v1.0.0)

- **8×32-bit PTX field arithmetic** (`src/search/ed25519_fe256.cuh`): native `mad.lo.cc.u32` / `madc.hi.cc.u32` carry chains with $2^{256} \equiv 38 \pmod{2^{255}-19}$ folding (64 muls vs 100 in 10-limb `ref10`, compatible with `sm_50..sm_121`).
- **3-phase zero-spill pipeline** (`src/search/vanity_kernel.cu`): single-TU inlining split into `phase1_sha512` → `phase2_ed25519<W>` → `phase3_inv_check`, eliminating register spills (`0 spill stores / 0 spill loads`).
- **Montgomery batch inversion**: amortizes modular inversion over 128 keys/thread in coalesced SoA `uint4` buffers, skipping `x` recovery and final `p1p1_to_p3` on the hot path.
- **GPU-built signed window tables** (`src/search/ed25519_ge256.cuh`): signed recoding (`W ∈ {11..18, 20, 21, 23}`), branchless mixed additions, folded $2^{254}B$ clamping constant, and startup `cudaEvent` auto-tuning per GPU.
- **Fast SHA-512 & 64-bit prefix filter** (`src/search/sha512_fast.cuh`, `src/search/base58_prefix.cuh`): hoists SHA-512 rounds 0–2 and constant padding across `W[3]` counter increments; filters on canonicalized `y[0..7]` before exact Base58 verification.

### Building from Source

**Zero third-party library dependencies** — only standard C++17, CMake 3.22+, and CUDA Toolkit are required.

**Linux:**

```bash
sudo apt update
sudo apt install --no-install-recommends build-essential cmake

bash ./run doctor   # optional preflight check
bash ./run build    # outputs build/release/solana-vanity-cuda
bash ./run start --prefix SoL --stop-after 1
```

Cross-build without a visible GPU:

```bash
CUDA_ARCHITECTURES=86 bash ./run build
```

**Windows (MSVC Developer PowerShell):**

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
.\build\release\solana-vanity-cuda.exe --prefix SoL --stop-after 1
```

### Build Parameters

| Variable | Values | Default | Description |
| --- | --- | --- | --- |
| `CUDA_ARCHITECTURES` | Arch list, `native`, or `universal` | `native` | e.g. `86` (RTX 3070 Ti), `120` (RTX 5090), or `universal` (`sm_50..sm_121`, requires CUDA 12.9.x). |
| `VANITY_MAX_REGISTER_COUNT` | `auto`, `64`, `80`, `96`, `112`, `128` | `128` | CUDA register cap (`--maxrregcount=N`, or launch bounds for `auto`). |
| `VANITY_THREADS_PER_BLOCK` | `128`, `256`, `512` | `512` | CUDA threads per block. |
| `VANITY_ATTEMPTS_PER_EXECUTION` | Positive integer | `10000` | Candidates processed per thread per launch. |
| `BUILD_TYPE` / `BUILD_DIR` / `BUILD_JOBS` | CMake settings | `Release` / `./build` / CPU cores | Launcher build controls. |

### Versioning & CI Releases

- Default version is defined in `CMakeLists.txt` (`1.0.0`, overridable via `-DVANITY_VERSION=X.Y.Z`).
- Universal release workflows pin **CUDA 12.9.1** (`sm_50..sm_121`, retaining Maxwell support; Windows links MSVC runtime statically).
- Publishing a GitHub Release automatically triggers both Linux and Windows workflows and attaches `solana-vanity-cuda-linux-x86_64` and `solana-vanity-cuda-windows-x86_64.exe` directly to that Release.

## References

- https://github.com/WincerChan/SolVanityCL
- https://github.com/ChorusOne/solanity
- https://github.com/vikulin/ed25519-gpu-vanity
