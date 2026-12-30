# MPS-RAM Workbench

**Faster, shorter tensor-train compression for RAM, GPU, and local AI workflows.**

**[Open the Live Website](https://ais-pre-grs2fj2suu5r55l3jyypny-552817172381.us-west1.run.app)** · **[GitHub Repository](https://github.com/quantumguyquc/MPS-ram)** · **[All Source Code](#source-code)**

| At a glance | Value |
|---|---|
| `mps_ram.py` | **437 lines** (down from 451, −14 lines) |
| `mps_gpu.py` | **278 lines** (down from 306, −28 lines) |
| Browser / Node test suite | **22 / 22 passing** (`readSlice`, `totalSum`, Hamming `ECC1`) |
| Background daemon | macOS `launchd`, Linux `systemd --user`, Windows Task Scheduler |
| License | MIT |

## Explore the Website

The web workbench runs the compression engine directly on live typed arrays in your browser:

- **[Benchmark](https://ais-pre-grs2fj2suu5r55l3jyypny-552817172381.us-west1.run.app/?tab=benchmark)** — Side-by-side timing comparing the reference SVD pipeline against the optimized Gram eigendecomposition and fast byte-shuffle path, with interactive array size, error tolerance, overlay chart, and residual error plot.
- **[Test Suite](https://ais-pre-grs2fj2suu5r55l3jyypny-552817172381.us-west1.run.app/?tab=tests)** — Runs all 22 automated checks covering byte-plane shuffling, MPS tensor trains, quantization, edge cases, `readSlice()`, `totalSum()`, and Hamming `(72,64)` ECC burst/header recovery.
- **[Code](https://ais-pre-grs2fj2suu5r55l3jyypny-552817172381.us-west1.run.app/?tab=code)** — Inspect, compare side-by-side, copy, and download `mps_ram.py`, `mps_gpu.py`, `test_mps_ram.py`, `test_mps_gpu.py`, `real_benchmark.py`, `benchmark.py`, and this `README.md`.
- **[Compress](https://ais-pre-grs2fj2suu5r55l3jyypny-552817172381.us-west1.run.app/?tab=playground)** — Try compressing synthetic signals or your own files locally in the browser and download the result.
- **[Install](https://ais-pre-grs2fj2suu5r55l3jyypny-552817172381.us-west1.run.app/?tab=install)** — Copy or download the background daemon (`mps_daemon.py`), Python helper (`mps_cache.py`), and installer scripts for macOS, Linux, and Windows.

## What's Inside

| Tool | What it does |
|---|---|
| `mps_ram.py` | Compresses numeric arrays and files with per-value error bounds (`--tol`), optional Hamming `(72,64)` ECC (`--ecc`), partial reads (`read()`), and block-by-block sums (`total()` / `stats`) |
| `mps_gpu.py` | Holds data compressed in NVIDIA GPU memory via CuPy (or CPU via NumPy) and runs `sum`, `mean`, `rms`, and randomized low-rank matrix multiplies |
| `mps_daemon.py` | Optional background `.npy` folder watcher and loopback-only (`127.0.0.1:8765`) compressed RAM cache |
| `mps_cache.py` | Small `put` / `get` / `stats` client helper for Python scripts and local AI workflows |

These tools combine **tensor trains** (Matrix Product States, borrowed from quantum-system simulation) with standard compression methods: quantization, byte-shuffled `zlib`, and randomized low-rank matrix factors. Everything runs on ordinary hardware with no quantum speed-up; compression gains depend on the data.

## How We Made the Code Shorter & Faster

Both core scripts were refactored with targeted edits while preserving **every feature and wire format** (`--tol` per-value limit, `--block-error`, `ECC1` Hamming `(72,64)` with 3 spaced header copies and CRC32, `read()`, `total()`, `stats`, `to_bytes`/`from_bytes`, `ThreadPoolExecutor`, and all GPU/CPU CLI commands):

| File | Original | Optimized | Change | Non-empty code |
|---|---:|---:|---:|---|
| `mps_ram.py` | 451 lines | **437 lines** | −14 lines (−3.1%) | 378 → **371** |
| `mps_gpu.py` | 306 lines | **278 lines** | −28 lines (−9.2%) | 270 → **244** |

### Key Optimizations

- **Gram eigendecomposition instead of full SVD (`mps_ram.py · _mps_compress`)** — When `2r * 4 < cols` and `tol >= 1e-6`, decomposes the small symmetric matrix `a @ a.T` with `np.linalg.eigh` and projects `rest = u.T @ a`, skipping `Vt` and singular-value scaling. Falls back to exact SVD with `float64` cores below `tol = 1e-6` while storing a dtype flag bit in byte 0 so `b"T"` stays at offset 8.
- **Direct BLAS matmul in core expansion (`mps_ram.py` & `mps_gpu.py`)** — Replaces `ones((1, 1))` and `tensordot` overhead with contiguous matrix multiplications: `(out @ c.reshape(r, -1)).reshape(-1, k)`.
- **Zero-copy byte shuffle & fast delta probe (`mps_ram.py`)** — Passes 1-byte buffers directly to `zlib` via `memoryview`, uses Fortran-order `.tobytes("F")` for multi-byte planes, probes large arrays at `zlib` level 1 before computing the full `np.diff`, and avoids re-encoding small blocks (`<= 65,536`).
- **Single-pass `norm` and `peak` reuse (`mps_ram.py` & `mps_gpu.py`)** — Computes `absw`, `peak`, and `norm` once per block and threads them through `_mps_compress`, `_pv_encode`, `_quantize`, and `Store`.
- **All-zero block compression (`mps_gpu.py`)** — Compresses finite all-zero blocks to tiny rank-1 zero cores (or `int8` zeros in `quantize`) instead of falling back to raw `float32`.
- **Stricter bounds & compact ECC (`mps_ram.py`)** — Uses `(x.size - 1).bit_length()`, guards empty arrays, validates `0 <= tol < 1`, rejects negative/oversized block lengths in `restore()` and `read()`, and uses `np.bitwise_or.reduce` for Hamming syndrome checks.

## Quick Start

```bash
git clone https://github.com/quantumguyquc/MPS-ram.git
cd MPS-ram

python3 -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate.bat
pip install numpy

python mps_ram.py demo
python mps_gpu.py demo
python mps_gpu.py matrix
python -m unittest -v
```

### NVIDIA GPU (optional)

Install the NVIDIA driver (on WSL2, install it on Windows only), then:

```bash
pip install "cupy-cuda12x[ctk]"
python mps_gpu.py info
```

Without a GPU, `mps_gpu.py` automatically runs on the CPU via NumPy.

## Usage

### `mps_ram.py`

```bash
python mps_ram.py compress data.npy --tol 1e-4        # leave out --tol for exact
python mps_ram.py compress data.npy --tol 1e-4 --ecc  # add Hamming (72,64) ECC
python mps_ram.py stats data.npy.mpsr                 # sum and mean without full restore
python mps_ram.py restore data.npy.mpsr -o out.npy
```

Non-`.npy` files are always kept exact. Pass `--block-error` for the smaller, less accurate block-wide L2 mode. In Python:

```python
import numpy as np
from mps_ram import compress

packed = compress(np.sin(np.linspace(0, 100, 5_000_000)), tol=1e-4)
print(packed.nbytes)              # bytes held in RAM
print(packed.total())             # sum, one block at a time
print(packed.read(1000, 1010))    # unpacks only the block it needs
full = packed.restore()
```

### `mps_gpu.py`

```bash
python mps_gpu.py config --tol 1e-4 --max-rank 32 --vram-limit-gb 6
python mps_gpu.py run data.npy --op mean       # or sum, rms
python mps_gpu.py matrix weights.npy           # test a 2-D array for low-rank speed-up
```

## Background Daemon & Installers

Run `mps_daemon.py` at login to auto-compress `.npy` files dropped into `~/.mps-ram/watch` and serve a loopback-only compressed RAM cache at `http://127.0.0.1:8765`.

**macOS (`launchd`) & Linux (`systemd --user`):**

```bash
chmod +x install.sh uninstall.sh
./install.sh          # remove with ./uninstall.sh
```

**Windows (Task Scheduler via `pythonw.exe`):**

```powershell
powershell -ExecutionPolicy Bypass -File .\install.ps1
# remove with .\uninstall.ps1
```

Use it from Python / local AI scripts:

```python
import mps_cache
import numpy as np

mps_cache.put("kv_chunk", np.sin(np.linspace(0, 100, 1_000_000)), tol=1e-4)
arr = mps_cache.get("kv_chunk")
print(mps_cache.stats())
```

> **Scope limit:** User-space Python cannot reach inside and compress private memory belonging to other OS processes (such as Ollama, `llama.cpp`, or browsers). The daemon only compresses files in its watch folder and arrays explicitly passed to `mps_cache.py`.

## Benchmarks

Original measurements from the Linux CPU test sandbox (Python 3.12.3, NumPy 2.5.4). **The GPU path has not been timed on a GPU.**

### Real sample files (`tol = 1e-4` on float data, others exact)

| Real data | Size | Per value (safe) | Worst value | Per block | Over 1% off (per block) | zlib | lzma | zfp | Compress | Restore |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Elevation map | 277 KB | **1.9×** | exact | 1.9× | 0.0% | 1.6× | 2.1× | - | 5 ms | 1 ms |
| Elevation map (float32) | 555 KB | **3.3×** | 9.8e-05 | 4.3× | 0.0% | 2.7× | 4.0× | 3.2× | 67 ms | 4 ms |
| Sea & land topography | 44 KB | **2.2×** | 9.8e-05 | 2.7× | 18.5% | 2.5× | 3.3× | 2.5× | 7 ms | 0 ms |
| EEG recording | 26 KB | **3.8×** | 9.8e-05 | 4.3× | 1.0% | 1.0× | 1.1× | 3.6× | 3 ms | 0 ms |
| Membrane voltage | 48 KB | **4.9×** | 9.8e-05 | 7.3× | 0.3% | 4.7× | 6.0× | 2.4× | 7 ms | 0 ms |
| Stock prices | 34 KB | **6.5×** | 9.8e-05 | 7.6× | 0.0% | 2.6× | 3.4× | 6.5× | 4 ms | 0 ms |
| Medical measurements | 137 KB | **4.2×** | 9.8e-05 | 9.9× | 65.0% | 1.9× | 2.4× | 7.7× | 8 ms | 0 ms |
| MRI slice | 131 KB | **4.8×** | exact | 4.8× | 0.0% | 3.9× | 5.1× | - | 1 ms | 1 ms |
| Photo | 820 KB | **1.5×** | exact | 1.5× | 0.0% | 1.5× | 1.8× | - | 19 ms | 4 ms |
| Python source code | 4,670 KB | **4.0×** | exact | 4.0× | 0.0% | 4.1× | 5.2× | - | 118 ms | 14 ms |
| Program binary | 10,434 KB | **3.2×** | exact | 3.2× | 0.0% | 3.2× | 4.8× | - | 309 ms | 35 ms |

Tensor trains were chosen for **none** of the real files above — savings came from quantization and `zlib`. Re-run with `pip install matplotlib scikit-learn zfpy && python real_benchmark.py`.

### Error correction damage tests

On a 3.3 MB compressed file, Hamming `(72,64)` ECC adds 12.5%, protects at 27 MB/s, and verifies at 33 MB/s.

| Random damage | Unprotected | Protected |
|---|---:|---:|
| 1 flipped bit | 0 / 20 | 20 / 20 |
| 10 flipped bits | 0 / 20 | 20 / 20 |
| 100 flipped bits | 0 / 20 | 20 / 20 |
| 1,000 flipped bits | 0 / 20 | 6 / 20 |
| 1 KB burst | 0 / 20 | 20 / 20 |
| 40 KB burst | 0 / 20 | 20 / 20 |
| 100 KB burst | 0 / 20 | 0 / 20 |

### Synthetic signals (16.8 MB, per-value limit)

| Data | `mps-ram` | `zlib` (exact) | Compress | Restore | Extra memory |
|---|---:|---:|---:|---:|---:|
| Smooth wave | **0.218 MB** | 15.0 MB | 0.39 s | 0.05 s | 59 MB |
| Decay curve | **0.002 MB** | 13.6 MB | 0.25 s | 0.02 s | 59 MB |
| Noisy signal | **2.612 MB** | 15.3 MB | 1.30 s | 0.05 s | 64 MB |
| Random numbers | **3.656 MB** | 15.8 MB | 1.24 s | 0.06 s | 65 MB |

### GPU queries & low-rank multiply (measured on CPU)

```text
Smooth wave: 8,388,608 values, sum of squares
  memory          33.554 MB plain        0.011 MB compressed
  steps          16,777,216 plain          37,184 compressed (99.78% saved)
  time             1.185 ms plain        0.127 ms compressed
  rel. error     2.1e-05 plain      9.4e-08 compressed
  compressing took 0.13 s; pays off after 127 repeat queries

Noisy signal: 8,388,608 values, sum of squares
  memory          33.554 MB plain       16.777 MB compressed
  steps          16,777,216 plain      16,777,216 compressed (0.00% saved)
  time             1.210 ms plain        8.056 ms compressed
  rel. error     1.1e-05 plain      1.9e-09 compressed
  compressing took 0.21 s; no speed benefit for this data

Low-rank matrix, 2048 x 2048, times 64 vectors
  memory  16.78 MB plain, 0.26 MB low-rank
  steps   536,870,912 plain, 8,388,608 low-rank (98.4% saved)
  time    4.13 ms plain, 0.10 ms low-rank
  error   8.8e-07; compressing took 0.02 s
```

## Verification Status

- **Python (`mps_ram.py`, `mps_gpu.py`, `mps_daemon.py`, `mps_cache.py`, `test_mps_ram.py`, `test_mps_gpu.py`, `benchmark.py`, `real_benchmark.py`):** Syntax-checked with `python3 -m py_compile` (the sandbox Python 3.11 environment has no `numpy`, `cupy`, or GPU, so run `python3 -m unittest -v` locally).
- **Shell scripts (`install.sh`, `uninstall.sh`):** Syntax-checked with `bash -n`.
- **Website / Node engine:** **22/22 unit tests passing** (`npx tsx --test src/lib/mpsRam.test.ts`).

## Limits

- Random bytes and already-compressed files barely shrink.
- `--block-error` (and `mps_gpu.py`) limits error per block rather than per value.
- ECC repairs one flipped bit per 72-bit word (bursts up to ~1.4% of a file). Heavier damage is reported, not repaired.
- On several real files, exact `lzma` compressed tighter than `mps-ram`.
- `mps_gpu.py` has no error correction, and noisy data queries can be slower than plain arrays.
- Compressing takes extra temporary memory and time; it pays off when data is reused.
- User-space Python cannot compress private RAM inside other OS processes (Ollama, `llama.cpp`, browsers).
- AI was used in drafting and refactoring parts of the code and documentation.

## Source code

Every file in this project is embedded below so you can inspect or copy the entire codebase directly from this README.

<details>
<summary><b>mps_ram.py</b> (437 lines — click to open)</summary>

```python
#!/usr/bin/env python3
"""MPS RAM: quantum-inspired (tensor train) compression. Needs numpy."""
import argparse, io, json, os, struct, sys, zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

CHUNK = 1 << 20   # values per block
MAX_RANK = 64     # above this the data is not structured enough for MPS
_POS = [p for p in range(1, 72) if p & (p - 1)]
_MASKS = [np.uint64(sum(1 << j for j, p in enumerate(_POS) if p >> i & 1)) for i in range(7)]
_BIT = np.full(128, -1, np.int8)
_BIT[_POS] = np.arange(64, dtype=np.int8)


def _mps_compress(x, tol, norm=None):
    """Tensor-train compression of a 1-D float block. Returns cores, or None."""
    norm = float(np.linalg.norm(x)) if norm is None else norm
    if x.size == 0 or norm == 0.0:
        return None
    d = max(1, (x.size - 1).bit_length())
    pad = (1 << d) - x.size
    rest = np.pad(x, (0, pad), mode="edge") if pad else x
    use_f64 = tol < 1e-6
    cdtype = np.float64 if use_f64 else np.float32
    delta2, cores, r = (tol * norm) ** 2 / d, [], 1
    for _ in range(d - 1):
        a = rest.reshape(2 * r, -1)
        gram = not use_f64 and 2 * r * 4 < a.shape[1]
        if gram:
            w, u = np.linalg.eigh(a @ a.T)   # small Gram matrix: skips Vt and s scaling
            k = max(1, 2 * r - int((np.cumsum(np.clip(w, 0.0, None)) <= delta2).sum()))
        else:
            u, s, vt = np.linalg.svd(a, full_matrices=False)
            k = max(1, int((np.cumsum(s[::-1] ** 2) > delta2).sum()))
        if k > MAX_RANK:
            return None
        u = u[:, -k:] if gram else u[:, :k]
        cores.append(u.reshape(r, 2, k).astype(cdtype))
        rest, r = (u.T @ a if gram else s[:k, None] * vt[:k]), k
    cores.append(rest.reshape(r, 2, 1).astype(cdtype))
    return cores


def _mps_expand(cores, n):
    """Contract tensor-train cores back into the first n float64 values."""
    out = cores[0].astype(np.float64, copy=False).reshape(2, cores[0].shape[2])
    for c in cores[1:]:
        out = (out @ c.astype(np.float64, copy=False).reshape(c.shape[0], -1)).reshape(-1, c.shape[2])
    return out.ravel()[:n]


def _zip(x, level=6):
    """Lossless: byte-plane shuffle (when multi-byte), then zlib."""
    if x.itemsize == 1:
        buf = memoryview(x) if x.flags.c_contiguous else x.tobytes()
    else:
        buf = x.view(np.uint8).reshape(-1, x.itemsize).tobytes("F")
    return zlib.compress(buf, level)


def _unzip(data, dtype):
    raw = zlib.decompress(data)
    if dtype.itemsize == 1:
        return np.frombuffer(raw, dtype)
    return np.frombuffer(np.frombuffer(raw, np.uint8).reshape(dtype.itemsize, -1).tobytes("F"), dtype)


def _enc_ints(v, level=6):
    u = ((v << 1) ^ (v >> 63)).astype(np.uint64)   # zigzag: small negatives stay small
    width = next(b for b in (1, 2, 4, 8) if int(u.max()) < 1 << (8 * b))
    return width, _zip(u.astype(f"<u{width}"), level)


def _pack_ints(q, step):
    """Store integers compactly with the quantization step."""
    if q.size <= 65536:
        raw, dif = _enc_ints(q), _enc_ints(np.diff(q, prepend=0))
        delta = len(dif[1]) < len(raw[1])
        width, data = dif if delta else raw
    else:
        head = q[:65536]
        delta = len(_enc_ints(np.diff(head, prepend=0), 1)[1]) < len(_enc_ints(head, 1)[1])
        width, data = _enc_ints(np.diff(q, prepend=0) if delta else q)
    return struct.pack("<dBB", step, delta, width) + data


def _quantize(wide, dtype, tol, norm=None, peak=None):
    """Lossy: round to a step sized from tol, then zlib. Returns bytes, or None."""
    norm = float(np.linalg.norm(wide)) if norm is None else norm
    if norm == 0.0:
        return None
    peak = float(np.abs(wide).max()) if peak is None else peak
    rms, limit = norm / np.sqrt(wide.size), tol * norm
    for factor in (3.4, 2.0):
        step = factor * tol * rms
        if peak / step < 2 ** 40:
            q = np.round(wide / step).astype(np.int64)
            if np.linalg.norm((q * step).astype(dtype) - wide) <= limit:
                return _pack_ints(q, step)
    return None


def _dequantize(blob):
    step, delta, width = struct.unpack_from("<dBB", blob)
    u = _unzip(blob[10:], np.dtype(f"<u{width}")).astype(np.int64)
    v = (u >> 1) ^ -(u & 1)
    return (np.cumsum(v) if delta else v) * step


def _parity(v):
    for shift in (32, 16, 8, 4, 2, 1):
        v = v ^ (v >> np.uint64(shift))
    return (v & np.uint64(1)).astype(np.uint8)


def _checks(words):
    return np.bitwise_or.reduce([_parity(words & m) << i for i, m in enumerate(_MASKS)])


def protect(data):
    """Add Hamming (72,64) interleaved ECC to bytes (about 12.5% larger)."""
    words = np.frombuffer(data + bytes(-len(data) % 8), "<u8")
    c = _checks(words)
    c |= (_parity(words) ^ _parity(c.astype(np.uint64))) << 7
    body = np.packbits(np.unpackbits(np.column_stack([words.view(np.uint8).reshape(-1, 8), c]), axis=1).T).tobytes()
    head, mid = struct.pack("<4sQI", b"ECC1", len(data), zlib.crc32(data)), len(body) // 2
    return head + body[:mid] + head + body[mid:] + head


def recover(blob):
    """Undo protect(), repairing flipped bits. Returns (data, words_repaired)."""
    if len(blob) < 48:
        raise ValueError("not a protected file, or it was truncated")
    mid = (len(blob) - 48) // 2
    h = np.frombuffer(blob[:16] + blob[16 + mid:32 + mid] + blob[-16:], np.uint8).reshape(3, 16)
    magic, size, crc = struct.unpack("<4sQI", ((h[0] & h[1]) | (h[0] & h[2]) | (h[1] & h[2])).tobytes())
    count = (size + 7) // 8
    if magic != b"ECC1" or len(blob) - 48 != count * 9:
        raise ValueError("not a protected file, or it was truncated")
    code = np.packbits(np.unpackbits(np.frombuffer(blob[16:16 + mid] + blob[32 + mid:-16], np.uint8)).reshape(72, count).T, axis=1)
    words, c = code[:, :8].copy().view("<u8").ravel(), code[:, 8]
    syndrome, odd = _checks(words) ^ (c & 127), _parity(words) ^ _parity(c.astype(np.uint64))
    if np.any((odd == 0) & (syndrome != 0)):
        raise ValueError("too much damage to repair")
    bit = _BIT[syndrome]
    fix = (odd == 1) & (bit >= 0)
    words[fix] ^= np.uint64(1) << bit[fix].astype(np.uint64)
    data = words.tobytes()[:size]
    if zlib.crc32(data) != crc:
        raise ValueError("too much damage to repair")
    return data, int(odd.sum())


def _cores_to_bytes(cores):
    ranks = [c.shape[2] for c in cores]
    hdr = len(ranks) | (0x80 if cores[0].dtype == np.float64 else 0)
    return struct.pack(f"<B{len(ranks)}I", hdr, *ranks) + b"".join(c.tobytes() for c in cores)


def _cores_from_bytes(b):
    count, dt = b[0] & 0x7F, (np.float64 if b[0] & 0x80 else np.float32)
    pos, r, step_b, cores = 1 + 4 * count, 1, 2 * np.dtype(dt).itemsize, []
    for k in struct.unpack_from(f"<{count}I", b, 1):
        cores.append(np.frombuffer(b, dt, r * 2 * k, pos).reshape(r, 2, k))
        pos, r = pos + step_b * r * k, k
    return cores


def _pv_base(base, n):
    if base[:1] == b"T":
        return _mps_expand(_cores_from_bytes(base[1:]), n)
    size = struct.unpack_from("<I", base, 1)[0]
    signs = np.frombuffer(zlib.decompress(base[5 + size:]), np.uint8)
    return np.exp(_dequantize(base[5:5 + size])) * (1.0 - 2.0 * np.unpackbits(signs, count=n))


def _pv_decode(blob, n, dtype):
    size, missed = struct.unpack_from("<II", blob)
    y = _pv_base(blob[8:8 + size], n).astype(dtype)
    if missed:
        fix = zlib.decompress(blob[8 + size:])
        y[np.cumsum(np.frombuffer(fix, "<u4", missed).astype(np.int64))] = np.frombuffer(fix, dtype, missed, 4 * missed)
    return y


def _pv_encode(x, tol, wide=None, absw=None, norm=None):
    """Every value within tol of itself: rounded logs or tensor train, plus exact fixes."""
    if x.size == 0:
        return None
    wide = x.astype(np.float64, copy=False) if wide is None else wide
    absw = np.abs(wide) if absw is None else absw
    step = 1.96 * np.log1p(tol)
    ints = _pack_ints(np.round(np.log(np.where(wide == 0, 1.0, absw)) / step).astype(np.int64), step)
    signs = zlib.compress(np.packbits(np.signbit(wide)).tobytes(), 6)
    bases, limit, best, max_fix = [b"L" + struct.pack("<I", len(ints)) + ints + signs], tol * absw, None, x.nbytes // 2
    with np.errstate(all="ignore"):
        cores = _mps_compress(wide, tol, norm)
        if cores is not None:
            bases.append(b"T" + _cores_to_bytes(cores))
        for base in bases:
            y = _pv_base(base, x.size).astype(x.dtype).astype(np.float64)
            miss = np.flatnonzero(~(np.abs(y - wide) <= limit))
            if miss.size * (4 + x.itemsize) > max_fix:
                continue
            fix = np.diff(miss, prepend=0).astype("<u4").tobytes() + x[miss].tobytes()
            blob = struct.pack("<II", len(base), miss.size) + base + zlib.compress(fix, 6)
            if best is None or len(blob) < len(best):
                best = blob
    return best


class Packed:
    """A compressed array. Each block is (kind, data, number_of_values)."""

    def __init__(self, dtype, shape, blocks):
        self.dtype, self.shape, self.blocks = np.dtype(dtype), tuple(shape), blocks

    @property
    def nbytes(self):
        return sum(sum(c.nbytes for c in d) if k == "mps" else (len(d) if k in ("zip", "qz", "pv") else d.nbytes)
                   for k, d, _ in self.blocks)

    @property
    def methods(self):
        return "+".join(sorted({b[0] for b in self.blocks})) or "empty"

    def _decode(self, block):
        kind, data, n = block
        return (_mps_expand(data, n).astype(self.dtype) if kind == "mps"
                else _pv_decode(data, n, self.dtype) if kind == "pv"
                else _dequantize(data).astype(self.dtype) if kind == "qz"
                else _unzip(data, self.dtype) if kind == "zip" else data)

    def restore(self):
        out, pos = np.empty(int(np.prod(self.shape)), self.dtype), 0
        for block in self.blocks:
            n = block[2]
            if n < 0 or pos + n > out.size:
                raise ValueError("damaged file: blocks do not match the shape")
            out[pos:pos + n], pos = self._decode(block), pos + n
        if pos != out.size:
            raise ValueError("damaged file: blocks do not match the shape")
        return out.reshape(self.shape)

    def read(self, start, stop):
        """Values start..stop of the flattened array, unpacking only needed blocks."""
        start, stop, _ = slice(start, stop).indices(int(np.prod(self.shape)))
        parts, pos = [np.empty(0, self.dtype)], 0
        for block in self.blocks:
            n = block[2]
            if n < 0:
                raise ValueError("damaged file: negative block length")
            if pos < stop and pos + n > start:
                parts.append(self._decode(block)[max(start - pos, 0):stop - pos])
            pos += n
        return np.concatenate(parts)

    def total(self):
        """Sum of all values, holding only one unpacked block at a time."""
        result = 0.0
        for block in self.blocks:
            kind, data, n = block
            if kind == "mps" and n == 1 << len(data):
                v = np.ones(1, dtype=np.float64)
                for c in data:
                    v = v @ c.sum(axis=1, dtype=np.float64)
                result += float(v[0])
            else:
                result += float(self._decode(block).sum())
        return result


def _block(x, tol, per_value=True):
    """Try applicable methods and keep the smallest one meeting tol."""
    if x.size == 0:
        return "raw", x.copy(), 0
    options, blob = [], None
    if tol > 0 and x.dtype.kind == "f" and x.dtype.itemsize <= 8 and np.isfinite(x).all():
        wide = x.astype(np.float64, copy=False)
        absw = np.abs(wide)
        peak = float(absw.max())
        norm = float(np.linalg.norm(wide)) if peak > 0 else 0.0
        if per_value and peak > 0:
            blob = _pv_encode(x, tol, wide, absw, norm)
            if blob is not None:
                options.append((len(blob), "pv", blob))
        elif not per_value and 1e-30 < peak < 1e30:
            cores = _mps_compress(wide, tol, norm)
            if cores is not None and np.linalg.norm(_mps_expand(cores, x.size).astype(x.dtype) - wide) <= tol * norm:
                size = sum(c.nbytes for c in cores)
                if size * 1032 < x.nbytes:
                    return "mps", cores, x.size
                options.append((size, "mps", cores))
            blob = _quantize(wide, x.dtype, tol, norm, peak)
            if blob is not None:
                options.append((len(blob), "qz", blob))
    if blob is None or len(blob) > x.nbytes // 2:
        data = _zip(x)
        options.append((len(data), "zip", data))
    size, kind, data = min(options, key=lambda o: o[0])
    return ("raw", x.copy(), x.size) if size >= x.nbytes else (kind, data, x.size)


def compress(arr, tol=0.0, workers=None, per_value=True):
    """Compress a numeric array. tol=0 is exact; tol>0 bounds each value (per_value=False: each block)."""
    arr = np.asarray(arr)
    if arr.dtype.kind not in "biufc":
        raise ValueError("only numeric arrays are supported")
    if not (0.0 <= tol < 1.0):
        raise ValueError("tol must be at least 0 and below 1")
    flat = np.ascontiguousarray(arr).ravel()
    parts = [flat[i:i + CHUNK] for i in range(0, flat.size, CHUNK)]
    if len(parts) <= 1:
        blocks = [_block(p, tol, per_value) for p in parts]
    else:
        with ThreadPoolExecutor(workers or min(4, os.cpu_count() or 1)) as pool:
            blocks = list(pool.map(lambda p: _block(p, tol, per_value), parts))
    return Packed(arr.dtype, arr.shape, blocks)


def to_bytes(packed, npy=True, ecc=False):
    """Serialize without pickle, so loading data cannot execute code."""
    meta = {"dtype": packed.dtype.str, "shape": list(packed.shape), "npy": npy, "blocks": []}
    arrays = {}
    for i, (kind, data, n) in enumerate(packed.blocks):
        entry = {"kind": kind, "n": n}
        if kind == "mps":
            entry["ranks"] = [c.shape[2] for c in data]
            data = np.concatenate([c.ravel() for c in data])
        elif isinstance(data, bytes):
            data = np.frombuffer(data, np.uint8)
        arrays[f"b{i}"] = data
        meta["blocks"].append(entry)
    buf = io.BytesIO()
    np.savez(buf, meta=np.frombuffer(json.dumps(meta).encode(), np.uint8), **arrays)
    return protect(buf.getvalue()) if ecc else buf.getvalue()


def from_bytes(blob):
    """Return (Packed, was_npy). Protected data is repaired first."""
    if b"ECC1" in (blob[:4], blob[-16:-12]):
        blob = recover(blob)[0]
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        meta, blocks = json.loads(z["meta"].tobytes()), []
        for i, entry in enumerate(meta["blocks"]):
            kind, data = entry["kind"], z[f"b{i}"]
            if kind == "mps":
                cores, r, pos = [], 1, 0
                for k in entry["ranks"]:
                    cores.append(data[pos:pos + r * 2 * k].reshape(r, 2, k))
                    pos, r = pos + r * 2 * k, k
                data = cores
            elif kind in ("zip", "qz", "pv"):
                data = data.tobytes()
            blocks.append((kind, data, entry["n"]))
    return Packed(meta["dtype"], meta["shape"], blocks), meta["npy"]


def save(packed, path, npy=True, ecc=False):
    tmp = str(path) + ".tmp"
    with open(tmp, "wb") as f:
        f.write(to_bytes(packed, npy, ecc))
    os.replace(tmp, path)


def load(path):
    with open(path, "rb") as f:
        return from_bytes(f.read())


def _check(path, force):
    if os.path.exists(path) and not force:
        sys.exit(f"{path} already exists (use --force to overwrite)")


def demo():
    n, rng = 1 << 21, np.random.default_rng(1)
    t = np.linspace(0, 1, n)
    wave = np.sin(40 * np.pi * t) + 0.5 * np.sin(300 * np.pi * t)
    for name, x in (("Smooth wave", wave), ("Decay curve", np.exp(-5 * t) * np.cos(100 * t)),
                    ("Noisy signal", wave + 0.01 * rng.standard_normal(n)), ("Random numbers", rng.random(n))):
        p = compress(x, 1e-4)
        err = np.linalg.norm(p.restore() - x) / np.linalg.norm(x)
        print(f"{name:15} {x.nbytes / 1e6:6.2f} MB -> {p.nbytes / 1e6:7.3f} MB  "
              f"{x.nbytes / p.nbytes:8.1f}x  {p.methods:4} error {err:.1e}")


def main():
    ap = argparse.ArgumentParser(prog="mps_ram.py", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo", help="run the benchmark")
    c = sub.add_parser("compress", help="compress a file")
    for args, kw in ((("input",), {}), (("-o", "--output"), {}),
                     (("--tol",), {"type": float, "default": 0.0, "help": "relative error for float .npy (0 = exact)"}),
                     (("--ecc",), {"action": "store_true", "help": "add error-correcting code"}),
                     (("--block-error",), {"action": "store_true", "help": "limit error per block, not per value"})):
        c.add_argument(*args, **kw)
    r = sub.add_parser("restore", help="restore a compressed file")
    r.add_argument("input")
    r.add_argument("-o", "--output", required=True)
    sub.add_parser("stats", help="sum and mean without restoring").add_argument("input")
    for p in (c, r):
        p.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.cmd == "demo":
        return demo()
    if a.cmd == "stats":
        p, _ = load(a.input)
        count, total = int(np.prod(p.shape)), p.total()
        return print(f"{count:,} values, sum {total:.8g}, mean {total / max(count, 1):.8g}")
    if a.cmd == "compress":
        if not 0 <= a.tol < 1:
            ap.error("--tol must be at least 0 and below 1")
        npy = a.input.lower().endswith(".npy")
        if a.tol and not npy:
            print("note: --tol ignored, only .npy files can be lossy")
        out = a.output or a.input + ".mpsr"
        _check(out, a.force)
        x = np.load(a.input, allow_pickle=False) if npy else np.fromfile(a.input, np.uint8)
        p = compress(x, a.tol if npy else 0.0, per_value=not a.block_error)
        save(p, out, npy, ecc=a.ecc)
        return print(f"data {x.nbytes:,} bytes -> {p.nbytes:,} bytes in RAM ({p.methods}); "
                     f"{out} is {os.path.getsize(out):,} bytes")
    _check(a.output, a.force)
    p, npy = load(a.input)
    x = p.restore()
    with open(a.output, "wb") as f:
        np.save(f, x) if npy else x.tofile(f)
    print(f"restored {a.output}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        sys.exit(f"error: {e}")
```

</details>

<details>
<summary><b>mps_gpu.py</b> (278 lines — click to open)</summary>

```python
#!/usr/bin/env python3
"""MPS GPU: hold structured data compressed in GPU memory and compute on it
without unpacking. Quantum-inspired (tensor trains).
Needs numpy, plus cupy for NVIDIA GPUs."""
import argparse, json, os, sys, time

import numpy as np

CONFIG = "mps_gpu.json"
DEFAULTS = {"device": "auto", "tol": 1e-4, "max_rank": 32,
            "precision": "float32", "block_bits": 20, "vram_limit_gb": 0.0}


def load_config():
    cfg = dict(DEFAULTS)
    if os.path.exists(CONFIG):
        with open(CONFIG) as f:
            cfg.update(json.load(f))
    return cfg


def backend(cfg):
    if cfg["device"] != "cpu":
        try:
            import cupy
            cupy.zeros(1)
            if cfg["vram_limit_gb"]:
                cupy.get_default_memory_pool().set_limit(size=int(cfg["vram_limit_gb"] * 1e9))
            return cupy
        except Exception as e:
            if cfg["device"] == "gpu":
                sys.exit(f"GPU not available: {e}")
            print("note: no usable GPU, running on CPU")
    return np


def sync(xp):
    if xp is not np:
        xp.cuda.Device().synchronize()


def expand(xp, cores):
    """Contract tensor-train cores on device via contiguous matmuls."""
    out = cores[0].astype("float64", copy=False).reshape(2, cores[0].shape[2])
    for c in cores[1:]:
        out = (out @ c.astype("float64", copy=False).reshape(c.shape[0], -1)).reshape(-1, c.shape[2])
    return out.ravel()


def compress(xp, x, cfg, norm=None):
    """Compress a float64 block of 2**d values on device. Returns cores, or None."""
    d = max(1, (x.size - 1).bit_length()) if x.size else 0
    if not d or x.size != (1 << d) or not bool(xp.isfinite(x).all()):
        return None
    norm = float(xp.linalg.norm(x)) if norm is None else norm
    if norm == 0.0:
        return [xp.zeros((1, 2, 1), cfg["precision"]) for _ in range(d)]
    budget, rest, r, cores = (cfg["tol"] * norm) ** 2 / d, x, 1, []
    for _ in range(d - 1):
        m = rest.reshape(2 * r, -1)
        w, u = xp.linalg.eigh(m @ m.T)
        k = max(1, 2 * r - int((xp.cumsum(xp.clip(w, 0.0, None)) <= budget).sum()))
        if k > cfg["max_rank"]:
            return None
        u = u[:, -k:]
        cores.append(u.reshape(r, 2, k))
        rest, r = u.T @ m, k
    cores.append(rest.reshape(r, 2, 1))
    cores = [c.astype(cfg["precision"]) for c in cores]
    return cores if float(xp.linalg.norm(expand(xp, cores) - x)) <= cfg["tol"] * norm else None


def quantize(xp, x, tol, norm=None):
    """Round to int8 or int16 if within tol. Returns (q, step) or None."""
    if x.size == 0 or not bool(xp.isfinite(x).all()):
        return None
    norm = float(xp.linalg.norm(x)) if norm is None else norm
    if norm == 0.0:
        return xp.zeros(x.shape, "int8"), 1.0
    peak, limit_err = float(xp.abs(x).max()), tol * norm
    for kind, limit in (("int8", 127), ("int16", 32767)):
        step = peak / limit or 1.0
        q = xp.rint(x / step).astype(kind)
        if float(xp.linalg.norm(q * step - x)) <= limit_err:
            return q, step
    return None


def low_rank(xp, a, tol):
    """Randomized low-rank factors, a ~ q @ b. Returns (q, b) or None."""
    norm = float(xp.linalg.norm(a))
    if norm == 0.0:
        return None
    rng, limit = xp.random.RandomState(0), tol * norm
    for k in (16, 64, 256):
        if k > min(a.shape) // 4:
            break
        q, _ = xp.linalg.qr(a @ rng.standard_normal((a.shape[1], k)).astype(a.dtype))
        b = q.T @ a
        if float(xp.linalg.norm(a - q @ b)) <= limit:
            return q, b
    return None


class Store:
    """Dataset on device: tensor-train cores batched by level, quantized, and raw blocks."""

    def __init__(self, xp, data, cfg):
        n, packed = 1 << cfg["block_bits"], []
        self.raw, self.quant, self.size = [], [], data.size
        for i in range(0, data.size, n):
            x = xp.asarray(np.asarray(data[i:i + n], dtype=np.float64))
            norm = float(xp.linalg.norm(x)) if x.size and bool(xp.isfinite(x).all()) else None
            cores = compress(xp, x, cfg, norm) if x.size == n and norm is not None else None
            if cores is not None:
                packed.append(cores)
                continue
            small = quantize(xp, x, cfg["tol"], norm) if norm is not None else None
            self.quant.append(small) if small else self.raw.append(x.astype(cfg["precision"]))
        self.blocks, self.levels = len(packed), []
        for level in zip(*packed):
            batch = xp.zeros((self.blocks, max(c.shape[0] for c in level), 2, max(c.shape[2] for c in level)),
                             cfg["precision"])
            for j, c in enumerate(level):
                batch[j, :c.shape[0], :, :c.shape[2]] = c
            self.levels.append(batch)

    @property
    def nbytes(self):
        return sum(a.nbytes for a in self.levels + self.raw) + sum(q.nbytes for q, _ in self.quant)

    def total(self, xp):
        result = sum(float(b.sum(dtype="float64")) for b in self.raw)
        result += sum(s * float(q.sum(dtype="int64")) for q, s in self.quant)
        if self.levels:
            v = xp.ones((self.blocks, 1), dtype="float64")
            for g in self.levels:
                v = xp.einsum("ci,cij->cj", v, g.sum(axis=2, dtype="float64"))
            result += float(v.sum())
        return result

    def sum_squares(self, xp):
        result = sum(float(xp.dot(b, b)) for b in self.raw)
        result += sum(s * s * float(xp.square(q.astype("float32")).sum(dtype="float64")) for q, s in self.quant)
        if self.levels:
            e = xp.ones((self.blocks, 1, 1), dtype=self.levels[0].dtype)
            for g in self.levels:
                e = xp.einsum("cjpk,cjpl->ckl", xp.einsum("cij,cipk->cjpk", e, g), g)
            result += float(e.sum())
        return result

    def steps(self):
        tt = sum(4 * self.blocks * (g.shape[1] ** 2 * g.shape[3] + g.shape[1] * g.shape[3] ** 2) for g in self.levels)
        return tt + 2 * (sum(b.size for b in self.raw) + sum(q.size for q, _ in self.quant))


def timed(xp, fn, repeats=5):
    fn()
    times = []
    for _ in range(repeats):
        sync(xp)
        t0 = time.perf_counter()
        result = fn()
        sync(xp)
        times.append(time.perf_counter() - t0)
    return result, sorted(times)[repeats // 2]


def demo(xp, cfg, blocks):
    n = blocks << cfg["block_bits"]
    t = np.linspace(0, 1, n)
    wave = np.sin(40 * np.pi * t) + 0.5 * np.sin(300 * np.pi * t)
    noisy = wave + 0.01 * np.random.default_rng(1).standard_normal(n)
    for name, data in (("Smooth wave", wave), ("Noisy signal", noisy)):
        plain = xp.asarray(data.astype(np.float32))
        exact, plain_t = timed(xp, lambda: float(xp.dot(plain, plain)))
        plain_b = plain.nbytes
        del plain
        t0 = time.perf_counter()
        store = Store(xp, data, cfg)
        sync(xp)
        build = time.perf_counter() - t0
        got, tt_t = timed(xp, lambda: store.sum_squares(xp))
        truth, gain = float(np.dot(data, data)), plain_t - tt_t
        print(f"\n{name}: {n:,} values, sum of squares\n"
              f"  memory      {plain_b / 1e6:10.3f} MB plain   {store.nbytes / 1e6:10.3f} MB compressed\n"
              f"  steps       {2 * n:13,} plain   {store.steps():13,} compressed "
              f"({100 * (1 - store.steps() / (2 * n)):.2f}% saved)\n"
              f"  time        {plain_t * 1e3:10.3f} ms plain   {tt_t * 1e3:10.3f} ms compressed\n"
              f"  rel. error  {abs(exact - truth) / truth:10.1e} plain   {abs(got - truth) / truth:10.1e} compressed\n"
              f"  compressing took {build:.2f} s; " +
              (f"pays off after {int(build / gain) + 1:,} repeat queries" if gain > 0 and store.levels
               else "no speed benefit for this data"))


def matrix_demo(xp, cfg, path, size):
    rng = np.random.default_rng(0)
    cases = [(path, np.load(path, allow_pickle=False).astype(np.float32))] if path else [
        ("Low-rank matrix", (rng.standard_normal((size, 12)) @ rng.standard_normal((12, size))).astype(np.float32)),
        ("Random matrix", rng.standard_normal((size, size)).astype(np.float32)),
    ]
    for name, host in cases:
        if host.ndim != 2:
            sys.exit("need a 2-D array")
        a, x = xp.asarray(host), xp.asarray(rng.standard_normal((host.shape[1], 64)).astype(np.float32))
        exact, plain_t = timed(xp, lambda: a @ x)
        t0 = time.perf_counter()
        pair = low_rank(xp, a, cfg["tol"])
        sync(xp)
        build = time.perf_counter() - t0
        print(f"\n{name}, {host.shape[0]} x {host.shape[1]}, times 64 vectors")
        if pair is None:
            print(f"  no low-rank form within tol={cfg['tol']}: use the plain GPU")
            continue
        q, b = pair
        got, fast_t = timed(xp, lambda: q @ (b @ x))
        plain, fast = 2 * host.size * 64, 2 * sum(host.shape) * q.shape[1] * 64
        print(f"  memory  {a.nbytes / 1e6:.2f} MB plain, {(q.nbytes + b.nbytes) / 1e6:.2f} MB low-rank\n"
              f"  steps   {plain:,} plain, {fast:,} low-rank ({100 * (1 - fast / plain):.1f}% saved)\n"
              f"  time    {plain_t * 1e3:.2f} ms plain, {fast_t * 1e3:.2f} ms low-rank\n"
              f"  error   {float(xp.linalg.norm(got - exact) / xp.linalg.norm(exact)):.1e}; compressing took {build:.2f} s")


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser(prog="mps_gpu.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info", help="show device and settings")
    c = sub.add_parser("config", help="change and save settings")
    for flag, kw in (("--device", {"choices": ["auto", "gpu", "cpu"]}),
                     ("--precision", {"choices": ["float32", "float64"]}),
                     ("--tol", {"type": float}), ("--max-rank", {"type": int}),
                     ("--block-bits", {"type": int, "choices": range(10, 25), "metavar": "10-24"}),
                     ("--vram-limit-gb", {"type": float})):
        c.add_argument(flag, **kw)
    sub.add_parser("demo", help="benchmark plain against compressed").add_argument("--blocks", type=int, default=32)
    r = sub.add_parser("run", help="load a .npy file and query it")
    r.add_argument("file")
    r.add_argument("--op", choices=["sum", "mean", "rms"], default="sum")
    m = sub.add_parser("matrix", help="low-rank matrix multiply benchmark")
    m.add_argument("file", nargs="?")
    m.add_argument("--size", type=int, default=4096)
    a = ap.parse_args()
    if a.cmd == "config":
        cfg.update({k: v for k, v in vars(a).items() if k in DEFAULTS and v is not None})
        if not 1e-6 <= cfg["tol"] < 1 or cfg["max_rank"] < 1:
            ap.error("need 1e-6 <= tol < 1 and max-rank >= 1")
        with open(CONFIG, "w") as f:
            json.dump(cfg, f, indent=2)
        return print(json.dumps(cfg, indent=2))
    xp = backend(cfg)
    if a.cmd == "info":
        if xp is not np:
            free, total = xp.cuda.Device().mem_info
            print(f"GPU: {xp.cuda.runtime.getDeviceProperties(0)['name'].decode()}, "
                  f"{free / 1e9:.1f} of {total / 1e9:.1f} GB free")
        return print(json.dumps(cfg, indent=2))
    if a.cmd == "demo":
        return demo(xp, cfg, a.blocks)
    if a.cmd == "matrix":
        return matrix_demo(xp, cfg, a.file, a.size)
    data = np.load(a.file, mmap_mode="r", allow_pickle=False).reshape(-1)
    if data.dtype.kind not in "fiu" or data.size == 0:
        sys.exit("need a non-empty real numeric array")
    store = Store(xp, data, cfg)
    ops = {"sum": lambda: store.total(xp), "mean": lambda: store.total(xp) / store.size,
           "rms": lambda: (store.sum_squares(xp) / store.size) ** 0.5}
    print(f"{a.op} = {ops[a.op]():.8g}\n{data.size:,} values held in {store.nbytes / 1e6:.3f} MB "
          f"({store.blocks} tensor-train, {len(store.quant)} quantized, {len(store.raw)} plain blocks)")


if __name__ == "__main__":
    try:
        main()
    except MemoryError:
        sys.exit("error: out of memory. Lower the data size or raise --vram-limit-gb.")
    except (OSError, ValueError) as e:
        sys.exit(f"error: {e}")
```

</details>

<details>
<summary><b>mps_daemon.py</b> (281 lines — click to open)</summary>

```python
#!/usr/bin/env python3
"""MPS-RAM background daemon: folder watcher + localhost compressed RAM cache for local AI."""
import argparse
import io
import json
import os
import re
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from mps_ram import compress, save

KEY_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
DEFAULT_PORT = 8765
DEFAULT_MAX_MB = 512
MAX_BODY_BYTES = 128 * 1024 * 1024


class CompressedCache:
    """Thread-safe in-memory store holding MPS-RAM Packed arrays."""

    def __init__(self, max_bytes):
        self.max_bytes = max_bytes
        self.lock = threading.Lock()
        self.items = {}  # key -> (packed, orig_nbytes, created_at)
        self.used_bytes = 0

    def put(self, key, arr, tol=0.0):
        packed = compress(arr, tol)
        new_bytes = packed.nbytes
        if new_bytes > self.max_bytes:
            raise ValueError(f"compressed item ({new_bytes} B) exceeds cache limit ({self.max_bytes} B)")
        with self.lock:
            old = self.items.pop(key, None)
            if old is not None:
                self.used_bytes -= old[0].nbytes
            # Evict oldest entries until the new compressed array fits
            while self.used_bytes + new_bytes > self.max_bytes and self.items:
                oldest_key = next(iter(self.items))
                evicted = self.items.pop(oldest_key)
                self.used_bytes -= evicted[0].nbytes
            self.items[key] = (packed, arr.nbytes, time.time())
            self.used_bytes += new_bytes
        return {
            "key": key,
            "dtype": packed.dtype.str,
            "shape": list(packed.shape),
            "orig_bytes": arr.nbytes,
            "packed_bytes": new_bytes,
            "ratio": round(arr.nbytes / new_bytes, 2) if new_bytes else 1.0,
            "methods": packed.methods,
        }

    def get(self, key):
        with self.lock:
            entry = self.items.get(key)
            if entry is None:
                return None
            packed = entry[0]
        return packed.restore()

    def delete(self, key):
        with self.lock:
            entry = self.items.pop(key, None)
            if entry is None:
                return False
            self.used_bytes -= entry[0].nbytes
            return True

    def stats(self):
        with self.lock:
            entries = [
                {
                    "key": k,
                    "shape": list(p.shape),
                    "dtype": p.dtype.str,
                    "orig_bytes": orig,
                    "packed_bytes": p.nbytes,
                    "methods": p.methods,
                }
                for k, (p, orig, _) in self.items.items()
            ]
            orig_total = sum(e["orig_bytes"] for e in entries)
            return {
                "items": len(entries),
                "orig_bytes": orig_total,
                "packed_bytes": self.used_bytes,
                "max_bytes": self.max_bytes,
                "saved_bytes": max(0, orig_total - self.used_bytes),
                "entries": entries,
            }


def watch_loop(watch_dir, tol, interval, stop_event):
    """Watch a folder and auto-compress newly added .npy files into .mpsr archives."""
    watch_path = Path(watch_dir).expanduser().resolve()
    watch_path.mkdir(parents=True, exist_ok=True)
    seen = {}  # filename -> (size, mtime_ns)

    while not stop_event.is_set():
        try:
            for item in watch_path.iterdir():
                if not item.is_file() or item.is_symlink():
                    continue
                if item.suffix.lower() != ".npy" or item.name.endswith(".tmp"):
                    continue
                st = item.stat()
                sig = (st.st_size, st.st_mtime_ns)
                out_path = item.with_suffix(item.suffix + ".mpsr")
                if seen.get(item.name) == sig and out_path.exists():
                    continue
                # Skip tiny/incomplete writes that are still changing
                if st.st_size == 0:
                    continue
                time.sleep(0.15)
                if item.stat().st_size != st.st_size:
                    continue
                try:
                    arr = np.load(item, allow_pickle=False)
                    packed = compress(arr, tol)
                    save(packed, out_path, npy=True)
                    seen[item.name] = sig
                    ratio = arr.nbytes / packed.nbytes if packed.nbytes else 1.0
                    print(
                        f"[watch] {item.name}: {arr.nbytes:,} -> {packed.nbytes:,} B "
                        f"({ratio:.1f}x, {packed.methods})",
                        flush=True,
                    )
                except Exception as exc:
                    seen[item.name] = sig
                    print(f"[watch] skipped {item.name}: {exc}", flush=True)
        except Exception as exc:
            print(f"[watch] error: {exc}", flush=True)
        stop_event.wait(interval)


def make_handler(cache, default_tol, watch_dir):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return  # keep background logs quiet

        def _send_json(self, code, payload):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_body(self):
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return None, "invalid Content-Length"
            if length <= 0 or length > MAX_BODY_BYTES:
                return None, f"payload must be 1..{MAX_BODY_BYTES} bytes"
            return self.rfile.read(length), None

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/health"):
                info = cache.stats()
                return self._send_json(
                    200,
                    {
                        "status": "ok",
                        "watch_dir": str(watch_dir),
                        "default_tol": default_tol,
                        "items": info["items"],
                        "orig_bytes": info["orig_bytes"],
                        "packed_bytes": info["packed_bytes"],
                        "saved_bytes": info["saved_bytes"],
                        "max_bytes": info["max_bytes"],
                    },
                )
            if parsed.path == "/list":
                return self._send_json(200, cache.stats())
            if parsed.path.startswith("/get/"):
                key = parsed.path[len("/get/"):]
                if not KEY_RE.match(key):
                    return self._send_json(400, {"error": "invalid key"})
                arr = cache.get(key)
                if arr is None:
                    return self._send_json(404, {"error": "not found"})
                buf = io.BytesIO()
                np.save(buf, arr, allow_pickle=False)
                raw = buf.getvalue()
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            return self._send_json(404, {"error": "unknown endpoint"})

        def do_POST(self):
            parsed = urlparse(self.path)
            if not parsed.path.startswith("/put/"):
                return self._send_json(404, {"error": "unknown endpoint"})
            key = parsed.path[len("/put/"):]
            if not KEY_RE.match(key):
                return self._send_json(400, {"error": "invalid key"})
            qs = parse_qs(parsed.query)
            try:
                tol = float(qs.get("tol", [default_tol])[0])
            except ValueError:
                return self._send_json(400, {"error": "invalid tol"})
            if not 0.0 <= tol < 1.0:
                return self._send_json(400, {"error": "tol must be >= 0 and < 1"})
            raw, err = self._read_body()
            if err:
                return self._send_json(400, {"error": err})
            try:
                arr = np.load(io.BytesIO(raw), allow_pickle=False)
                meta = cache.put(key, arr, tol)
                return self._send_json(200, meta)
            except Exception as exc:
                return self._send_json(400, {"error": str(exc)})

        def do_DELETE(self):
            parsed = urlparse(self.path)
            if not parsed.path.startswith("/del/"):
                return self._send_json(404, {"error": "unknown endpoint"})
            key = parsed.path[len("/del/"):]
            if not KEY_RE.match(key):
                return self._send_json(400, {"error": "invalid key"})
            if not cache.delete(key):
                return self._send_json(404, {"error": "not found"})
            return self._send_json(200, {"deleted": key})

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1", help="listen host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"listen port (default: {DEFAULT_PORT})")
    ap.add_argument("--watch", default=str(Path.home() / ".mps-ram" / "watch"), help="folder to auto-compress .npy files")
    ap.add_argument("--tol", type=float, default=1e-4, help="default relative L2 tolerance (default: 1e-4)")
    ap.add_argument("--interval", type=float, default=2.0, help="watch poll interval in seconds (default: 2.0)")
    ap.add_argument("--max-mb", type=int, default=DEFAULT_MAX_MB, help=f"RAM cache budget in MB (default: {DEFAULT_MAX_MB})")
    args = ap.parse_args()

    if not 0.0 <= args.tol < 1.0:
        ap.error("--tol must be at least 0 and below 1")
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        ap.error("--host must remain loopback (127.0.0.1 / localhost / ::1) for local safety")

    stop_event = threading.Event()
    cache = CompressedCache(args.max_mb * 1024 * 1024)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(cache, args.tol, args.watch))

    def shutdown(_signum, _frame):
        stop_event.set()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    watcher = threading.Thread(target=watch_loop, args=(args.watch, args.tol, args.interval, stop_event), daemon=True)
    watcher.start()
    print(f"mps-ram daemon listening on http://{args.host}:{args.port} (watching {args.watch})", flush=True)
    try:
        server.serve_forever()
    finally:
        stop_event.set()
        server.server_close()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.exit(f"error: {exc}")
```

</details>

<details>
<summary><b>mps_cache.py</b> (34 lines — click to open)</summary>

```python
"""Tiny client for the local MPS-RAM daemon (no extra packages beyond numpy)."""
import io
import json
import urllib.request

import numpy as np

DEFAULT_URL = "http://127.0.0.1:8765"


def put(key, arr, tol=1e-4, url=DEFAULT_URL):
    """Store a numpy array compressed in the local MPS-RAM daemon."""
    buf = io.BytesIO()
    np.save(buf, np.asarray(arr), allow_pickle=False)
    req = urllib.request.Request(
        f"{url}/put/{key}?tol={tol}",
        data=buf.getvalue(),
        method="POST",
        headers={"Content-Type": "application/octet-stream"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())


def get(key, url=DEFAULT_URL):
    """Fetch and restore a numpy array from the local MPS-RAM daemon."""
    with urllib.request.urlopen(f"{url}/get/{key}", timeout=30) as resp:
        return np.load(io.BytesIO(resp.read()), allow_pickle=False)


def stats(url=DEFAULT_URL):
    """Return memory savings summary from the daemon."""
    with urllib.request.urlopen(f"{url}/health", timeout=5) as resp:
        return json.loads(resp.read())
```

</details>

<details>
<summary><b>install.sh</b> (108 lines — click to open)</summary>

```bash
#!/usr/bin/env bash
# MPS-RAM installer for macOS (launchd LaunchAgent) and Linux (systemd --user).
set -euo pipefail

APP_HOME="${MPS_RAM_HOME:-$HOME/.mps-ram}"
APP_DIR="$APP_HOME/app"
VENV_DIR="$APP_HOME/venv"
WATCH_DIR="$APP_HOME/watch"
LOG_DIR="$APP_HOME/logs"
PORT="${MPS_RAM_PORT:-8765}"
TOL="${MPS_RAM_TOL:-1e-4}"
MAX_MB="${MPS_RAM_MAX_MB:-512}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "Installing MPS-RAM into $APP_HOME..."

if ! command -v python3 >/dev/null 2>&1; then
  echo "error: python3 (3.9+) is required. Install it and re-run." >&2
  exit 1
fi

for f in mps_ram.py mps_daemon.py mps_cache.py; do
  if [[ ! -f "$SCRIPT_DIR/$f" ]]; then
    echo "error: missing $f next to install.sh" >&2
    exit 1
  fi
done

mkdir -p "$APP_DIR" "$WATCH_DIR" "$LOG_DIR"
cp "$SCRIPT_DIR/mps_ram.py" "$SCRIPT_DIR/mps_daemon.py" "$SCRIPT_DIR/mps_cache.py" "$APP_DIR/"
chmod +x "$APP_DIR/mps_ram.py" "$APP_DIR/mps_daemon.py"

if [[ ! -d "$VENV_DIR" ]]; then
  python3 -m venv "$VENV_DIR"
fi
"$VENV_DIR/bin/pip" install --quiet --upgrade pip numpy

OS="$(uname -s)"
if [[ "$OS" == "Darwin" ]]; then
  PLIST_DIR="$HOME/Library/LaunchAgents"
  PLIST="$PLIST_DIR/com.mpsram.daemon.plist"
  mkdir -p "$PLIST_DIR"
  cat >"$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>com.mpsram.daemon</string>
  <key>ProgramArguments</key>
  <array>
    <string>$VENV_DIR/bin/python</string>
    <string>$APP_DIR/mps_daemon.py</string>
    <string>--port</string><string>$PORT</string>
    <string>--watch</string><string>$WATCH_DIR</string>
    <string>--tol</string><string>$TOL</string>
    <string>--max-mb</string><string>$MAX_MB</string>
  </array>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>StandardOutPath</key><string>$LOG_DIR/daemon.log</string>
  <key>StandardErrorPath</key><string>$LOG_DIR/daemon.err</string>
</dict>
</plist>
EOF
  launchctl bootout "gui/$(id -u)" "$PLIST" >/dev/null 2>&1 || true
  launchctl bootstrap "gui/$(id -u)" "$PLIST"
  echo "macOS LaunchAgent installed and started: $PLIST"
elif [[ "$OS" == "Linux" ]]; then
  UNIT_DIR="$HOME/.config/systemd/user"
  UNIT="$UNIT_DIR/mps-ram.service"
  mkdir -p "$UNIT_DIR"
  cat >"$UNIT" <<EOF
[Unit]
Description=MPS-RAM background compression watcher and local AI cache
After=default.target

[Service]
Type=simple
ExecStart=$VENV_DIR/bin/python $APP_DIR/mps_daemon.py --port $PORT --watch $WATCH_DIR --tol $TOL --max-mb $MAX_MB
Restart=on-failure
RestartSec=3

[Install]
WantedBy=default.target
EOF
  if command -v systemctl >/dev/null 2>&1; then
    systemctl --user daemon-reload
    systemctl --user enable --now mps-ram.service
    echo "Linux systemd user service enabled and started: $UNIT"
  else
    nohup "$VENV_DIR/bin/python" "$APP_DIR/mps_daemon.py" \
      --port "$PORT" --watch "$WATCH_DIR" --tol "$TOL" --max-mb "$MAX_MB" \
      >"$LOG_DIR/daemon.log" 2>&1 &
    echo "systemd not found; started in background (PID $!). Logs: $LOG_DIR/daemon.log"
  fi
else
  echo "error: unsupported OS '$OS'. Use install.ps1 on Windows." >&2
  exit 1
fi

echo ""
echo "Ready."
echo "  Health check : http://127.0.0.1:$PORT/health"
echo "  Watch folder : $WATCH_DIR (drop .npy files to auto-compress to .mpsr)"
echo "  CLI          : $VENV_DIR/bin/python $APP_DIR/mps_ram.py --help"
echo ""
echo "Note: MPS-RAM runs in user space to compress watched .npy files and serve"
echo "local AI/Python tensor caches. It does not compress memory inside other apps."
```

</details>

<details>
<summary><b>uninstall.sh</b> (32 lines — click to open)</summary>

```bash
#!/usr/bin/env bash
# Uninstall the MPS-RAM background service on macOS or Linux.
set -euo pipefail

APP_HOME="${MPS_RAM_HOME:-$HOME/.mps-ram}"
OS="$(uname -s)"

if [[ "$OS" == "Darwin" ]]; then
  PLIST="$HOME/Library/LaunchAgents/com.mpsram.daemon.plist"
  if [[ -f "$PLIST" ]]; then
    launchctl bootout "gui/$(id -u)" "$PLIST" >/dev/null 2>&1 || true
    rm -f "$PLIST"
    echo "Removed macOS LaunchAgent."
  fi
elif [[ "$OS" == "Linux" ]]; then
  UNIT="$HOME/.config/systemd/user/mps-ram.service"
  if command -v systemctl >/dev/null 2>&1 && [[ -f "$UNIT" ]]; then
    systemctl --user disable --now mps-ram.service >/dev/null 2>&1 || true
  fi
  if [[ -f "$UNIT" ]]; then
    rm -f "$UNIT"
    command -v systemctl >/dev/null 2>&1 && systemctl --user daemon-reload || true
    echo "Removed Linux systemd user service."
  fi
fi

if [[ "${1:-}" == "--purge" ]]; then
  rm -rf "$APP_HOME"
  echo "Deleted $APP_HOME"
else
  echo "Kept $APP_HOME (pass --purge to remove venv, scripts, and watched files)."
fi
```

</details>

<details>
<summary><b>install.ps1</b> (64 lines — click to open)</summary>

```powershell
# MPS-RAM installer for Windows (PowerShell 5.1+ / 7+).
# Installs into %LOCALAPPDATA%\mps-ram and registers a logon Scheduled Task.
param(
  [int]$Port = 8765,
  [double]$Tol = 0.0001,
  [int]$MaxMB = 512,
  [string]$HomeDir = (Join-Path $env:LOCALAPPDATA "mps-ram")
)

$ErrorActionPreference = "Stop"
$AppDir   = Join-Path $HomeDir "app"
$VenvDir  = Join-Path $HomeDir "venv"
$WatchDir = Join-Path $HomeDir "watch"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "Installing MPS-RAM into $HomeDir..."

$Python = Get-Command python -ErrorAction SilentlyContinue
if (-not $Python) { $Python = Get-Command py -ErrorAction SilentlyContinue }
if (-not $Python) {
  throw "Python 3.9+ was not found on PATH. Install it from python.org first."
}

foreach ($f in @("mps_ram.py", "mps_daemon.py", "mps_cache.py")) {
  if (-not (Test-Path (Join-Path $ScriptDir $f))) {
    throw "Missing $f next to install.ps1"
  }
}

New-Item -ItemType Directory -Force -Path $AppDir, $WatchDir | Out-Null
Copy-Item (Join-Path $ScriptDir "mps_ram.py") $AppDir -Force
Copy-Item (Join-Path $ScriptDir "mps_daemon.py") $AppDir -Force
Copy-Item (Join-Path $ScriptDir "mps_cache.py") $AppDir -Force

if (-not (Test-Path $VenvDir)) {
  & $Python.Source -m venv $VenvDir
}
$VenvPy  = Join-Path $VenvDir "Scripts\python.exe"
$VenvPyw = Join-Path $VenvDir "Scripts\pythonw.exe"
$VenvPip = Join-Path $VenvDir "Scripts\pip.exe"
& $VenvPip install --quiet --upgrade pip numpy

$DaemonPath = Join-Path $AppDir "mps_daemon.py"
$Args = "`"$DaemonPath`" --port $Port --watch `"$WatchDir`" --tol $Tol --max-mb $MaxMB"
$Runner = if (Test-Path $VenvPyw) { $VenvPyw } else { $VenvPy }

$TaskName = "MPS-RAM-Daemon"
$Action   = New-ScheduledTaskAction -Execute $Runner -Argument $Args
$Trigger  = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$Settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)

Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Trigger -Settings $Settings -Description "MPS-RAM background compression watcher and local AI cache" | Out-Null
Start-ScheduledTask -TaskName $TaskName

Write-Host ""
Write-Host "Ready."
Write-Host "  Scheduled Task : $TaskName (starts automatically at logon)"
Write-Host "  Health check   : http://127.0.0.1:$Port/health"
Write-Host "  Watch folder   : $WatchDir (drop .npy files to auto-compress to .mpsr)"
Write-Host "  CLI            : $VenvPy $AppDir\mps_ram.py --help"
Write-Host ""
Write-Host "Note: MPS-RAM runs in user space to compress watched .npy files and serve"
Write-Host "local AI/Python tensor caches. It does not compress memory inside other apps."
```

</details>

<details>
<summary><b>uninstall.ps1</b> (23 lines — click to open)</summary>

```powershell
# Uninstall the MPS-RAM Windows Scheduled Task.
param(
  [switch]$Purge,
  [string]$HomeDir = (Join-Path $env:LOCALAPPDATA "mps-ram")
)

$ErrorActionPreference = "Stop"
$TaskName = "MPS-RAM-Daemon"

if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
  Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
  Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
  Write-Host "Removed Windows Scheduled Task '$TaskName'."
} else {
  Write-Host "Task '$TaskName' was not registered."
}

if ($Purge -and (Test-Path $HomeDir)) {
  Remove-Item -Recurse -Force $HomeDir
  Write-Host "Deleted $HomeDir"
} else {
  Write-Host "Kept $HomeDir (pass -Purge to remove venv, scripts, and watched files)."
}
```

</details>

<details>
<summary><b>test_mps_ram.py</b> (124 lines — click to open)</summary>

```python
import os
import tempfile
import unittest

import numpy as np

from mps_ram import compress, from_bytes, load, protect, recover, save, to_bytes


class CoreTests(unittest.TestCase):
    def test_random_bytes_are_exact(self):
        x = np.random.default_rng(0).integers(0, 256, 100_000, dtype=np.uint8)
        np.testing.assert_array_equal(compress(x).restore(), x)

    def test_smooth_wave_shrinks_within_tolerance(self):
        x = np.sin(np.linspace(0, 100, 1 << 18))
        p = compress(x, 1e-4)
        self.assertLessEqual(np.linalg.norm(p.restore() - x) / np.linalg.norm(x), 1e-4)
        self.assertGreater(x.nbytes / p.nbytes, 100)

    def test_save_and_load(self):
        x = np.sin(np.linspace(0, 10, 3000)).reshape(30, 100)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "a.mpsr")
            for tol in (0, 1e-4):
                save(compress(x, tol), path)
                np.testing.assert_allclose(load(path)[0].restore(), x, atol=1e-2)

    def test_extreme_magnitudes(self):
        wave = 2 + np.sin(np.linspace(0, 10, 4096))
        for v in (1e200, 1e-200):
            x = v * wave
            np.testing.assert_allclose(compress(x, 1e-4).restore(), x, rtol=1e-3, atol=0)

    def test_damaged_blocks_are_rejected(self):
        p = compress(np.arange(10.0))
        p.blocks = []
        with self.assertRaises(ValueError):
            p.restore()
        p.blocks = [("raw", np.arange(20.0), 20)]
        with self.assertRaises(ValueError):
            p.restore()

    def test_noisy_data_shrinks_within_tolerance(self):
        for dtype in (np.float32, np.float64):
            x = np.random.default_rng(2).random(200_000).astype(dtype)
            p = compress(x, 1e-4)
            wide = x.astype(np.float64)
            self.assertLessEqual(np.linalg.norm(p.restore() - wide) / np.linalg.norm(wide), 1e-4)
            self.assertGreater(x.nbytes / p.nbytes, 1.8)
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "q")
                save(p, path)
                np.testing.assert_array_equal(load(path)[0].restore(), p.restore())

    def test_read_and_total_without_restoring(self):
        x = np.sin(np.linspace(0, 50, (1 << 20) + 5000))
        for tol in (0, 1e-4):
            p = compress(x, tol, workers=2)
            np.testing.assert_allclose(p.read(1048000, 1049000), x[1048000:1049000], atol=1e-3)
            self.assertAlmostEqual(p.total(), x.sum(), delta=1e-3 * np.abs(x).sum())

    def test_every_value_is_within_the_limit(self):
        rng = np.random.default_rng(3)
        x = np.concatenate([rng.normal(0, 1e4, 3000), rng.normal(0, 1e-3, 3000), np.zeros(10)])
        rng.shuffle(x)
        y = compress(x, 1e-3).restore()
        self.assertTrue(np.all(np.abs(y - x) <= 1e-3 * np.abs(x)))

    def test_block_error_mode_and_tight_tol(self):
        x = np.sin(np.linspace(0, 50, 7777))
        for tol in (1e-2, 1e-5, 1e-8):
            p = compress(x, tol, per_value=False)
            self.assertLessEqual(np.linalg.norm(p.restore() - x) / np.linalg.norm(x), tol)

    def test_ecc_repairs_a_burst_and_a_header_bit(self):
        data = np.random.default_rng(4).integers(0, 256, 20000, dtype=np.uint8).tobytes()
        blob = bytearray(protect(data))
        blob[5000:5100] = bytes(100)
        blob[7] ^= 1
        self.assertEqual(recover(bytes(blob))[0], data)

    def test_ecc_survives_losing_the_start_of_the_file(self):
        data = bytes(range(256)) * 100
        blob = bytearray(protect(data))
        blob[:200] = bytes(200)
        self.assertEqual(recover(bytes(blob))[0], data)

    def test_ecc_reports_heavy_damage(self):
        blob = bytearray(protect(b"x" * 1000))
        blob[100:900] = bytes(800)
        with self.assertRaises(ValueError):
            recover(bytes(blob))

    def test_to_bytes_from_bytes_with_ecc(self):
        x = np.sin(np.linspace(0, 20, 4096))
        p = compress(x, 1e-4)
        blob = bytearray(to_bytes(p, ecc=True))
        blob[120] ^= 0xFF
        p2, was_npy = from_bytes(bytes(blob))
        self.assertTrue(was_npy)
        np.testing.assert_array_equal(p2.restore(), p.restore())

    def test_empty_single_and_constant_arrays(self):
        for arr in (np.empty(0, float), np.array([42.25]), np.zeros(8000), np.full(8000, -3.5)):
            for tol in (0.0, 1e-4):
                np.testing.assert_array_equal(compress(arr, tol).restore(), arr)

    def test_non_finite_and_non_float_dtypes(self):
        special = np.array([1.0, np.nan, np.inf, -np.inf, 0.0, -0.0, -42.5])
        np.testing.assert_array_equal(compress(special, 1e-4).restore(), special)
        for arr in (np.arange(-50, 50, dtype=np.int32), np.array([True, False, True]), np.array([1 + 2j, 3 - 4j])):
            np.testing.assert_array_equal(compress(arr, 1e-3).restore(), arr)

    def test_non_numeric_and_bad_tol_rejected(self):
        with self.assertRaises(ValueError):
            compress(np.array(["a", "b"]))
        for bad in (-0.1, 1.0, float("nan")):
            with self.assertRaises(ValueError):
                compress(np.array([1.0, 2.0]), bad)


if __name__ == "__main__":
    unittest.main()
```

</details>

<details>
<summary><b>test_mps_gpu.py</b> (35 lines — click to open)</summary>

```python
import unittest

import numpy as np

from mps_gpu import DEFAULTS, Store, low_rank


class GpuCodeTests(unittest.TestCase):   # runs the GPU code on the CPU backend
    def test_store_matches_numpy(self):
        cfg = dict(DEFAULTS, block_bits=12)
        wave = np.sin(np.linspace(0, 30, 1 << 14))
        noisy = wave + 0.01 * np.random.default_rng(0).standard_normal(wave.size)
        for x in (wave, noisy):
            s = Store(np, x, cfg)
            self.assertLess(s.nbytes, x.astype(np.float32).nbytes)
            self.assertAlmostEqual(s.sum_squares(np) / np.dot(x, x), 1, delta=1e-3)
            self.assertAlmostEqual(s.total(np), x.sum(), delta=1e-4 * np.abs(x).sum())

    def test_zero_block_compresses(self):
        cfg = dict(DEFAULTS, block_bits=12)
        zeros = np.zeros(1 << 13, dtype=np.float64)
        s = Store(np, zeros, cfg)
        self.assertLess(s.nbytes, zeros.astype(np.float32).nbytes // 10)
        self.assertEqual(s.total(np), 0.0)
        self.assertEqual(s.sum_squares(np), 0.0)

    def test_low_rank(self):
        rng = np.random.default_rng(0)
        a = (rng.standard_normal((200, 4)) @ rng.standard_normal((4, 300))).astype(np.float32)
        q, b = low_rank(np, a, 1e-4)
        self.assertLess(np.linalg.norm(q @ b - a) / np.linalg.norm(a), 1e-3)


if __name__ == "__main__":
    unittest.main()
```

</details>

<details>
<summary><b>benchmark.py</b> (33 lines — click to open)</summary>

```python
"""Benchmark MPS-RAM compression ratio, speed, and peak extra memory."""
import sys, time, tracemalloc, zlib
import numpy as np

compress = __import__(sys.argv[1] if len(sys.argv) > 1 else "mps_ram").compress

n = 1 << 21
t = np.linspace(0, 1, n)
rng = np.random.default_rng(1)
wave = np.sin(40 * np.pi * t) + 0.5 * np.sin(300 * np.pi * t)
cases = {
    "Smooth wave": wave,
    "Decay curve": np.exp(-5 * t) * np.cos(100 * t),
    "Noisy signal": wave + 0.01 * rng.standard_normal(n),
    "Random numbers": rng.random(n),
}

print("| Data (16.8 MB) | mps-ram | zlib (exact) | Compress | Restore | Error | Extra mem |")
print("|---|---|---|---|---|---|---|")
for name, x in cases.items():
    a = time.perf_counter()
    p = compress(x, 1e-4)
    b = time.perf_counter()
    y = p.restore()
    c = time.perf_counter()
    err = np.linalg.norm(y - x) / np.linalg.norm(x)
    tracemalloc.start()
    compress(x, 1e-4)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    z = len(zlib.compress(x.tobytes(), 6))
    print(f"| {name} | {p.nbytes / 1e6:.3f} MB | {z / 1e6:.1f} MB | "
          f"{b - a:.3f} s | {c - b:.3f} s | {err:.1e} | {peak / 1e6:.0f} MB |")
```

</details>

<details>
<summary><b>real_benchmark.py</b> (122 lines — click to open)</summary>

```python
"""Benchmarks on real public sample files. Run next to mps_ram.py and mps_gpu.py.
Needs: pip install numpy matplotlib scikit-learn zfpy"""
import glob
import gzip
import lzma
import os
import sysconfig
import time
import zlib

import matplotlib
import numpy as np
from sklearn.datasets import load_breast_cancer, load_sample_image

from mps_gpu import low_rank
from mps_ram import compress, from_bytes, protect, recover, to_bytes

try:
    import zfpy
except ImportError:
    zfpy = None

S = os.path.join(matplotlib.get_data_path(), "sample_data")
TOL = 1e-4


def datasets():
    dem = np.load(f"{S}/jacksboro_fault_dem.npz")["elevation"]
    goog = np.load(f"{S}/goog.npz", allow_pickle=True)["price_data"]
    src = b"".join(open(f, "rb").read() for f in sorted(glob.glob(sysconfig.get_path("stdlib") + "/*.py")))
    so = max(glob.glob(os.path.dirname(np.__file__) + "/**/*.so", recursive=True), key=os.path.getsize)
    return {
        "Elevation map": dem,
        "Elevation map as float32": dem.astype(np.float32),
        "Sea and land topography": np.load(f"{S}/topobathy.npz")["topo"],
        "EEG recording": np.fromfile(f"{S}/eeg.dat", float),
        "Membrane voltage": np.fromfile(f"{S}/membrane.dat", np.float32),
        "Stock prices": np.stack([goog[k] for k in ("open", "high", "low", "close")]).astype(float),
        "Medical measurements": load_breast_cancer().data,
        "MRI slice": np.frombuffer(gzip.open(f"{S}/s1045.ima.gz").read(), np.uint16),
        "Photo": load_sample_image("china.jpg"),
        "Python source code": np.frombuffer(src, np.uint8),
        "Program binary": np.fromfile(so, np.uint8),
    }


def zfp_size(x):
    """zfp at the loosest tolerance that gives the same error limit."""
    if zfpy is None or x.dtype.kind != "f":
        return None
    x = np.ascontiguousarray(x)
    limit, t = TOL * np.linalg.norm(x.astype(float)), float(np.ptp(x))
    for _ in range(80):
        blob = zfpy.compress_numpy(x, tolerance=t)
        if np.linalg.norm(zfpy.decompress_numpy(blob).astype(float) - x) <= limit:
            return len(blob)
        t /= 1.3


def times(n, size):
    return f"{n / size:.1f}x" if size else "-"


def tensor_train(p):
    return any(k == "mps" or (k == "pv" and d[8:9] == b"T") for k, d, _ in p.blocks)


def survives(blob, original):
    try:
        return from_bytes(bytes(blob))[0].restore().tobytes() == original
    except Exception:
        return False


print("| Real data | Size | Per value (safe) | Worst value | Per block | Over 1% off, per block "
      "| zlib | lzma | zfp | Compress | Restore |")
print("|" + "---|" * 11)
wins = []
for name, x in datasets().items():
    tol = TOL if x.dtype.kind == "f" else 0
    a = time.perf_counter(); p = compress(x, tol)
    b = time.perf_counter(); y = p.restore(); c = time.perf_counter()
    q = compress(x, tol, per_value=False)
    wide = x.astype(float); nz = wide != 0
    worst = np.max(np.abs(y.astype(float) - wide)[nz] / np.abs(wide)[nz], initial=0)
    off = np.mean(np.abs(q.restore().astype(float) - wide)[nz] > 0.01 * np.abs(wide)[nz])
    if tensor_train(p) or tensor_train(q):
        wins.append(name)
    raw, z = x.tobytes(), zfp_size(x)
    print(f"| {name} | {x.nbytes / 1e3:,.0f} KB | **{x.nbytes / p.nbytes:.1f}x** | "
          f"{'exact' if worst == 0 else f'{worst:.1e}'} | {x.nbytes / q.nbytes:.1f}x | {100 * off:.1f}% | "
          f"{x.nbytes / len(zlib.compress(raw, 6)):.1f}x | {x.nbytes / len(lzma.compress(raw)):.1f}x | "
          f"{f'{x.nbytes / z:.1f}x' if z else '-'} | {(b - a) * 1e3:.0f} ms | {(c - b) * 1e3:.0f} ms |")
print(f"\nTensor trains were chosen for: {', '.join(wins) or 'none of these'}.")

so = datasets()["Program binary"]
plain = to_bytes(compress(so), npy=False)
t0 = time.perf_counter(); blob = protect(plain)
t1 = time.perf_counter(); recover(blob); t2 = time.perf_counter()
mb = len(plain) / 1e6
print(f"\n### Error correction, damage tests\n\nOn a {mb:.1f} MB compressed file the code adds "
      f"{100 * (len(blob) / len(plain) - 1):.1f}%, protects at {mb / (t1 - t0):.0f} MB/s and checks at "
      f"{mb / (t2 - t1):.0f} MB/s.\n")
print("| Random damage | Unprotected: recovered | Protected: recovered |\n|---|---|---|")
rng = np.random.default_rng(0)
for label, flips, burst in [("1 flipped bit", 1, 0), ("10 flipped bits", 10, 0), ("100 flipped bits", 100, 0),
                            ("1,000 flipped bits", 1000, 0), ("1 KB burst", 0, 1000),
                            ("40 KB burst", 0, 40000), ("100 KB burst", 0, 100000)]:
    scores = []
    for source in (plain, blob):
        good = 0
        for _ in range(20):
            d = bytearray(source)
            if flips:
                for pos in rng.choice(len(d) * 8, flips, replace=False):
                    d[pos // 8] ^= 1 << int(pos % 8)
            else:
                start = int(rng.integers(0, len(d) - burst))
                d[start:start + burst] = rng.bytes(burst)
            good += survives(d, so.tobytes())
        scores.append(good)
    print(f"| {label} | {scores[0]} of 20 | {scores[1]} of 20 |")
```

</details>

## License

MIT License
