# MPS ram &  GPU
 
Fit more data into memory. Two free command-line tools:
 
| Tool | What it does |
|---|---|
| `mps_ram.py` | Compresses numeric data and files, and reads or sums it without restoring everything |
| `mps_gpu.py` | Holds data compressed in NVIDIA GPU memory and computes on it |
 
They use **tensor trains** (Matrix Product States), a technique used to simulate quantum systems,
plus standard methods: quantization, zlib and randomized low-rank factors. Everything runs on
ordinary hardware. There is no quantum speed-up, and the gains depend on your data.
It also offers a **per-value error limit** and **error-correcting code**.
On real sample files, the savings came from the standard methods, not tensor trains.
 
## Setup, step by step
 
1. Install Python 3.9 or newer. On Ubuntu / WSL: `sudo apt update && sudo apt install python3 python3-venv python3-pip git`
2. Get the code and enter the folder:
 
```bash
git clone https://github.com/quantumguyquc/MPS-ram.git
cd MPS-ram
```
 
If the folder holds only this README, create the files under [Source code](#source-code) in it first.
 
3. Create an environment and install numpy.
 
macOS / Linux / WSL:
 
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy
```
 
Windows (Command Prompt):
 
```bat
py -m venv .venv
.venv\Scripts\activate.bat
pip install numpy
```
 
4. Try it:
 
```bash
python mps_ram.py demo
python mps_gpu.py demo
python mps_gpu.py matrix
python -m unittest -v
```
 
## NVIDIA GPU setup (optional)
 
Install the NVIDIA driver. With WSL2, install it on Windows only, not inside Linux. Then:
 
```bash
pip install "cupy-cuda12x[ctk]"
python mps_gpu.py info
```
 
Without a GPU, `mps_gpu.py` runs on the CPU.
 
## Using mps_ram.py
 
```bash
python mps_ram.py compress data.npy --tol 1e-4    # leave out --tol for an exact copy
python mps_ram.py stats data.npy.mpsr             # sum and mean, no restore
python mps_ram.py restore data.npy.mpsr -o out.npy
```
 
Files other than `.npy` are always kept exact. In your own program:
 
```python
import numpy as np
from mps_ram import compress
 
packed = compress(np.sin(np.linspace(0, 100, 5_000_000)), tol=1e-4)
print(packed.nbytes)              # bytes held in RAM
print(packed.total())             # sum, one block at a time
print(packed.read(1000, 1010))    # unpacks only the block it needs
full = packed.restore()
```
 
## Error limits and error correction
 
With `--tol`, **every value** is now within that fraction of its original. Values are approximated,
and any that miss the limit are stored exactly. `--block-error` gives the old, smaller but less
accurate mode, where the limit covers a block of about a million values as a whole. In the medical data below, 65% of values came back more than 1% off in that mode.
 
`--ecc` protects a compressed file against flipped bits (Hamming 72,64, the scheme family used by
ECC memory), with a checksum to catch damage it cannot repair:
 
```bash
python mps_ram.py compress data.npy --tol 1e-4 --ecc
```
 
In your own program, keep `protect(bytes)` in RAM and call `recover(blob)` before use.
`to_bytes(packed, ecc=True)` and `from_bytes(blob)` do this for compressed arrays.
 
## Using mps_gpu.py
 
```bash
python mps_gpu.py config --tol 1e-4 --max-rank 32 --vram-limit-gb 6
python mps_gpu.py run data.npy --op mean       # or sum, rms
python mps_gpu.py matrix weights.npy           # test a 2-D array for low-rank speed-up
```
 
## Benchmarks
 
These were measured in a Linux test sandbox **on a CPU** (Python 3.12.3, numpy 2.5.4).
**The GPU path has not been run or timed on a GPU.** 
 
### Real sample files (0.01% limit on float data, others exact)
 
| Real data | Size | Per value (safe) | Worst value | Per block | Over 1% off, per block | zlib | lzma | zfp | Compress | Restore |
|---|---|---|---|---|---|---|---|---|---|---|
| Elevation map | 277 KB | **1.9x** | exact | 1.9x | 0.0% | 1.6x | 2.1x | - | 5 ms | 1 ms |
| Elevation map as float32 | 555 KB | **3.3x** | 9.8e-05 | 4.3x | 0.0% | 2.7x | 4.0x | 3.2x | 67 ms | 4 ms |
| Sea and land topography | 44 KB | **2.2x** | 9.8e-05 | 2.7x | 18.5% | 2.5x | 3.3x | 2.5x | 7 ms | 0 ms |
| EEG recording | 26 KB | **3.8x** | 9.8e-05 | 4.3x | 1.0% | 1.0x | 1.1x | 3.6x | 3 ms | 0 ms |
| Membrane voltage | 48 KB | **4.9x** | 9.8e-05 | 7.3x | 0.3% | 4.7x | 6.0x | 2.4x | 7 ms | 0 ms |
| Stock prices | 34 KB | **6.5x** | 9.8e-05 | 7.6x | 0.0% | 2.6x | 3.4x | 6.5x | 4 ms | 0 ms |
| Medical measurements | 137 KB | **4.2x** | 9.8e-05 | 9.9x | 65.0% | 1.9x | 2.4x | 7.7x | 8 ms | 0 ms |
| MRI slice | 131 KB | **4.8x** | exact | 4.8x | 0.0% | 3.9x | 5.1x | - | 1 ms | 1 ms |
| Photo | 820 KB | **1.5x** | exact | 1.5x | 0.0% | 1.5x | 1.8x | - | 19 ms | 4 ms |
| Python source code | 4,670 KB | **4.0x** | exact | 4.0x | 0.0% | 4.1x | 5.2x | - | 118 ms | 14 ms |
| Program binary | 10,434 KB | **3.2x** | exact | 3.2x | 0.0% | 3.2x | 4.8x | - | 309 ms | 35 ms |
 
Tensor trains were chosen for: none of these.
 
zfp was matched on overall error only, and it has its own per-value bound, so compare with care.
To rerun these: `pip install matplotlib scikit-learn zfpy`, then `python real_benchmark.py`.
 
### Error correction, damage tests
 
On a 3.3 MB compressed file the code adds 12.5%, protects at 27 MB/s and checks at 33 MB/s.
 
| Random damage | Unprotected: recovered | Protected: recovered |
|---|---|---|
| 1 flipped bit | 0 of 20 | 20 of 20 |
| 10 flipped bits | 0 of 20 | 20 of 20 |
| 100 flipped bits | 0 of 20 | 20 of 20 |
| 1,000 flipped bits | 0 of 20 | 6 of 20 |
| 1 KB burst | 0 of 20 | 20 of 20 |
| 40 KB burst | 0 of 20 | 20 of 20 |
| 100 KB burst | 0 of 20 | 0 of 20 |
 
### Made-up signals (per-value limit)
 
| Data (16.8 MB) | mps-ram | zlib alone (exact) | Compress | Restore | Extra memory |
|---|---|---|---|---|---|
| Smooth wave | 0.218 MB | 15.0 MB | 0.39 s | 0.05 s | 59 MB |
| Decay curve | 0.002 MB | 13.6 MB | 0.25 s | 0.02 s | 59 MB |
| Noisy signal | 2.612 MB | 15.3 MB | 1.30 s | 0.05 s | 64 MB |
| Random numbers | 3.656 MB | 15.8 MB | 1.24 s | 0.06 s | 65 MB |
 
### GPU code, vector queries (on CPU)
 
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
```
 
### GPU code, matrix multiply (on CPU)
 
```text
 
Low-rank matrix, 2048 x 2048, times 64 vectors
  memory  16.78 MB plain, 0.26 MB low-rank
  steps   536,870,912 plain, 8,388,608 low-rank (98.4% saved)
  time    4.13 ms plain, 0.10 ms low-rank
  error   8.8e-07; compressing took 0.02 s
 
Random matrix, 2048 x 2048, times 64 vectors
  no low-rank form within tol=0.0001: use the plain GPU
```
 
"Steps" are approximate arithmetic operations for one query. They leave out the cost of compressing.
 
## How it works
 
Data is cut into blocks of about a million values. Each block takes the smallest form that meets the limit:
 
- **Tensor train:** a chain of tiny matrices, for smooth or structured signals.
- **Rounding:** values, or their logarithms, rounded to integers, for noisy data.
- **zlib or plain:** when no error is allowed or nothing else helps.
 
For matrices, a low-rank pair `q ``` b` replaces `a`, so multiplying needs far fewer operations.
 
## Limits
 
- Random bytes and already-compressed files barely shrink.
- With `--block-error`, and always in `mps_gpu.py`, the limit covers a block, not each value.
- Error correction repairs one flipped bit per 72-bit word. The bits are spread out, so one burst of up to about 1.4% of a file is repairable. Heavier damage is reported, not repaired.
- On several real files, exact lzma compressed better than `mps-ram`. Compare both on your data.
- The GPU tool has no error correction.
- On the GPU tool, noisy data takes half the memory but queries can be slower.
- Compressing needs extra temporary memory and time. It pays off when you reuse the data.
- The GPU tool speeds up only its own `sum`, `mean`, `rms` and low-rank multiply. It does not change other programs.
- On a GPU, small jobs may be slower compressed because of the many small calls.
- Mature tools such as SZ and ZFP also do error-bounded compression and are not compared here.
 
## Source code
 
<details>
<summary><b>mps_ram.py</b> (click to open)</summary>
 
```python
#!/usr/bin/env python3
"""MPS RAM: quantum-inspired (tensor train) compression. Needs numpy."""
import argparse
import io
import json
import os
import struct
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
 
import numpy as np
 
CHUNK = 1 << 20   # values per block
MAX_RANK = 64     # above this the data is not structured enough for MPS
 
 
def _mps_compress(x, tol):
    """Tensor-train SVD of a 1-D float block. Returns cores, or None."""
    d = max(1, int(np.ceil(np.log2(x.size))))
    rest = np.pad(x, (0, (1 << d) - x.size), mode="edge")
    delta = tol * np.linalg.norm(x) / np.sqrt(d)
    cores, r = [], 1
    for _ in range(d - 1):
        u, s, vt = np.linalg.svd(rest.reshape(2 * r, -1), full_matrices=False)
        tail = np.sqrt(np.cumsum(s[::-1] ** 2))[::-1]
        k = max(1, int(np.sum(tail > delta)))
        if k > MAX_RANK:
            return None
        cores.append(u[:, :k].reshape(r, 2, k).astype(np.float32))
        rest = s[:k, None] * vt[:k]
        r = k
    cores.append(rest.reshape(r, 2, 1).astype(np.float32))
    return cores
 
 
def _mps_expand(cores, n):
    out = np.ones((1, 1))
    for c in cores:
        out = np.tensordot(out, c.astype(np.float64), axes=1).reshape(-1, c.shape[2])
    return out.ravel()[:n]
 
 
def _zip(x):
    """Lossless: group matching bytes together, then zlib."""
    return zlib.compress(x.view(np.uint8).reshape(-1, x.itemsize).T.tobytes(), 6)
 
 
def _unzip(data, dtype):
    b = np.frombuffer(zlib.decompress(data), np.uint8).reshape(dtype.itemsize, -1)
    return np.frombuffer(b.T.tobytes(), dtype)
 
 
def _quantize(wide, dtype, tol):
    """Lossy: round to a step sized from tol, then zlib. Returns bytes, or None."""
    norm = np.linalg.norm(wide)
    if norm == 0:
        return None
    rms = norm / np.sqrt(wide.size)
    for factor in (3.4, 2.0):   # 3.4 usually meets tol, 2.0 is the safe fallback
        step = factor * tol * rms
        if np.abs(wide).max() / step >= 2 ** 40:
            return None
        q = np.round(wide / step).astype(np.int64)
        if np.linalg.norm((q * step).astype(dtype).astype(np.float64) - wide) <= tol * norm:
            break
    else:
        return None
 
    return _pack_ints(q, step)
 
 
def _pack_ints(q, step):
    """Store integers compactly, with the step that turns them back into values."""
    def encode(v):
        u = ((v << 1) ^ (v >> 63)).astype(np.uint64)   # small negatives stay small
        width = np.min_scalar_type(int(u.max())).itemsize
        return width, _zip(u.astype(f"<u{width}"))
 
    # decide on a sample whether storing differences between neighbours helps
    head = q[:65536]
    delta = len(encode(np.diff(head, prepend=0))[1]) < len(encode(head)[1])
    width, data = encode(np.diff(q, prepend=0) if delta else q)
    return struct.pack("<dBB", step, delta, width) + data
 
 
def _dequantize(blob):
    step, delta, width = struct.unpack_from("<dBB", blob)
    u = _unzip(blob[10:], np.dtype(f"<u{width}")).astype(np.int64)
    v = (u >> 1) ^ -(u & 1)
    return (np.cumsum(v) if delta else v) * step
 
 
# Error-correcting code: Hamming (72,64). Bits are spread out so bursts can be repaired.
_POS = [p for p in range(1, 72) if p & (p - 1)]   # positions of the 64 data bits
_MASKS = [np.uint64(sum(1 << j for j, p in enumerate(_POS) if p >> i & 1)) for i in range(7)]
_BIT = np.full(128, -1)
_BIT[_POS] = np.arange(64)
 
 
def _parity(v):
    for shift in (32, 16, 8, 4, 2, 1):
        v = v ^ (v >> np.uint64(shift))
    return (v & np.uint64(1)).astype(np.uint8)
 
 
def _checks(words):
    out = np.zeros(words.size, np.uint8)
    for i, mask in enumerate(_MASKS):
        out |= _parity(words & mask) << i
    return out
 
 
def protect(data):
    """Add error-correcting code to bytes (about 12.5% larger)."""
    words = np.frombuffer(data + bytes(-len(data) % 8), "<u8")
    c = _checks(words)
    c |= (_parity(words) ^ _parity(c.astype(np.uint64))) << 7
    code = np.column_stack([words.view(np.uint8).reshape(-1, 8), c])
    head = struct.pack("<4sQI", b"ECC1", len(data), zlib.crc32(data))
    body = np.packbits(np.unpackbits(code, axis=1).T).tobytes()
    mid = len(body) // 2
    return head + body[:mid] + head + body[mid:] + head   # copies kept far apart
 
 
def recover(blob):
    """Undo protect(), repairing flipped bits. Returns (data, words_repaired)."""
    if len(blob) < 48:
        raise ValueError("not a protected file, or it was truncated")
    mid = (len(blob) - 48) // 2
    copies = blob[:16] + blob[16 + mid:32 + mid] + blob[-16:]
    h = np.frombuffer(copies, np.uint8).reshape(3, 16)
    vote = (h[0] & h[1]) | (h[0] & h[2]) | (h[1] & h[2])
    magic, size, crc = struct.unpack("<4sQI", vote.tobytes())
    count = (size + 7) // 8
    if magic != b"ECC1" or len(blob) - 48 != count * 9:
        raise ValueError("not a protected file, or it was truncated")
    body = blob[16:16 + mid] + blob[32 + mid:-16]
    bits = np.unpackbits(np.frombuffer(body, np.uint8)).reshape(72, count).T
    code = np.packbits(bits, axis=1)
    words = code[:, :8].copy().view("<u8").ravel()
    c = code[:, 8]
    syndrome = _checks(words) ^ (c & 127)
    odd = _parity(words) ^ _parity(c.astype(np.uint64))
    if np.any((odd == 0) & (syndrome != 0)):
        raise ValueError("too much damage to repair")
    bit = _BIT[syndrome]
    fix = (odd == 1) & (bit >= 0)
    words[fix] ^= np.uint64(1) << bit[fix].astype(np.uint64)
    data = words.tobytes()[:size]
    if zlib.crc32(data) != crc:
        raise ValueError("too much damage to repair")
    return data, int(odd.sum())
 
 
# Per-value error limit: approximate, then store exactly whatever missed the limit.
def _cores_to_bytes(cores):
    ranks = [c.shape[2] for c in cores]
    return struct.pack(f"<B{len(ranks)}I", len(ranks), *ranks) + b"".join(c.tobytes() for c in cores)
 
 
def _cores_from_bytes(b):
    pos, r, cores = 1 + 4 * b[0], 1, []
    for k in struct.unpack_from(f"<{b[0]}I", b, 1):
        cores.append(np.frombuffer(b, np.float32, r * 2 * k, pos).reshape(r, 2, k))
        pos, r = pos + 8 * r * k, k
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
        index = np.cumsum(np.frombuffer(fix, "<u4", missed).astype(np.int64))
        y[index] = np.frombuffer(fix, dtype, missed, 4 * missed)
    return y
 
 
def _pv_encode(x, tol):
    """Every value within tol of itself: rounded logarithms or a tensor train, plus fixes."""
    wide = x.astype(np.float64)
    step = 1.96 * np.log1p(tol)
    logs = np.round(np.log(np.where(wide == 0, 1.0, np.abs(wide))) / step).astype(np.int64)
    ints = _pack_ints(logs, step)
    signs = zlib.compress(np.packbits(np.signbit(wide)).tobytes(), 6)
    bases = [b"L" + struct.pack("<I", len(ints)) + ints + signs]
    best = None
    with np.errstate(all="ignore"):
        cores = _mps_compress(wide, tol)
        if cores is not None:
            bases.append(b"T" + _cores_to_bytes(cores))
        for base in bases:
            y = _pv_base(base, x.size).astype(x.dtype).astype(np.float64)
            miss = np.flatnonzero(~(np.abs(y - wide) <= tol * np.abs(wide)))
            if miss.size * (4 + x.itemsize) > x.nbytes // 2:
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
        total = 0
        for kind, data, _ in self.blocks:
            if kind == "mps":
                total += sum(c.nbytes for c in data)
            else:
                total += len(data) if kind in ("zip", "qz", "pv") else data.nbytes
        return total
 
    @property
    def methods(self):
        return "+".join(sorted({b[0] for b in self.blocks})) or "empty"
 
    def _decode(self, block):
        kind, data, n = block
        if kind == "mps":
            return _mps_expand(data, n).astype(self.dtype)
        if kind == "pv":
            return _pv_decode(data, n, self.dtype)
        if kind == "qz":
            return _dequantize(data).astype(self.dtype)
        return _unzip(data, self.dtype) if kind == "zip" else data
 
    def restore(self):
        out = np.empty(int(np.prod(self.shape)), self.dtype)
        pos = 0
        for block in self.blocks:
            out[pos:pos + block[2]] = self._decode(block)
            pos += block[2]
        if pos != out.size:
            raise ValueError("damaged file: blocks do not match the shape")
        return out.reshape(self.shape)
 
    def read(self, start, stop):
        """Values start..stop of the flattened array, unpacking only those blocks."""
        start, stop, _ = slice(start, stop).indices(int(np.prod(self.shape)))
        parts, pos = [np.empty(0, self.dtype)], 0
        for block in self.blocks:
            if pos < stop and pos + block[2] > start:
                parts.append(self._decode(block)[max(start - pos, 0):stop - pos])
            pos += block[2]
        return np.concatenate(parts)
 
    def total(self):
        """Sum of all values, holding only one unpacked block at a time."""
        result = 0.0
        for block in self.blocks:
            kind, data, n = block
            if kind == "mps" and n == 1 << len(data):   # sum directly on the cores
                v = np.ones(1)
                for c in data:
                    v = v @ c.sum(axis=1, dtype=np.float64)
                result += v[0]
            else:
                result += self._decode(block).sum()
        return result
 
 
def _block(x, tol, per_value=True):
    """Try the methods that apply and keep the smallest one that meets tol."""
    options, blob = [], None
    if tol > 0 and x.dtype.kind == "f" and x.dtype.itemsize <= 8 and np.isfinite(x).all():
        if per_value:
            blob = _pv_encode(x, tol)
            if blob is not None:
                options.append((len(blob), "pv", blob))
        wide = x.astype(np.float64)
        peak = np.abs(wide).max()
        if not per_value and (peak == 0 or 1e-30 < peak < 1e30):
            cores = _mps_compress(wide, tol)
            if cores is not None:
                y = _mps_expand(cores, x.size).astype(x.dtype).astype(np.float64)
                if np.linalg.norm(y - wide) <= tol * np.linalg.norm(wide):
                    size = sum(c.nbytes for c in cores)
                    if size * 1032 < x.nbytes:   # already over 1000x
                        return "mps", cores, x.size
                    options.append((size, "mps", cores))
            blob = _quantize(wide, x.dtype, tol)
            if blob is not None:
                options.append((len(blob), "qz", blob))
    if blob is None or len(blob) > x.nbytes // 2:   # lossless may do as well
        data = _zip(x)
        options.append((len(data), "zip", data))
    size, kind, data = min(options, key=lambda o: o[0])
    if size >= x.nbytes:
        return "raw", x.copy(), x.size
    return kind, data, x.size
 
 
def compress(arr, tol=0.0, workers=None, per_value=True):
    """Compress a numeric array. tol=0 is exact; tol>0 limits each value (per_value=False: each block)."""
    arr = np.asarray(arr)
    if arr.dtype.kind not in "biufc":
        raise ValueError("only numeric arrays are supported")
    flat = np.ascontiguousarray(arr).ravel()
    parts = [flat[i:i + CHUNK] for i in range(0, flat.size, CHUNK)]
    # each worker needs its own temporary memory, so keep the number small
    with ThreadPoolExecutor(workers or min(4, os.cpu_count() or 1)) as pool:
        blocks = list(pool.map(lambda part: _block(part, tol, per_value), parts))
    return Packed(arr.dtype, arr.shape, blocks)
 
 
def to_bytes(packed, npy=True, ecc=False):
    """Serialise without pickle, so loading data cannot run code."""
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
        meta = json.loads(z["meta"].tobytes())
        blocks = []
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
    n = 1 << 21
    t = np.linspace(0, 1, n)
    rng = np.random.default_rng(1)
    wave = np.sin(40 * np.pi * t) + 0.5 * np.sin(300 * np.pi * t)
    cases = {"Smooth wave": wave,
             "Decay curve": np.exp(-5 * t) * np.cos(100 * t),
             "Noisy signal": wave + 0.01 * rng.standard_normal(n),
             "Random numbers": rng.random(n)}
    for name, x in cases.items():
        p = compress(x, 1e-4)
        err = np.linalg.norm(p.restore() - x) / np.linalg.norm(x)
        print(f"{name:15} {x.nbytes / 1e6:6.2f} MB -> {p.nbytes / 1e6:7.3f} MB  "
              f"{x.nbytes / p.nbytes:8.1f}x  {p.methods:4} error {err:.1e}")
 
 
def main():
    ap = argparse.ArgumentParser(prog="mps_ram.py", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo", help="run the benchmark")
    c = sub.add_parser("compress", help="compress a file")
    c.add_argument("input")
    c.add_argument("-o", "--output")
    c.add_argument("--tol", type=float, default=0.0,
                   help="allowed relative error for float .npy files (default 0 = exact)")
    c.add_argument("--ecc", action="store_true", help="add error-correcting code to the file")
    c.add_argument("--block-error", action="store_true",
                   help="limit the error per block, not per value: smaller, less accurate")
    r = sub.add_parser("restore", help="restore a compressed file")
    r.add_argument("input")
    r.add_argument("-o", "--output", required=True)
    s = sub.add_parser("stats", help="sum and mean without restoring the file")
    s.add_argument("input")
    for p in (c, r):
        p.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.cmd == "compress":
        if not 0 <= a.tol < 1:
            ap.error("--tol must be at least 0 and below 1")
        if a.tol and not a.input.lower().endswith(".npy"):
            print("note: --tol ignored, only .npy files can be lossy")
 
    if a.cmd == "demo":
        demo()
    elif a.cmd == "compress":
        out = a.output or a.input + ".mpsr"
        _check(out, a.force)
        npy = a.input.lower().endswith(".npy")
        x = np.load(a.input, allow_pickle=False) if npy else np.fromfile(a.input, np.uint8)
        p = compress(x, a.tol if npy else 0.0, per_value=not a.block_error)
        save(p, out, npy, ecc=a.ecc)
        print(f"data {x.nbytes:,} bytes -> {p.nbytes:,} bytes in RAM ({p.methods}); "
              f"{out} is {os.path.getsize(out):,} bytes")
    elif a.cmd == "stats":
        p, _ = load(a.input)
        count, total = int(np.prod(p.shape)), p.total()
        print(f"{count:,} values, sum {total:.8g}, mean {total / max(count, 1):.8g}")
    else:
        _check(a.output, a.force)
        p, npy = load(a.input)
        x = p.restore()   # finish before touching the output file
        with open(a.output, "wb") as f:
            if npy:
                np.save(f, x)
            else:
                x.tofile(f)
        print(f"restored {a.output}")
 
 
if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        sys.exit(f"error: {e}")
```
 
</details>
 
<details>
<summary><b>mps_gpu.py</b> (click to open)</summary>
 
```python
#!/usr/bin/env python3
"""MPS GPU: hold structured data compressed in GPU memory and compute on it
without unpacking. Quantum-inspired (tensor trains).
Needs numpy, plus cupy for NVIDIA GPUs.
 
  python mps_gpu.py info
  python mps_gpu.py config --tol 1e-4 --vram-limit-gb 6
  python mps_gpu.py demo
  python mps_gpu.py run data.npy --op mean
"""
import argparse
import json
import os
import sys
import time
 
import numpy as np
 
CONFIG = "mps_gpu.json"
DEFAULTS = {"device": "auto", "tol": 1e-4, "max_rank": 32, "precision": "float32",
            "block_bits": 20, "vram_limit_gb": 0.0}
 
 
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
    out = xp.ones((1, 1))
    for c in cores:
        out = xp.tensordot(out, c.astype("float64"), axes=1).reshape(-1, c.shape[2])
    return out.ravel()
 
 
def compress(xp, x, cfg):
    """x: float64 block of 2**d values on the device. Returns cores, or None."""
    if not bool(xp.isfinite(x).all()):
        return None
    d = x.size.bit_length() - 1
    norm = float(xp.linalg.norm(x))
    budget = (cfg["tol"] * norm) ** 2 / d          # squared error allowed per step
    rest, r, cores = x, 1, []
    for _ in range(d - 1):
        m = rest.reshape(2 * r, -1)
        w, u = xp.linalg.eigh(m @ m.T)             # small matrix: fast on a GPU
        drop = int((xp.cumsum(xp.clip(w, 0, None)) <= budget).sum())
        k = max(1, 2 * r - drop)
        if k > cfg["max_rank"]:
            return None
        u = u[:, -k:]
        cores.append(u.reshape(r, 2, k))
        rest, r = u.T @ m, k
    cores.append(rest.reshape(r, 2, 1))
    cores = [c.astype(cfg["precision"]) for c in cores]
    if float(xp.linalg.norm(expand(xp, cores) - x)) > cfg["tol"] * norm:
        return None
    return cores
 
 
def quantize(xp, x, tol):
    """Round to the smallest integer type that meets tol. Returns (q, step) or None."""
    if not bool(xp.isfinite(x).all()):
        return None
    norm, peak = float(xp.linalg.norm(x)), float(xp.abs(x).max())
    for kind, limit in (("int8", 127), ("int16", 32767)):
        step = peak / limit or 1.0
        q = xp.rint(x / step).astype(kind)
        if float(xp.linalg.norm(q * step - x)) <= tol * norm:
            return q, step
    return None
 
 
def low_rank(xp, a, tol):
    """Randomized low-rank factors, a ~ q @ b. Returns (q, b) or None."""
    rng = xp.random.RandomState(0)
    norm = float(xp.linalg.norm(a))
    for k in (16, 64, 256):
        if k > min(a.shape) // 4:
            break
        probe = rng.standard_normal((a.shape[1], k)).astype(a.dtype)
        q, _ = xp.linalg.qr(a @ probe)
        b = q.T @ a
        if float(xp.linalg.norm(a - q @ b)) <= tol * norm:
            return q, b
    return None
 
 
class Store:
    """A dataset on the device: compressed blocks batched by level, plus raw blocks."""
 
    def __init__(self, xp, data, cfg):
        n = 1 << cfg["block_bits"]
        packed, self.raw, self.quant = [], [], []
        self.size = data.size
        for i in range(0, data.size, n):
            x = xp.asarray(np.array(data[i:i + n], dtype=np.float64))
            cores = compress(xp, x, cfg) if x.size == n else None
            if cores is not None:
                packed.append(cores)
                continue
            small = quantize(xp, x, cfg["tol"])
            if small:
                self.quant.append(small)
            else:
                self.raw.append(x.astype(cfg["precision"]))
        self.blocks = len(packed)
        self.levels = []
        for level in zip(*packed):                 # one array per level for all blocks
            left = max(c.shape[0] for c in level)
            right = max(c.shape[2] for c in level)
            batch = xp.zeros((len(level), left, 2, right), cfg["precision"])
            for j, c in enumerate(level):
                batch[j, :c.shape[0], :, :c.shape[2]] = c
            self.levels.append(batch)
 
    @property
    def nbytes(self):
        return sum(a.nbytes for a in self.levels + self.raw + [q for q, _ in self.quant])
 
    def total(self, xp):
        result = sum(float(b.sum(dtype="float64")) for b in self.raw)
        result += sum(s * float(q.sum(dtype="int64")) for q, s in self.quant)
        if self.levels:
            v = xp.ones((self.blocks, 1))
            for g in self.levels:
                v = xp.einsum("ci,cij->cj", v, g.sum(axis=2))
            result += float(v.sum())
        return result
 
    def sum_squares(self, xp):
        result = sum(float(xp.dot(b, b)) for b in self.raw)
        result += sum(s * s * float(xp.square(q.astype("float32")).sum(dtype="float64"))
                      for q, s in self.quant)
        if self.levels:
            e = xp.ones((self.blocks, 1, 1))
            for g in self.levels:
                t = xp.einsum("cij,cipk->cjpk", e, g)
                e = xp.einsum("cjpk,cjpl->ckl", t, g)
            result += float(e.sum())
        return result
 
    def steps(self):
        """Approximate arithmetic operations for one sum_squares."""
        tt = sum(4 * self.blocks * (g.shape[1] ** 2 * g.shape[3] + g.shape[1] * g.shape[3] ** 2)
                 for g in self.levels)
        return tt + sum(2 * b.size for b in self.raw + [q for q, _ in self.quant])
 
 
def timed(xp, fn, repeats=5):
    fn()                                           # warm-up
    times = []
    for _ in range(repeats):
        sync(xp)
        start = time.perf_counter()
        result = fn()
        sync(xp)
        times.append(time.perf_counter() - start)
    return result, sorted(times)[repeats // 2]
 
 
def demo(xp, cfg, blocks):
    n = blocks << cfg["block_bits"]
    t = np.linspace(0, 1, n)
    wave = np.sin(40 * np.pi * t) + 0.5 * np.sin(300 * np.pi * t)
    noisy = wave + 0.01 * np.random.default_rng(1).standard_normal(n)
    for name, data in (("Smooth wave", wave), ("Noisy signal", noisy)):
        plain = xp.asarray(data.astype(np.float32))
        exact, plain_time = timed(xp, lambda: float(xp.dot(plain, plain)))
        plain_bytes = plain.nbytes
        del plain
        start = time.perf_counter()
        store = Store(xp, data, cfg)
        sync(xp)
        build = time.perf_counter() - start
        got, tt_time = timed(xp, lambda: store.sum_squares(xp))
        truth = float(np.dot(data, data))
        print(f"\n{name}: {n:,} values, sum of squares")
        print(f"  memory      {plain_bytes / 1e6:10.3f} MB plain   {store.nbytes / 1e6:10.3f} MB compressed")
        print(f"  steps       {2 * n:13,} plain   {store.steps():13,} compressed "
              f"({100 * (1 - store.steps() / (2 * n)):.2f}% saved)")
        print(f"  time        {plain_time * 1e3:10.3f} ms plain   {tt_time * 1e3:10.3f} ms compressed")
        print(f"  rel. error  {abs(exact - truth) / truth:10.1e} plain   {abs(got - truth) / truth:10.1e} compressed")
        gain = plain_time - tt_time
        print(f"  compressing took {build:.2f} s; " +
              (f"pays off after {int(build / gain) + 1:,} repeat queries" if gain > 0 and store.levels
               else "no speed benefit for this data"))
 
 
def matrix_demo(xp, cfg, path, size):
    rng = np.random.default_rng(0)
    if path:
        cases = [(path, np.load(path, allow_pickle=False).astype(np.float32))]
    else:
        low = rng.standard_normal((size, 12)) @ rng.standard_normal((12, size))
        cases = [("Low-rank matrix", low.astype(np.float32)),
                 ("Random matrix", rng.standard_normal((size, size)).astype(np.float32))]
    for name, host in cases:
        if host.ndim != 2:
            sys.exit("need a 2-D array")
        a = xp.asarray(host)
        x = xp.asarray(rng.standard_normal((host.shape[1], 64)).astype(np.float32))
        exact, plain_time = timed(xp, lambda: a @ x)
        start = time.perf_counter()
        pair = low_rank(xp, a, cfg["tol"])
        sync(xp)
        build = time.perf_counter() - start
        print(f"\n{name}, {host.shape[0]} x {host.shape[1]}, times 64 vectors")
        if pair is None:
            print(f"  no low-rank form within tol={cfg['tol']}: use the plain GPU")
            continue
        q, b = pair
        got, fast_time = timed(xp, lambda: q @ (b @ x))
        error = float(xp.linalg.norm(got - exact) / xp.linalg.norm(exact))
        plain = 2 * host.size * 64
        fast = 2 * sum(host.shape) * q.shape[1] * 64
        print(f"  memory  {a.nbytes / 1e6:.2f} MB plain, {(q.nbytes + b.nbytes) / 1e6:.2f} MB low-rank")
        print(f"  steps   {plain:,} plain, {fast:,} low-rank ({100 * (1 - fast / plain):.1f}% saved)")
        print(f"  time    {plain_time * 1e3:.2f} ms plain, {fast_time * 1e3:.2f} ms low-rank")
        print(f"  error   {error:.1e}; compressing took {build:.2f} s")
 
 
def main():
    cfg = load_config()
    ap = argparse.ArgumentParser(prog="mps_gpu.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info", help="show the device and settings")
    c = sub.add_parser("config", help="change and save settings")
    c.add_argument("--device", choices=["auto", "gpu", "cpu"])
    c.add_argument("--precision", choices=["float32", "float64"])
    c.add_argument("--tol", type=float)
    c.add_argument("--max-rank", type=int)
    c.add_argument("--block-bits", type=int, choices=range(10, 25), metavar="10-24")
    c.add_argument("--vram-limit-gb", type=float)
    d = sub.add_parser("demo", help="benchmark plain against compressed")
    d.add_argument("--blocks", type=int, default=32)
    r = sub.add_parser("run", help="load a .npy file onto the device and query it")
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
        print(json.dumps(cfg, indent=2))
        return
    xp = backend(cfg)
    if a.cmd == "info":
        if xp is not np:
            free, total = xp.cuda.Device().mem_info
            name = xp.cuda.runtime.getDeviceProperties(0)["name"].decode()
            print(f"GPU: {name}, {free / 1e9:.1f} of {total / 1e9:.1f} GB free")
        print(json.dumps(cfg, indent=2))
    elif a.cmd == "demo":
        demo(xp, cfg, a.blocks)
    elif a.cmd == "matrix":
        matrix_demo(xp, cfg, a.file, a.size)
    else:
        data = np.load(a.file, mmap_mode="r", allow_pickle=False).reshape(-1)
        if data.dtype.kind not in "fiu" or data.size == 0:
            sys.exit("need a non-empty real numeric array")
        store = Store(xp, data, cfg)
        value = {"sum": lambda: store.total(xp),
                 "mean": lambda: store.total(xp) / store.size,
                 "rms": lambda: (store.sum_squares(xp) / store.size) ** 0.5}[a.op]()
        print(f"{a.op} = {value:.8g}")
        print(f"{data.size:,} values held in {store.nbytes / 1e6:.3f} MB "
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
<summary><b>test_mps_ram.py</b> (click to open)</summary>
 
```python
import os
import tempfile
import unittest
 
import numpy as np
 
from mps_ram import compress, load, protect, recover, save
 
 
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
 
 
if __name__ == "__main__":
    unittest.main()
```
 
</details>
 
<details>
<summary><b>test_mps_gpu.py</b> (click to open)</summary>
 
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
<summary><b>benchmark.py</b> (click to open)</summary>
 
```python
import sys, time, tracemalloc, zlib
import numpy as np
compress = __import__(sys.argv[1] if len(sys.argv) > 1 else "mps_ram").compress
 
n = 1 << 21
t = np.linspace(0, 1, n)
rng = np.random.default_rng(1)
wave = np.sin(40 * np.pi * t) + 0.5 * np.sin(300 * np.pi * t)
cases = {"Smooth wave": wave, "Decay curve": np.exp(-5 * t) * np.cos(100 * t),
         "Noisy signal": wave + 0.01 * rng.standard_normal(n), "Random numbers": rng.random(n)}
 
print("| Data (16.8 MB) | mps-ram | zlib alone (exact) | Compress | Restore | Extra memory |")
print("|---|---|---|---|---|---|")
for name, x in cases.items():
    a = time.perf_counter(); p = compress(x, 1e-4)
    b = time.perf_counter(); p.restore(); c = time.perf_counter()
    tracemalloc.start(); compress(x, 1e-4)
    peak = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
    z = len(zlib.compress(x.tobytes(), 6))
    print(f"| {name} | {p.nbytes / 1e6:.3f} MB | {z / 1e6:.1f} MB | {b - a:.2f} s | {c - b:.2f} s | {peak / 1e6:.0f} MB |")
```
 
</details>
 
<details>
<summary><b>real_benchmark.py</b> (click to open)</summary>
 
```python
"""Benchmarks on real public sample files. Run next to mps_ram.py and mps_gpu.py.
Needs: pip install numpy matplotlib scikit-learn zfpy"""
import glob, gzip, lzma, os, sysconfig, time, zlib
 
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
 AI was used in production
## License
 
MIT License
 
Copyright (c) 2026 mps-ram contributors
