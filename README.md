# mps-ram
 
Keep structured numeric data compressed using **Matrix Product States** (tensor trains),
a technique used to simulate quantum systems. It runs on an ordinary CPU and is free.
It is quantum-*inspired*: no quantum computer or quantum speed-up is involved.
 
Everything you need is in this README.
 
## Step 1: Install Python 3.9 or newer
 
- **Windows:** download from python.org and tick "Add python.exe to PATH".
- **macOS:** download from python.org.
- **Ubuntu / WSL:** `sudo apt update && sudo apt install python3 python3-venv python3-pip`
 
## Step 2: Make a folder and install numpy
 
macOS / Linux / WSL:
 
```bash
mkdir mps-ram
cd mps-ram
python3 -m venv .venv
source .venv/bin/activate
pip install numpy
```
 
Windows (Command Prompt):
 
```bat
mkdir mps-ram
cd mps-ram
py -m venv .venv
.venv\Scripts\activate.bat
pip install numpy
```
 
## Step 3: Create the program
 
In that folder, create a file named `mps_ram.py` (`notepad mps_ram.py` on Windows,
`nano mps_ram.py` elsewhere). Paste in all of this and save:
 
```python
#!/usr/bin/env python3
"""MPS RAM: quantum-inspired (tensor train) compression. Needs numpy."""
import argparse
import json
import os
import sys
import zlib
 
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
                total += len(data) if kind == "zip" else data.nbytes
        return total
 
    @property
    def methods(self):
        return "+".join(sorted({b[0] for b in self.blocks})) or "empty"
 
    def restore(self):
        out = np.empty(int(np.prod(self.shape)), self.dtype)
        pos = 0
        for kind, data, n in self.blocks:
            if kind == "mps":
                out[pos:pos + n] = _mps_expand(data, n)
            elif kind == "zip":
                out[pos:pos + n] = _unzip(data, self.dtype)
            else:
                out[pos:pos + n] = data
            pos += n
        return out.reshape(self.shape)
 
 
def _block(x, tol):
    data = _zip(x)
    kind, size = "zip", len(data)
    if tol > 0 and x.dtype.kind == "f" and np.isfinite(x).all():
        wide = x.astype(np.float64)
        cores = _mps_compress(wide, tol)
        if cores is not None and sum(c.nbytes for c in cores) < size:
            y = _mps_expand(cores, x.size).astype(x.dtype).astype(np.float64)
            if np.linalg.norm(y - wide) <= tol * (np.linalg.norm(wide) or 1.0):
                kind, data, size = "mps", cores, sum(c.nbytes for c in cores)
    if size >= x.nbytes:
        kind, data = "raw", x.copy()
    return kind, data, x.size
 
 
def compress(arr, tol=0.0):
    """Compress a numeric array. tol=0 is exact; tol>0 allows that relative error."""
    arr = np.asarray(arr)
    if arr.dtype.kind not in "biufc":
        raise ValueError("only numeric arrays are supported")
    flat = np.ascontiguousarray(arr).ravel()
    blocks = [_block(flat[i:i + CHUNK], tol) for i in range(0, flat.size, CHUNK)]
    return Packed(arr.dtype, arr.shape, blocks)
 
 
def save(packed, path, npy=True):
    """Write to disk without pickle, so loading a file cannot run code."""
    meta = {"dtype": packed.dtype.str, "shape": list(packed.shape), "npy": npy, "blocks": []}
    arrays = {}
    for i, (kind, data, n) in enumerate(packed.blocks):
        entry = {"kind": kind, "n": n}
        if kind == "mps":
            entry["ranks"] = [c.shape[2] for c in data]
            data = np.concatenate([c.ravel() for c in data])
        elif kind == "zip":
            data = np.frombuffer(data, np.uint8)
        arrays[f"b{i}"] = data
        meta["blocks"].append(entry)
    with open(path, "wb") as f:
        np.savez(f, meta=np.frombuffer(json.dumps(meta).encode(), np.uint8), **arrays)
 
 
def load(path):
    """Return (Packed, was_npy)."""
    with np.load(path, allow_pickle=False) as z:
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
            elif kind == "zip":
                data = data.tobytes()
            blocks.append((kind, data, entry["n"]))
    return Packed(meta["dtype"], meta["shape"], blocks), meta["npy"]
 
 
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
    r = sub.add_parser("restore", help="restore a compressed file")
    r.add_argument("input")
    r.add_argument("-o", "--output", required=True)
    for p in (c, r):
        p.add_argument("--force", action="store_true")
    a = ap.parse_args()
 
    if a.cmd == "demo":
        demo()
    elif a.cmd == "compress":
        out = a.output or a.input + ".mpsr"
        _check(out, a.force)
        npy = a.input.lower().endswith(".npy")
        x = np.load(a.input, allow_pickle=False) if npy else np.fromfile(a.input, np.uint8)
        p = compress(x, a.tol if npy else 0.0)
        save(p, out, npy)
        print(f"data {x.nbytes:,} bytes -> {p.nbytes:,} bytes in RAM ({p.methods}); "
              f"{out} is {os.path.getsize(out):,} bytes")
    else:
        _check(a.output, a.force)
        p, npy = load(a.input)
        with open(a.output, "wb") as f:
            if npy:
                np.save(f, p.restore())
            else:
                p.restore().tofile(f)
        print(f"restored {a.output}")
 
 
if __name__ == "__main__":
    main()
```
 
## Step 4: Run the demo
 
```bash
python mps_ram.py demo
```
 
Example output (16.78 MB per signal, 0.01% error limit):
 
| Data | Compressed to |
|---|---|
| Smooth wave | 0.003 MB |
| Decay curve | 0.001 MB |
| Noisy signal | 13.3 MB |
| Random numbers | 14.1 MB |
 
The first two are ideal cases. Expect much less from real data.
 
## Step 5: Compress and restore your own files
 
```bash
python mps_ram.py compress data.npy --tol 1e-4
python mps_ram.py restore data.npy.mpsr -o data_restored.npy
```
 
Leave out `--tol` for an exact copy. Files other than `.npy` are always kept exact.
Add `--force` to overwrite an existing output file.
 
## Step 6 (optional): Run the tests
 
Create `test_mps_ram.py` in the same folder, paste this in, and save:
 
```python
import os
import tempfile
import unittest
 
import numpy as np
 
from mps_ram import compress, load, save
 
 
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
 
 
if __name__ == "__main__":
    unittest.main()
```
 
Then run:
 
```bash
python -m unittest -v test_mps_ram
```
 
## Use it in your own program (data stays in RAM)
 
```python
import numpy as np
from mps_ram import compress
 
x = np.sin(np.linspace(0, 100, 1_000_000))
packed = compress(x, tol=1e-4)
del x                      # keep only the small form
print(packed.nbytes)
x = packed.restore()       # needs the full size again while in use
```
 
## How it works
 
The data is cut into blocks of about a million values. Each block is factored into a
chain of small matrices (a tensor train). Smooth or repetitive data needs only tiny
matrices. If that does not meet the error limit, or is not smaller, the block is kept
with exact zlib compression or left as it is.
 
## Limits
 
- Big savings need smooth or repetitive data. Random or compressed data barely shrinks.
- `--tol` is an error over each whole block, not for each value.
- Compressing and restoring need temporary memory for the full data.
- It does not reduce the memory used by other programs.
 
## License
 
MIT License
 
Copyright (c) 2026 mps-ram contributors
 
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software. AI was used in production. 
