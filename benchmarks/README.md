# Inference performance

This branch keeps the released checkpoints, default dtypes, chunk boundaries, overlap and number of passes.
Floating-point results can differ slightly because the kernels and memory layouts can change.

## Try this branch

From a fresh checkout, use a Python environment with PyTorch for your device.

```bash
git clone --branch perf/inference https://github.com/ntamotsu/fork-stem-fission.git
cd fork-stem-fission
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e .
stem-fission song.wav --model v1-Small --device mps
```

On a CPU-only Linux machine you can use `uv pip install -e . --torch-backend=cpu`.
Use `--device cuda` for CUDA. The usual device defaults are unchanged, so select MPS explicitly.

Two options can be used independently.

- `--dtype float32|float16|bfloat16` sets the same weight dtype as the Python API. The default is
  bfloat16 on CUDA and float32 elsewhere. Lower precision can change separation quality or produce
  non-finite outputs. Check device support and compare against float32 before using it on new material.
- `--compile` calls `StemSeparator.compile()` once after loading the weights. This uses PyTorch's
  regional compilation for encoder blocks and the time and band transformers. FFTs, resampling and song
  processing stay eager. Try this for long songs or multiple inputs in one process. The first call
  and new shapes can take much longer. Compiler support depends on PyTorch, the device and the local
  toolchain. Omit the option if compilation fails or the overhead outweighs the savings.

```python
import torch
from stem_fission import StemSeparator, load_audio

separator = StemSeparator.from_pretrained("v1-Small", device="cuda", dtype=torch.bfloat16)
separator.compile()  # optional, forwards keyword arguments to torch.nn.Module.compile
waveform, sample_rate = load_audio("song.wav")
stems = separator.separate(waveform, sample_rate)
```

## Compare checkouts on the same machine

Run the following from the optimized checkout. Both versions will use the same Python environment
and cached weights. Set `device=mps` for Apple Silicon or `device=cpu` for CPU.

```bash
git worktree add --detach ../stem-fission-reference 68b464ecb92f6d6b60747e52a46279b77e401db5
device=cuda
python benchmarks/inference.py --source ../stem-fission-reference --device "$device" --save ../reference.pt
python benchmarks/inference.py --device "$device" --compare ../reference.pt
python benchmarks/inference.py --device "$device" --compile --compare ../reference.pt
```

The default workload is one deterministic 8-second stereo chunk at 44.1 kHz with `v1-Small`.
It times the encoder and all loaded separator networks. It returns their raw outputs in network order,
including all four outputs of the joint Small model. It skips overlap, residual calculation and file I/O.

Add `--song song.wav` to **each** command to time the public `separate()` API instead, including
resampling, overlapping chunks, host transfers and residuals. Use a new reference filename each time.
For example, to measure one Large network on a song, add `--song song.wav --model v1-Large --stems vocals --quality medium`.
Match inputs, model, dtype and quality across runs to isolate code changes. To measure a precision change
separately, compare the optimized checkout to itself with and without `--dtype float16` or `--dtype bfloat16`.

By default the runner prints one warm-up and the median of three subsequent calls. Adjust with
`--warmup` and `--runs`. It synchronizes CUDA or MPS around each call and excludes model loading,
file decoding, saving and numerical comparisons. For CPU, keep `OMP_NUM_THREADS` constant.
Peak RSS covers the whole process, including loading. CUDA peak allocated memory is reset after warm-up.
`--compare` prints peak absolute error and RMS error per stem against the last saved output.
These measure agreement with the reference implementation. Evaluating separation quality requires ground-truth stems.
Only load reference files you trust.

## Implementation

- A broadcast batch dimension on attention biases allows PyTorch to choose fused scaled dot-product
  attention. On CPU this avoids materializing the full attention matrix across all frames.
- CPU execution groups independent sequences and frames into smaller batches. MPS also groups
  spectral attention into batches of up to 128 frames to bound temporary memory if SDPA uses its
  math implementation. Attention still sees every position along its axis. Temporal convolutions
  around spectral attention run on all frames.
- Rotary positions are reused across both axes and all strides. Compiled blocks use real-valued
  FP32 arithmetic for the rotation so Inductor can fuse operations around it.
- The encoder reuses its Hann window and mel filter bank. Cross-fades are cached on the host for
  each song. Joint separation transfers and resamples only the requested stems when possible.

## CPU measurements

Tested with the released `v1-Small` weights, all four stems, medium quality, FP32 and eager execution.
The Linux VM reported an AMD EPYC 9V74. Both checkouts used Python 3.12.14, PyTorch 2.16.0+cpu,
torchaudio 2.11.1+cpu and `OMP_NUM_THREADS=4`. The reference was `68b464e`.

| Workload | Reference median | Optimized median | Speedup | Peak RSS, reference → optimized | Max absolute difference |
|---|---:|---:|---:|---:|---:|
| 8 s chunk, 44.1 kHz | 79.49 s | 54.27 s | 1.46× | 7,042 → 3,770 MiB | 7.83e-8 or less |
| `separate()`, 144,001 samples at 48 kHz | 60.54 s | 37.43 s | 1.62× | 6,987 → 3,710 MiB | 1.50e-7 or less |

The chunk measurement at `d94e270` used three calls per checkout, including the first call,
with timing hooks around encoder and separator stages. The individual times were 82.58, 79.49,
74.59 seconds on the reference and 55.08, 53.72, 54.27 seconds on the branch. Use
`--warmup 0 --runs 3` for this input and call count. The runner omits the hooks. Rechecking the
same input at `13328ef` gave the same maximum absolute difference (7.83e-8 or less).

The public API measurement at `13328ef` used one warm-up followed by two timed calls per checkout
(65.86, 55.22 seconds and 36.80, 38.06 seconds). The following commands generate the same float WAV
and compare the two versions.

```bash
export OMP_NUM_THREADS=4
python - <<'PY'
from benchmarks.inference import example_chunk
from stem_fission import save_wav
save_wav("../fixture.wav", example_chunk(144001, 48000), 48000)
PY
python benchmarks/inference.py --source ../stem-fission-reference --song ../fixture.wav --runs 2 --save ../song-ref.pt
python benchmarks/inference.py --song ../fixture.wav --runs 2 --compare ../song-ref.pt
```

Both inputs are synthetic. The WAV exercises resampling and partial-chunk padding but fits in a single
chunk. The reference ran first in separate processes on a shared VM. Use longer music and alternate
the execution order on your hardware to estimate sustained performance. CUDA and MPS were unavailable
on this machine.

### Additional checks

- With `--compile --warmup 1 --runs 1` on the same 8-second Small input, the first call took
  68.47 s and the second took 38.91 s. The second output differed from the upstream eager output
  by at most 7.46e-8. This was a single run with a previously used Inductor cache. Compilation
  cost and steady-state throughput can vary substantially.
- The released Large vocals network was also checked on the first 0.5 s of the synthetic signal.
  Calling the encoder and separator directly with three refinement passes gave a maximum absolute
  difference below 4.94e-8 in FP32. This checks refinement without the public API's 8-second padding.
- All 32 unit tests passed on CPU with both PyTorch 2.11.0 and 2.16.0. Run them with
  `python -m unittest discover tests`.
