"""Time one full model chunk or a song and optionally compare waveforms across checkouts."""

import argparse
import statistics
import sys
import time
from pathlib import Path

import torch


def example_chunk(samples: int, sample_rate: int) -> torch.Tensor:
    """A deterministic stereo signal with tones, transients and noise."""
    t = torch.arange(samples, dtype=torch.float64) / sample_rate
    beat = t.remainder(0.5)
    bass = torch.sin(2 * torch.pi * (55 * beat + 1 - torch.exp(-40 * beat))) * torch.exp(-8 * beat)
    note = torch.sin(2 * torch.pi * 220 * t) + torch.sin(2 * torch.pi * 330 * t)
    noise = torch.randn(samples, generator=torch.Generator().manual_seed(42))
    hat = noise * torch.exp(-75 * (t + 0.25).remainder(0.5))
    return torch.stack([0.2 * bass + 0.08 * note + 0.03 * hat, 0.2 * bass + 0.04 * note + 0.07 * hat]).float()


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def compare(stems: dict[str, torch.Tensor], reference: Path) -> None:
    baseline = torch.load(reference, weights_only=True, map_location="cpu")
    if baseline.keys() != stems.keys():
        raise ValueError("reference and candidate have different stems")
    for name, stem in stems.items():
        expected = baseline[name]
        if expected.shape != stem.shape or not expected.isfinite().all():
            raise ValueError(f"invalid reference for {name}")
        error = (stem - expected).double()
        rms = error.square().mean().sqrt().item()
        peak = error.abs().amax().item()
        print(f"{name}  max_abs={peak:.6g}  rms_error={rms:.6g}")


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1], help="checkout to import")
    parser.add_argument("--song", type=Path, help="use separate() on this file instead of one synthetic 8 s chunk")
    parser.add_argument("--model", default="v1-Small")
    parser.add_argument("--quality")
    parser.add_argument("--stems", nargs="+")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"))
    parser.add_argument("--weights-dir", type=Path)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--save", type=Path, help="save the last output as a local .pt reference")
    parser.add_argument("--compare", type=Path, help="compare against a saved reference")
    args = parser.parse_args()
    if args.runs < 1 or args.warmup < 0:
        parser.error("expected --runs >= 1 and --warmup >= 0")
    if not (args.source / "stem_fission" / "__init__.py").is_file():
        parser.error("--source must point to a Stem Fission checkout")
    if args.save and args.save.exists():
        parser.error(f"{args.save} already exists")

    sys.path.insert(0, str(args.source.resolve()))
    from stem_fission import MODELS, QUALITY, StemSeparator, load_audio
    from stem_fission.pipeline import CHUNK_LENGTH, SAMPLE_RATE

    if args.model not in MODELS or (args.quality is not None and args.quality not in QUALITY):
        parser.error(f"expected a model in {list(MODELS)} and quality in {list(QUALITY)}")
    pipeline = StemSeparator.from_pretrained(
        args.model,
        quality=args.quality,
        stems=args.stems,
        device=args.device,
        dtype=getattr(torch, args.dtype) if args.dtype else None,
        weights_dir=args.weights_dir,
    )
    device = pipeline.device
    if args.compile:
        pipeline.compile()
    print(f"source={args.source.resolve()}  torch={torch.__version__}  threads={torch.get_num_threads()}")
    print(f"{args.model}  device={device}  dtype={next(pipeline.encoder.parameters()).dtype}  compile={args.compile}")
    if device.type == "cuda":
        print(torch.cuda.get_device_name(device))
    passes = pipeline.passes if MODELS[args.model].separator.refinement_passes else 1
    print(f"passes={passes}  requested_stems={pipeline.stems}")
    if args.song:
        waveform, sample_rate = load_audio(args.song)
        print(f"song={args.song}  duration={waveform.shape[-1] / sample_rate:.3f}s  overlap={pipeline.overlap}")

        def run():
            return pipeline.separate(waveform, sample_rate)
    else:
        print("single 8 s chunk, raw network outputs before overlap and residual calculation")
        chunk = example_chunk(CHUNK_LENGTH, SAMPLE_RATE).to(device)
        names = [name for outputs in pipeline.separators for name in outputs]

        def run():
            return dict(zip(names, pipeline._separate_chunk(chunk), strict=True))

    timings = []
    for i in range(-args.warmup, args.runs):
        if i == 0 and device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        synchronize(device)
        start = time.perf_counter()
        stems = run()
        synchronize(device)
        elapsed = time.perf_counter() - start
        print(f"{'warmup' if i < 0 else 'run'}  {elapsed:.4f}s", flush=True)
        if i >= 0:
            timings.append(elapsed)
        if i < args.runs - 1:
            del stems
    print(f"median={statistics.median(timings):.4f}s")
    if device.type == "cuda":
        print(f"peak_cuda_allocated={torch.cuda.max_memory_allocated(device) / 2**20:.1f} MiB")
    if sys.platform in ("linux", "darwin"):
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(f"process_peak_rss={peak / (2**20 if sys.platform == 'darwin' else 1024):.1f} MiB")
    stems = {name: stem.cpu() for name, stem in stems.items()}
    for name, stem in stems.items():
        if not stem.isfinite().all():
            raise ValueError(f"non-finite samples in {name}")
    if args.compare:
        compare(stems, args.compare)
    if args.save:
        torch.save(stems, args.save)


if __name__ == "__main__":
    main()
