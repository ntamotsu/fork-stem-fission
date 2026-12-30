# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
import io
import struct
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

import torch
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from stem_fission import MODELS, QUALITY, StemSeparator, cli
from stem_fission.audio import load_audio, save_wav
from stem_fission.encoder import AudioEncoder, EncoderConfig, _mel_filters, log_mel_spectrogram
from stem_fission.pipeline import CHUNK_LENGTH
from stem_fission.rotary import apply_rotary, rotary_embedding
from stem_fission.separator import HOP_LENGTH, SAMPLE_RATE, Separator, SeparatorConfig

ENCODER = EncoderConfig(dim=128, depth=1, heads=2)
SEPARATOR = {
    "dim": 16,
    "heads": 2,
    "bands": 6,
    "spectral_dim": 8,
    "spectral_heads": 2,
    "feature_layers": 2,
    "strides": (1, 1),
}
VARIANTS = {
    "refinement": SeparatorConfig(stems=1, refinement_passes=2, **SEPARATOR),
    "pyramid": SeparatorConfig(stems=4, conv_kernel=3, value_gain=True, **{**SEPARATOR, "strides": (1, 2, 4, 2, 1)}),
    "band bias": SeparatorConfig(stems=1, value_gain=True, band_bias=True, **SEPARATOR),
}


def random_model(module: type[nn.Module], config: EncoderConfig | SeparatorConfig) -> nn.Module:
    torch.manual_seed(0)
    model = module(config).requires_grad_(False)
    for parameter in model.parameters():
        parameter.normal_(std=0.1)
    return model


class NoFeatures(nn.Module):
    """Stands in for an encoder."""

    def __init__(self) -> None:
        super().__init__()
        self.parameter = nn.Parameter(torch.zeros(1))  # StemSeparator runs on its device

    def forward(self, audio: Tensor) -> None:
        return None


class Identity(nn.Module):
    """Stands in for a separator and returns the mixture as its only stem."""

    def forward(self, mixture: Tensor, features: None, passes: int) -> Tensor:
        return mixture.unsqueeze(1)


class Counter(nn.Module):
    """Stands in for a separator and fills every chunk with its number."""

    def __init__(self) -> None:
        super().__init__()
        self.chunks = 0

    def forward(self, mixture: Tensor, features: None, passes: int) -> Tensor:
        self.chunks += 1
        return torch.full_like(mixture, self.chunks).unsqueeze(1)


class SeparatorTest(unittest.TestCase):
    def test_cpu_tiles_match_unsplit_math_attention(self) -> None:
        # Odd frame counts give both full and partial tiles at multiple strides.
        # Include a batch boundary, a short conditioning signal and nonzero biases.
        for name, config in VARIANTS.items():
            with self.subTest(name):
                separator = random_model(Separator, config)
                mixture = 0.1 * torch.randn(2, 2, 16 * HOP_LENGTH)
                features = torch.randn(2, 13, 2, 1024)
                with (
                    patch("stem_fission.separator.CPU_SPECTRAL_FRAMES", 1000),
                    patch("stem_fission.separator.CPU_BLOCK_TOKENS", 1000),
                    sdpa_kernel(SDPBackend.MATH),
                ):
                    expected = separator(mixture, features, passes=2)
                with (
                    patch("stem_fission.separator.CPU_SPECTRAL_FRAMES", 7),
                    patch("stem_fission.separator.CPU_BLOCK_TOKENS", 37),
                ):
                    actual = separator(mixture, features, passes=2)
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    def test_variants_separate_chunks_with_missing_features(self) -> None:
        mixture = 0.1 * torch.randn(2, 2, SAMPLE_RATE)
        for name, config in VARIANTS.items():
            separator = random_model(Separator, config)
            for frames in (SAMPLE_RATE // HOP_LENGTH, 7):
                with self.subTest(name, frames=frames):
                    stems = separator(mixture, torch.randn(2, frames, 2, 1024), passes=3)
                    self.assertEqual(stems.shape, (2, config.stems, 2, SAMPLE_RATE))
                    self.assertTrue(stems.isfinite().all())

    def test_chunks_in_a_batch_are_independent(self) -> None:
        mixture, features = 0.1 * torch.randn(2, 2, SAMPLE_RATE), torch.randn(2, 100, 2, 1024)
        for name, config in VARIANTS.items():
            with self.subTest(name):
                separator = random_model(Separator, config)
                expected = torch.cat([separator(m[None], f[None]) for m, f in zip(mixture, features)])
                torch.testing.assert_close(separator(mixture, features), expected, rtol=0, atol=1e-5)

    def test_pass_embedding_reaches_frames_without_features(self) -> None:
        separator = random_model(Separator, VARIANTS["refinement"])
        tokens = []
        separator.layers[0].register_forward_pre_hook(lambda layer, inputs: tokens.append(inputs[0]))
        mixture, features = 0.1 * torch.randn(1, 2, SAMPLE_RATE), torch.randn(1, 7, 2, 1024)
        embedding = separator.pass_embedding[0].clone()
        separator(mixture, features)
        separator.pass_embedding.zero_()
        separator(mixture, features)
        torch.testing.assert_close(tokens[0] - tokens[1], embedding.expand_as(tokens[0]), rtol=0, atol=1e-5)


class RotaryTest(unittest.TestCase):
    def test_compiled_rotation_matches_complex_multiply(self) -> None:
        compiled = torch.compile(apply_rotary, backend="eager", fullgraph=True)
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                x = torch.randn(2, 13, 3, 80, dtype=dtype).transpose(1, 2)
                rotary = rotary_embedding(torch.randn(13, 40))
                expected = apply_rotary(x, rotary)
                torch.testing.assert_close(apply_rotary(x, torch.view_as_real(rotary)), expected)
                torch.testing.assert_close(compiled(x, torch.view_as_real(rotary)), expected)


class EncoderTest(unittest.TestCase):
    def test_mel_filters_are_reused_outside_inference_too(self) -> None:
        _mel_filters.cache_clear()
        audio = torch.randn(1, 2400, requires_grad=True)
        with torch.inference_mode():
            expected = log_mel_spectrogram(audio)
        actual = log_mel_spectrogram(audio)
        self.assertEqual(_mel_filters.cache_info().hits, 1)
        torch.testing.assert_close(actual, expected)
        actual.sum().backward()
        self.assertTrue(audio.grad.isfinite().all())

    def test_features_cover_every_frame_of_the_audio(self) -> None:
        encoder = random_model(AudioEncoder, ENCODER)
        for samples in (1, HOP_LENGTH, HOP_LENGTH + 1, SAMPLE_RATE):
            with self.subTest(samples=samples):
                features = encoder(torch.randn(1, 2, samples))
                self.assertEqual(features.shape, (1, -(-samples // HOP_LENGTH), 2, 1024))

    def test_loudest_channel(self) -> None:
        encoder = random_model(AudioEncoder, EncoderConfig(dim=128, depth=1, heads=2, loudest_channel=True))
        loud, quiet = torch.randn(1, 1, SAMPLE_RATE), 0.1 * torch.randn(1, 1, SAMPLE_RATE)
        expected = encoder(loud.expand(-1, 2, -1))
        torch.testing.assert_close(encoder(torch.cat((quiet, loud), dim=1)), expected)
        torch.testing.assert_close(encoder(torch.cat((loud, quiet), dim=1)), expected)


class StemSeparatorTest(unittest.TestCase):
    @torch.inference_mode()
    def test_compile_only_traces_repeated_blocks(self) -> None:
        encoder = random_model(AudioEncoder, ENCODER).eval()
        network = random_model(Separator, VARIANTS["pyramid"]).eval()
        pipeline = StemSeparator(encoder, {("a", "b", "c", "d"): network}, ["a"])
        mixture = 0.1 * torch.randn(1, 2, 10 * HOP_LENGTH)
        expected = network(mixture, encoder(mixture))
        with patch.object(nn.Module, "compile", autospec=True) as compile_block:
            pipeline.compile(backend="eager", fullgraph=True)
        blocks = [*encoder.blocks, *(block for layer in network.layers for block in (layer.time, layer.band))]
        self.assertEqual([call.args[0] for call in compile_block.call_args_list], blocks)
        for call in compile_block.call_args_list:
            self.assertEqual(call.kwargs, {"backend": "eager", "fullgraph": True})
        pipeline.compile(backend="eager", fullgraph=True)
        torch.testing.assert_close(network(mixture, encoder(mixture)), expected)

    def test_joint_model_only_resamples_needed_outputs(self) -> None:
        class Joint(nn.Module):
            def forward(self, mixture, features, passes):
                return torch.stack((mixture * 0.25, mixture * 0.5), dim=1)

        separator = StemSeparator(NoFeatures(), {("a", "b"): Joint()}, ["b"], residual="rest")
        song = torch.randn(2, 4800)
        with patch.object(separator, "_resample", wraps=separator._resample) as resample:
            partial = separator.separate(song, 48000)
            self.assertEqual(resample.call_count, 2)  # input and b
        separator.stems = ("b", "rest", "a")
        complete = separator.separate(song, 48000)
        torch.testing.assert_close(partial["b"], complete["b"])
        separator.stems = ("rest",)
        torch.testing.assert_close(separator.separate(song, 48000)["rest"], complete["rest"])

    def test_window_reuse_preserves_short_last_chunk(self) -> None:
        separator = StemSeparator(NoFeatures(), {("a",): Identity()}, ["a"])
        song = torch.randn(2, 3 * CHUNK_LENGTH + 17)
        with patch.object(separator, "_window", wraps=separator._window) as window:
            stems = separator.separate(song, SAMPLE_RATE)
        self.assertEqual(window.call_count, 3)  # first, interior, partial last
        torch.testing.assert_close(stems["a"], song)

    def test_overlapping_chunks_add_up_to_the_song(self) -> None:
        for extend_edges in (True, False):
            separator = StemSeparator(NoFeatures(), {("a",): Identity()}, ["a"], extend_edges=extend_edges)
            for overlap in (1, 2, 4):
                separator.overlap = overlap
                for samples in (1, CHUNK_LENGTH // 2 + 1, CHUNK_LENGTH, 2 * CHUNK_LENGTH + 100):
                    with self.subTest(extend_edges=extend_edges, overlap=overlap, samples=samples):
                        song = torch.randn(2, samples)
                        torch.testing.assert_close(separator.separate(song, SAMPLE_RATE)["a"], song)

    def test_crossfades_are_continuous(self) -> None:
        lengths = (CHUNK_LENGTH // 2 + 1, CHUNK_LENGTH // 2 + 10000, CHUNK_LENGTH + 1, 2 * CHUNK_LENGTH + 100)
        for extend_edges in (True, False):
            for overlap in (2, 4):
                for samples in lengths:
                    with self.subTest(extend_edges=extend_edges, overlap=overlap, samples=samples):
                        separator = StemSeparator(
                            NoFeatures(), {("a",): Counter()}, ["a"], extend_edges=extend_edges, overlap=overlap
                        )
                        stem = separator.separate(torch.randn(2, samples), SAMPLE_RATE)["a"]
                        self.assertLess(stem.diff().abs().max(), 1e-3)

    def test_stems_have_the_length_of_the_song(self) -> None:
        separator = StemSeparator(NoFeatures(), {("a",): Identity()}, ["a", "rest"], residual="rest")
        for sample_rate, samples in ((48000, 11_520_031), (96000, 23_040_001)):
            with self.subTest(sample_rate=sample_rate, samples=samples):
                stems = separator.separate(torch.zeros(1, samples), sample_rate)
                self.assertEqual([stem.shape for stem in stems.values()], [(2, samples)] * 2)

    def test_residual_completes_the_song(self) -> None:
        separators = {(stem,): random_model(Separator, VARIANTS["refinement"]) for stem in ("a", "b")}
        separator = StemSeparator(random_model(AudioEncoder, ENCODER), separators, ["b", "rest", "a"], residual="rest")
        song = 0.1 * torch.randn(1, 24000)
        stems = separator.separate(song, 48000)
        self.assertEqual(list(stems), ["b", "rest", "a"])
        torch.testing.assert_close(sum(stems.values()), song.expand(2, -1))

    def test_rejects_invalid_input(self) -> None:
        separator = StemSeparator(NoFeatures(), {("a",): Identity()}, ["a"])
        for shape in ((SAMPLE_RATE,), (3, SAMPLE_RATE), (2, 0)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                separator.separate(torch.zeros(shape), SAMPLE_RATE)
        with self.assertRaisesRegex(ValueError, "not guitar"):
            StemSeparator.from_pretrained("v1-Small", stems=["vocals", "guitar"])
        with self.assertRaisesRegex(ValueError, "at least one stem"):
            StemSeparator.from_pretrained("v1-Small", stems=[])


class ModelsTest(unittest.TestCase):
    def test_download_access_error_explains_local_weights(self) -> None:
        error = HTTPError("https://huggingface.co", 401, "Unauthorized", None, None)
        with patch("torch.hub.load_state_dict_from_url", side_effect=error), self.assertRaises(HTTPError) as raised:
            StemSeparator.from_pretrained("v1-Small", device="cpu")
        self.assertIn("--weights-dir", raised.exception.__notes__[0])

    def test_released_models(self) -> None:
        parameters = {"v1-Large": 1_034_064_688, "v1-Small": 443_548_752, "dereverb-v1-Large": 908_617_092}
        for name, model in MODELS.items():
            with self.subTest(name), torch.device("meta"):
                networks = [AudioEncoder(model.encoder)]
                networks += [Separator(model.separator) for _ in model.separator_weights]
                self.assertEqual(sum(p.numel() for n in networks for p in n.parameters()), parameters[name])

    def test_stems(self) -> None:
        self.assertEqual(MODELS["v1-Small"].stems, MODELS["v1-Large"].stems)
        for name, model in MODELS.items():
            with self.subTest(name):
                separated = [stem for stems in model.separator_weights for stem in stems]
                residual = [] if model.residual is None else [model.residual]
                self.assertCountEqual(model.stems, separated + residual)

    def test_default_quality_depends_on_the_model(self) -> None:
        defaults = {"v1-Large": "highest", "v1-Small": "medium", "dereverb-v1-Large": "highest"}
        for name, default in defaults.items():
            for quality in (None, *QUALITY):
                with self.subTest(name, quality=quality), patch("stem_fission.pipeline.load_pretrained"):
                    separator = StemSeparator.from_pretrained(name, quality=quality)
                    self.assertEqual((separator.passes, separator.overlap), QUALITY[quality or default])


class AudioTest(unittest.TestCase):
    def test_wav_files_keep_samples_beyond_full_scale(self) -> None:
        waveform = 2 * torch.randn(2, 1000)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stem.wav"
            save_wav(path, waveform, 48000)
            loaded, sample_rate = load_audio(path)
        self.assertEqual(sample_rate, 48000)
        torch.testing.assert_close(loaded, waveform, rtol=0, atol=0)

    def test_reads_integer_wav_files(self) -> None:
        samples = torch.tensor([[-(2**15), -1, 0, 1, 2**15 - 1], [5, 4, 3, 2, 1]])
        for width in (2, 3, 4):
            with self.subTest(bits=8 * width), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "song.wav"
                with wave.open(str(path), "wb") as file:
                    file.setparams((2, width, 44100, 0, "NONE", None))
                    for sample in samples.T.flatten().tolist():
                        file.writeframesraw(sample.to_bytes(2, "little", signed=True).rjust(width, b"\0"))
                loaded, sample_rate = load_audio(path)
                self.assertEqual(sample_rate, 44100)
                torch.testing.assert_close(loaded, samples / 2**15, rtol=0, atol=0)

    def test_leaves_unusual_wav_files_to_torchcodec(self) -> None:
        def chunk(name: bytes, content: bytes) -> bytes:
            return name + struct.pack("<I", len(content)) + content

        header = struct.pack("<HHIIHH", 1, 2, 44100, 176400, 4, 16)
        header_chunk, data_chunk = chunk(b"fmt ", header), chunk(b"data", bytes(8))
        files = {
            "not a WAV file": b"AVI " + header_chunk + data_chunk,
            "no header": b"WAVE" + data_chunk,
            "short header": b"WAVE" + chunk(b"fmt ", header[:10]) + data_chunk,
            "short extensible header": b"WAVE" + chunk(b"fmt ", b"\xfe\xff" + header[2:]) + data_chunk,
            "no channels": b"WAVE" + chunk(b"fmt ", header[:2] + b"\0\0" + header[4:]) + data_chunk,
            "no data": b"WAVE" + header_chunk,
            "no samples": b"WAVE" + header_chunk + chunk(b"data", b""),
        }
        for name, content in files.items():
            with (
                self.subTest(name),
                tempfile.TemporaryDirectory() as directory,
                patch("torchcodec.decoders.AudioDecoder") as decoder,
            ):
                path = Path(directory) / "song.wav"
                path.write_bytes(chunk(b"RIFF", content))
                load_audio(path)
                decoder.assert_called_once_with(path)

    def test_saves_an_empty_waveform(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stem.wav"
            save_wav(path, torch.zeros(2, 0), 44100)
            self.assertTrue(path.read_bytes().endswith(b"data" + bytes(4)))


class CommandLineTest(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.song = torch.randn(2, 1000)

    def run_cli(self, *arguments: str | Path) -> None:
        separator = StemSeparator(NoFeatures(), {("vocals",): Identity()}, ["vocals"])
        self.stderr = io.StringIO()
        with (
            patch.object(StemSeparator, "from_pretrained", return_value=separator) as self.from_pretrained,
            patch("sys.argv", ["stem-fission", *map(str, arguments)]),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(self.stderr),
        ):
            cli.main()

    def test_writes_stems_of_every_song(self) -> None:
        songs = [self.directory / name for name in ("a.wav", "b.wav")]
        for song in songs:
            save_wav(song, self.song, 44100)
        self.run_cli(*songs, "--output-dir", self.directory / "separated")
        for name in ("a", "b"):
            stem, sample_rate = load_audio(self.directory / "separated" / name / "vocals.wav")
            self.assertEqual(sample_rate, 44100)
            torch.testing.assert_close(stem, self.song)

    def test_defaults_to_the_large_model_at_its_own_quality(self) -> None:
        song = self.directory / "song.wav"
        save_wav(song, self.song, 44100)
        self.run_cli(song, "--output-dir", self.directory / "out")
        self.assertEqual(self.from_pretrained.call_args.args, ("v1-Large",))
        self.assertIsNone(self.from_pretrained.call_args.kwargs["quality"])
        self.assertIsNone(self.from_pretrained.call_args.kwargs["dtype"])

    def test_precision_and_compile_are_independent(self) -> None:
        song = self.directory / "song.wav"
        save_wav(song, self.song, 44100)
        with patch.object(StemSeparator, "compile") as compile_blocks:
            self.run_cli(song, "--output-dir", self.directory / "out", "--dtype", "float16")
            compile_blocks.assert_not_called()
            self.assertIs(self.from_pretrained.call_args.kwargs["dtype"], torch.float16)
            self.run_cli(song, "--output-dir", self.directory / "out", "--compile")
            compile_blocks.assert_called_once_with()
            self.assertIsNone(self.from_pretrained.call_args.kwargs["dtype"])

    def test_never_overwrites_a_song(self) -> None:
        song = self.directory / "song.wav"
        save_wav(song, self.song, 44100)
        for name, songs in {"vocals": [], "song": [song]}.items():
            with self.subTest(name):
                overwritten = self.directory / name / "vocals.wav"
                overwritten.parent.mkdir()
                save_wav(overwritten, self.song, 44100)
                with self.assertRaises(SystemExit):
                    self.run_cli(*songs, overwritten, "--output-dir", self.directory)
                torch.testing.assert_close(load_audio(overwritten)[0], self.song, rtol=0, atol=0)

    def test_checks_songs_before_loading_the_model(self) -> None:
        with self.assertRaises(SystemExit):
            self.run_cli(self.directory / "missing.wav")
        self.from_pretrained.assert_not_called()

    def test_rejects_dot_and_parent_directory_stems(self) -> None:
        for name in ("..wav", "...wav"):
            with self.subTest(name):
                song = self.directory / name
                save_wav(song, self.song, 44100)
                with self.assertRaises(SystemExit):
                    self.run_cli(song, "--output-dir", self.directory / "out")
                self.from_pretrained.assert_not_called()

    def test_rejects_output_hard_linked_to_another_song(self) -> None:
        first, second = self.directory / "first.wav", self.directory / "second.wav"
        save_wav(first, self.song, 44100)
        save_wav(second, -self.song, 44100)
        output = self.directory / "first" / "vocals.wav"
        output.parent.mkdir()
        output.hardlink_to(second)
        with self.assertRaises(SystemExit):
            self.run_cli(first, second, "--output-dir", self.directory)
        self.from_pretrained.assert_not_called()
        torch.testing.assert_close(load_audio(second)[0], -self.song, rtol=0, atol=0)

    def test_notes_cpu_fallback_only_when_device_is_omitted(self) -> None:
        song = self.directory / "song.wav"
        save_wav(song, self.song, 44100)
        self.run_cli(song, "--output-dir", self.directory / "out")
        self.assertIn("--device", self.stderr.getvalue())
        self.run_cli(song, "--device", "cpu", "--output-dir", self.directory / "out")
        self.assertEqual(self.stderr.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
