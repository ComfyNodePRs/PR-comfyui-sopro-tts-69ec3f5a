from __future__ import annotations

from typing import Any

import torch
from comfy import model_management
from comfy_api.latest import io

try:
    from sopro import SoproTTS as _SoproTTS
except ImportError as import_error:
    _SoproTTS = None
    _SOPRO_IMPORT_ERROR = import_error
else:
    _SOPRO_IMPORT_ERROR = None


SoproModelIO = io.Custom("SOPRO_MODEL")
SoproReferenceIO = io.Custom("SOPRO_REFERENCE")

_CATEGORY = "audio/sopro"
_DEFAULT_MODEL = "samuel-vitorino/sopro-v2-turbo"
_LANGUAGES = ["auto", "en", "pt", "fr", "de"]


def _sopro_class():
    if _SoproTTS is None:
        raise RuntimeError(
            "The 'sopro' package is not installed. Install this node's requirements "
            "with: python -m pip install -r requirements.txt"
        ) from _SOPRO_IMPORT_ERROR
    return _SoproTTS


def _model_device(device: str) -> torch.device:
    if device == "auto":
        return model_management.get_torch_device()
    return torch.device(device)


def _reference_waveform(audio: dict[str, Any]) -> tuple[torch.Tensor, int]:
    waveform = audio["waveform"]
    sample_rate = int(audio["sample_rate"])
    if waveform.ndim != 3:
        raise ValueError(
            "SoPro reference audio must have ComfyUI's [batch, channels, samples] shape; "
            f"received {tuple(waveform.shape)}."
        )
    if waveform.shape[-1] == 0:
        raise ValueError("SoPro reference audio is empty.")
    return waveform.mean(dim=(0, 1)), sample_rate


def _comfy_audio(waveform: torch.Tensor, sample_rate: int) -> dict[str, Any]:
    waveform = waveform.detach()
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0).unsqueeze(0)
    elif waveform.ndim == 2:
        waveform = waveform.unsqueeze(0)
    elif waveform.ndim != 3:
        raise ValueError(
            "SoPro returned an unsupported waveform shape; expected [samples], "
            f"[channels, samples], or [batch, channels, samples], received {tuple(waveform.shape)}."
        )
    return {
        "waveform": waveform.to(device="cpu", dtype=torch.float32),
        "sample_rate": int(sample_rate),
    }


class SoproLoadModel(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="Sopro_LoadModel",
            display_name="Load SoPro Model",
            category=_CATEGORY,
            description=(
                "Loads a SoPro voice-cloning TTS model. A Hugging Face model is downloaded "
                "on first use; a local artifact directory can be used instead."
            ),
            search_aliases=["SoPro TTS loader", "voice cloning model"],
            inputs=[
                io.String.Input(
                    "model",
                    default=_DEFAULT_MODEL,
                    tooltip="Hugging Face repository ID or local SoPro artifact directory.",
                ),
                io.Combo.Input(
                    "device",
                    options=["auto", "cpu", "cuda", "mps"],
                    default="auto",
                    tooltip="Auto uses ComfyUI's current torch device.",
                ),
                io.Combo.Input(
                    "quantization",
                    options=["none", "int8"],
                    default="none",
                    tooltip="Int8 quantizes the autoregressive weights and is supported on CPU only.",
                    advanced=True,
                ),
                io.String.Input(
                    "revision",
                    default="",
                    tooltip="Optional Hugging Face branch, tag, or commit. Ignored for local directories.",
                    advanced=True,
                ),
            ],
            outputs=[SoproModelIO.Output("sopro_model", display_name="model")],
        )

    @classmethod
    def execute(
        cls,
        model: str,
        device: str,
        quantization: str,
        revision: str,
    ) -> io.NodeOutput:
        model = model.strip()
        if not model:
            raise ValueError("A Hugging Face model ID or local model directory is required.")
        sopro_model = _sopro_class().from_pretrained(
            model,
            device=_model_device(device),
            revision=revision.strip() or None,
            quantization="int8" if quantization == "int8" else None,
        )
        return io.NodeOutput(sopro_model)


class SoproPrepareReference(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="Sopro_PrepareReference",
            display_name="Prepare SoPro Voice Reference",
            category=_CATEGORY,
            description=(
                "Encodes reference speech for reuse. SoPro recommends a clean 5–20 second voice clip. "
                "Batches and channels are mixed to one mono reference."
            ),
            search_aliases=["SoPro voice clone", "speaker reference"],
            inputs=[
                SoproModelIO.Input("sopro_model", display_name="model"),
                io.Audio.Input("reference_audio"),
                io.Float.Input(
                    "reference_seconds",
                    default=15.0,
                    min=1.0,
                    max=120.0,
                    step=0.5,
                    tooltip="Target amount of reference audio retained by SoPro's pause-aware crop.",
                ),
                io.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=0xFFFFFFFFFFFFFFFF,
                    control_after_generate=True,
                    tooltip="Controls the tiny room-tone fill SoPro may add while preparing a reference.",
                    advanced=True,
                ),
            ],
            outputs=[SoproReferenceIO.Output("sopro_reference", display_name="reference")],
        )

    @classmethod
    def execute(
        cls,
        sopro_model: Any,
        reference_audio: dict[str, Any],
        reference_seconds: float,
        seed: int,
    ) -> io.NodeOutput:
        waveform, sample_rate = _reference_waveform(reference_audio)
        torch.manual_seed(int(seed))
        reference = sopro_model.prepare_reference(
            ref_audio=waveform,
            sample_rate=sample_rate,
            seconds=float(reference_seconds),
        )
        return io.NodeOutput(reference)


class SoproSynthesize(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="Sopro_Synthesize",
            display_name="SoPro Text to Speech",
            category=_CATEGORY,
            description=(
                "Generates cloned speech with SoPro. Streaming mode uses the causal path internally, "
                "then joins its chunks into a normal ComfyUI AUDIO output."
            ),
            search_aliases=["SoPro TTS", "text to speech", "voice clone"],
            inputs=[
                SoproModelIO.Input("sopro_model", display_name="model"),
                SoproReferenceIO.Input("sopro_reference", display_name="reference"),
                io.String.Input(
                    "text",
                    default="Hello! This is SoPro text to speech.",
                    multiline=True,
                    dynamic_prompts=True,
                ),
                io.Combo.Input(
                    "language",
                    options=_LANGUAGES,
                    default="auto",
                    tooltip="Optional language hint: English, European Portuguese, French, or German.",
                ),
                io.Combo.Input(
                    "generation_mode",
                    options=["offline", "streaming"],
                    default="offline",
                    tooltip="Offline gives the best quality. Streaming can reduce generation latency and memory.",
                ),
                io.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=0xFFFFFFFFFFFFFFFF,
                    control_after_generate=True,
                    tooltip="Random seed used for semantic sampling and acoustic noise.",
                ),
                io.Float.Input(
                    "temperature",
                    default=0.8,
                    min=0.01,
                    max=2.0,
                    step=0.05,
                    advanced=True,
                ),
                io.Float.Input(
                    "top_p",
                    default=0.9,
                    min=0.01,
                    max=1.0,
                    step=0.01,
                    advanced=True,
                ),
                io.Int.Input(
                    "top_k",
                    default=25,
                    min=1,
                    max=4375,
                    step=1,
                    advanced=True,
                ),
                io.Int.Input(
                    "steps",
                    default=2,
                    min=1,
                    max=64,
                    step=1,
                    tooltip="Acoustic solver steps. Higher values may improve difficult references at a speed cost.",
                    advanced=True,
                ),
                io.Float.Input(
                    "max_seconds",
                    default=30.0,
                    min=1.0,
                    max=300.0,
                    step=1.0,
                    tooltip="Maximum duration per text segment. Long text is split into multiple segments.",
                    advanced=True,
                ),
                io.Float.Input(
                    "min_seconds",
                    default=0.4,
                    min=0.0,
                    max=30.0,
                    step=0.1,
                    advanced=True,
                ),
                io.Int.Input(
                    "stream_chunk_frames",
                    default=64,
                    min=4,
                    max=1024,
                    step=4,
                    tooltip="Streaming acoustic chunk size. Must be a multiple of the model's hop ratio.",
                    advanced=True,
                ),
            ],
            outputs=[io.Audio.Output("audio")],
        )

    @classmethod
    def execute(
        cls,
        sopro_model: Any,
        sopro_reference: Any,
        text: str,
        language: str,
        generation_mode: str,
        seed: int,
        temperature: float,
        top_p: float,
        top_k: int,
        steps: int,
        max_seconds: float,
        min_seconds: float,
        stream_chunk_frames: int,
    ) -> io.NodeOutput:
        if not text.strip():
            raise ValueError("SoPro text cannot be empty.")

        torch.manual_seed(int(seed))
        generation_args = {
            "ref": sopro_reference,
            "lang": None if language == "auto" else language,
            "temperature": float(temperature),
            "top_p": float(top_p),
            "top_k": int(top_k),
            "steps": int(steps),
            "max_seconds": float(max_seconds),
            "min_seconds": float(min_seconds),
        }
        if generation_mode == "streaming":
            chunks = list(
                sopro_model.stream(
                    text,
                    chunk_frames=int(stream_chunk_frames),
                    **generation_args,
                )
            )
            waveform = (
                torch.cat(chunks, dim=-1)
                if chunks
                else torch.zeros(1, device=sopro_model.device, dtype=torch.float32)
            )
        else:
            waveform = sopro_model.synthesize(text, **generation_args)

        return io.NodeOutput(_comfy_audio(waveform, sopro_model.sample_rate))


__all__ = ["SoproLoadModel", "SoproPrepareReference", "SoproSynthesize"]
