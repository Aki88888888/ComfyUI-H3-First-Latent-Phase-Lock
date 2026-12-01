"""Carry sampled H3 stereo latents on the native 40 Hz audio clock."""

import torch

from comfy.nested_tensor import NestedTensor
from comfy_api.latest import io
from comfy_extras.nodes_minimax_h3 import AUDIO_LATENT_FPS, FPS


def apply_audio_context(first_latent, target_audio, audio_context_frames, audio_mode):
    """Return the audio noise mask, optional historical keyframe and shared trim count."""
    if str(audio_context_frames) not in ("0", "12", "18", "24"):
        raise ValueError("audio_context_frames must be 0, 12, 18 or 24 at 24 fps.")
    if audio_mode not in ("past_context", "locked_overlap"):
        raise ValueError("audio_mode must be past_context or locked_overlap.")
    frames = int(audio_context_frames)
    if not frames:
        return target_audio.new_ones((1, 1, 1, 1)), None, 0

    samples = first_latent["samples"]
    if not isinstance(samples, NestedTensor) or len(samples.unbind()) != 2:
        raise ValueError("Audio inheritance needs a sampled H3 AV latent. For video-only input, set audio_context_frames to 0.")
    source_audio = samples.unbind()[1]
    if source_audio.ndim != 4 or source_audio.shape[:3] != (1, 32, 2):
        raise ValueError("Expected stereo H3 audio latent [1, 32, 2, T].")
    if source_audio.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("Expected an FP16, BF16 or FP32 H3 audio latent.")

    # At 24 fps these three windows land exactly on ticks 20, 30 and 40.
    count = frames * AUDIO_LATENT_FPS // FPS
    if source_audio.shape[-1] < count:
        raise ValueError(f"The previous clip has {source_audio.shape[-1]} audio tokens; this window needs {count}. Choose a shorter context.")
    tail = source_audio[..., -count:].detach()
    if audio_mode == "past_context":
        # PackedLayout positions native cond_audio at origin + frame_index * 40/24.
        # The two stereo streams end on tick -1. New audio and video start on tick 0.
        guide = {"resolved_frame_index": -frames, "audio_latent": tail.clone(memory_format=torch.contiguous_format)}
        return target_audio.new_ones((1, 1, 1, 1)), guide, 0

    if target_audio.shape[-1] <= count:
        raise ValueError("The locked overlap must be shorter than the new clip. Increase length or choose a shorter context.")
    target_audio[..., :count].copy_(tail)
    mask = target_audio.new_ones((1, 1, 1, target_audio.shape[-1]))
    mask[..., :count] = 0
    return mask, None, frames


class H3TrimAVContext(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3TrimAVContext",
            display_name="MiniMax H3 Trim AV Context",
            category="model/conditioning/minimax",
            description="Remove the locked overlap from the decoded continuation's video and audio before joining clips at 24 fps.",
            inputs=[
                io.Image.Input("images", tooltip="Decoded frames of the new clip at native 24 fps."),
                io.Audio.Input("audio", tooltip="Decoded audio of the same new clip."),
                io.Int.Input("trim_frames", default=0, min=0, max=24, force_input=True,
                             tooltip="Connect trim_frames from the first-latent conditioning node."),
                io.Boolean.Input("align_audio_to_video", default=True,
                                 tooltip="Fit the audio end to the retained frame duration. Crop surplus samples or pad missing samples with silence from native 40 Hz rounding."),
            ],
            outputs=[io.Image.Output(display_name="images"), io.Audio.Output(display_name="audio")],
        )

    @classmethod
    def execute(cls, images, audio, trim_frames, align_audio_to_video=True):
        if trim_frames not in (0, 12, 18, 24):
            raise ValueError("trim_frames must be the 0, 12, 18 or 24 output from the conditioning node.")
        if trim_frames == 0 and not align_audio_to_video:
            return io.NodeOutput(images, audio)
        waveform = audio["waveform"]
        sample_rate = int(audio["sample_rate"])
        if sample_rate <= 0:
            raise ValueError("Audio sample_rate must be positive.")
        samples_to_cut = round(trim_frames * sample_rate / FPS)
        if trim_frames >= images.shape[0] or samples_to_cut >= waveform.shape[-1]:
            raise ValueError("Overlap trim would consume the whole clip. Connect both decoded streams from the new clip.")
        kept_images = images[trim_frames:] if trim_frames else images
        kept_waveform = waveform[..., samples_to_cut:] if samples_to_cut else waveform
        if align_audio_to_video:
            desired_samples = round(kept_images.shape[0] * sample_rate / FPS)
            delta = desired_samples - kept_waveform.shape[-1]
            # Native H3 rounds whole audio tokens; allow one more PCM sample for cut-point rounding.
            if abs(delta) > sample_rate / (2 * AUDIO_LATENT_FPS) + 1:
                raise ValueError("Audio/video lengths differ by more than H3 grid rounding. Connect the matching decoded clip, or turn off align_audio_to_video to preserve its audio duration.")
            if delta > 0:
                kept_waveform = torch.nn.functional.pad(kept_waveform, (0, delta))
            elif delta < 0:
                kept_waveform = kept_waveform[..., :desired_samples]
        kept_audio = audio if kept_waveform is waveform else {**audio, "waveform": kept_waveform}
        return io.NodeOutput(kept_images, kept_audio)
