"""Carry sampled H3 stereo latents on the native 40 Hz audio clock."""

import torch

from comfy.nested_tensor import NestedTensor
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
