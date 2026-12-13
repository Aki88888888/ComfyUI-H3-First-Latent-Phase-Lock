"""Carry sampled H3 stereo latents on the native 40 Hz audio clock."""

import torch

from comfy.nested_tensor import NestedTensor
from comfy_extras.nodes_minimax_h3 import AUDIO_LATENT_FPS, FPS

AUDIO_CONTEXT_FRAMES = (0, 12, 18, 24, 36, 48, 72)
AUDIO_CONTEXT_OPTIONS = tuple(map(str, AUDIO_CONTEXT_FRAMES))


def _past_context_end(total_tokens, source_frames, offset_frames):
    if offset_frames == 0:
        return total_tokens

    # The native H3 audio decoder yields 800 samples per token at 32 kHz.
    # Trim first cuts from the decoded end, then fits the PCM to the video.
    # Any silence it appends cannot provide additional history tokens.
    sample_rate = 32000
    samples_per_token = sample_rate // AUDIO_LATENT_FPS
    cut_samples = round(offset_frames * sample_rate / FPS)
    video_end = round((source_frames - offset_frames) * sample_rate / FPS)
    audio_end = total_tokens * samples_per_token - cut_samples
    end_samples = max(0, min(video_end, audio_end))
    return round(end_samples / samples_per_token)


def apply_audio_context(first_latent, target_audio, audio_context_frames, audio_mode, *, source_frames, offset_frames):
    """Return the audio noise mask, optional historical keyframe and shared trim count."""
    if str(audio_context_frames) not in AUDIO_CONTEXT_OPTIONS:
        raise ValueError(f"audio_context_frames must be one of {', '.join(AUDIO_CONTEXT_OPTIONS)} at 24 fps.")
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

    # The supported durations are multiples of 3 frames and map to whole audio tokens.
    count = frames * AUDIO_LATENT_FPS // FPS
    if audio_mode == "past_context":
        if offset_frames < 0:
            raise ValueError("audio_context_offset_frames must be -1 (auto) or nonnegative.")
        end = _past_context_end(source_audio.shape[-1], source_frames, offset_frames)
        tail = source_audio[..., max(0, end - count):end]
        mask = target_audio.new_ones((1, 1, 1, 1))
        if not tail.shape[-1]:
            return mask, None, 0
        # PackedLayout uses 40/24 ticks per frame. A shortened window may
        # start on a fractional video frame so its last tick is still -1.
        guide = {
            "resolved_frame_index": -frames if tail.shape[-1] == count else -tail.shape[-1] * FPS / AUDIO_LATENT_FPS,
            "audio_latent": tail.detach().clone(memory_format=torch.contiguous_format),
        }
        return mask, guide, 0

    if source_audio.shape[-1] < count:
        raise ValueError(f"The previous clip has {source_audio.shape[-1]} audio tokens; this window needs {count}. Choose a shorter context.")
    tail = source_audio[..., -count:].detach()
    if target_audio.shape[-1] <= count:
        raise ValueError("The locked overlap must be shorter than the new clip. Increase length or choose a shorter context.")
    target_audio[..., :count].copy_(tail)
    mask = target_audio.new_ones((1, 1, 1, target_audio.shape[-1]))
    mask[..., :count] = 0
    return mask, None, frames
