"""Continue H3 video by fixing a phase-matched span of the source latent."""

import torch

import node_helpers
from comfy.nested_tensor import NestedTensor
from comfy.ldm.minimax.model import FRAME_PER_TOKEN
from comfy_api.latest import ComfyExtension, io
from comfy_extras.nodes_minimax_h3 import _empty_av_latent, _resize

from .audio_context import AUDIO_CONTEXT_OPTIONS, apply_audio_context
from .references import build_reference_conditioning
from .trim_av_context import H3TrimAVContext

WEB_DIRECTORY = "./web"


def _source_video(first_latent, index):
    video = first_latent["samples"]
    if isinstance(video, NestedTensor):
        streams = video.unbind()
        if len(streams) != 2 or streams[1].ndim != 4 or streams[1].shape[:3] != (1, 32, 2):
            raise ValueError("Expected a MiniMax H3 AV latent with video and audio streams.")
        video = streams[0]
    if not isinstance(video, torch.Tensor):
        raise ValueError("Connect a clean MiniMax H3 video latent or a sampled H3 AV latent.")
    if video.ndim == 4:
        video = video.unsqueeze(2)
    if video.ndim != 5 or video.shape[:2] != (1, 24):
        raise ValueError(f"Expected H3 video [1, 24, T, H, W] or [1, 24, H, W], got {tuple(video.shape)}.")
    if video.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"Expected FP16, BF16 or FP32 H3 video, got {video.dtype}.")
    time, height, width = video.shape[2:]
    if min(height, width) < 2 or height % 2 or width % 2:
        raise ValueError("FL2VA requires even latent dimensions (pixel width and height divisible by 32).")
    if not -time <= index < time:
        raise ValueError(f"source_index {index} is outside the input's {time} latent time steps.")
    return video, index % time


def _context_image(vae, video, index):
    """Decode the source token at its original temporal phase and pick its last frame."""
    if video.shape[2] == 1:
        return vae.decode(video)[:, 0]

    phase_count = len(FRAME_PER_TOKEN)
    core = getattr(vae, "first_stage_model", None)
    if (getattr(core, "tokens_chunk_size", None) == phase_count
            and getattr(core, "clip_length", None) == sum(FRAME_PER_TOKEN)
            and getattr(core, "token_overlap", None) == 2
            and getattr(core, "token_drop", None) == 3
            and not getattr(core, "noncausal", False)
            and video.shape[2] % phase_count == 2):
        # The first two tokens of a chunk may also be decoded by the preceding
        # chunk. Start on its boundary and include the current chunk's lookahead.
        start = max(0, (index - core.token_overlap) // phase_count * phase_count)
        chunks = 2 if index - start >= phase_count else 1
        end = start + chunks * phase_count + core.token_overlap
        video = video[:, :, start:end].contiguous()
        index -= start
    frame = sum(FRAME_PER_TOKEN[i % phase_count] for i in range(index + 1)) - 1
    decoded = vae.decode(video)
    if frame >= decoded.shape[1]:
        raise ValueError("Decoded video does not match the H3 time grid. Connect a matching first_image or use standalone.")
    return decoded[:, frame].clone()


class MiniMaxH3FirstLatentPhaseLock(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3FirstLatentPhaseLock",
            display_name="MiniMax H3 First Latent Phase Lock",
            category="model/conditioning/minimax",
            description="Copy the final VAE phase group directly into the start of the new clip.",
            inputs=[
                io.Clip.Input("clip"), io.Vae.Input("vae"), io.Latent.Input("first_latent"),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True),
                io.Int.Input("length", default=124, min=5, max=3600, step=17),
                io.Int.Input("source_index", default=-1, min=-3600, max=3600,
                             tooltip="Last source token in the overlap. -1 includes the true clip tail."),
                io.Combo.Input("lock_window", options=["through_selected", "opening_only"],
                               default="through_selected",
                               tooltip="Both start at phase zero. through_selected also locks the original motion up to source_index."),
                io.Combo.Input("qwen_image", options=["source_token", "source_frame"],
                               default="source_frame",
                               tooltip="source_token uses the old node's decode of the phase-zero token. source_frame uses its frame in the source video."),
                io.Combo.Input("ref_image_size", options=["match", "max"], default="match"),
                io.Combo.Input("audio_mode", options=["past_context", "locked_overlap"], default="past_context"),
                io.Combo.Input("audio_context_frames", options=list(AUDIO_CONTEXT_OPTIONS), default="36"),
                io.Image.Input("last_frame", optional=True),
                io.Autogrow.Input("ref_images", optional=True, template=io.Autogrow.TemplatePrefix(
                    input=io.Image.Input("ref_image"), prefix="ref_image_", min=0, max=9)),
                io.Image.Input("source_frames", optional=True,
                               tooltip="For source_frame, connect the entire untrimmed decoded source clip. The node selects the matching frame."),
                io.Int.Input("audio_context_offset_frames", default=-1, min=-1, step=1, optional=True,
                             tooltip="past_context only. -1 aligns to source_tail_trim, 0 uses the untrimmed audio tail, and positive values specify the source tail trim in video frames."),
            ],
            outputs=[io.Conditioning.Output(display_name="positive"), io.Latent.Output(display_name="latent"),
                     io.Int.Output(display_name="trim_frames"), io.Int.Output(display_name="source_tail_trim")],
        )

    @classmethod
    def execute(cls, clip, vae, first_latent, prompt, length, source_index=-1, ref_image_size="match",
                audio_context_frames="36", audio_mode="past_context", lock_window="through_selected",
                qwen_image="source_frame", last_frame=None, ref_images=None, source_frames=None,
                audio_context_offset_frames=-1):
        source, end = _source_video(first_latent, source_index)
        if getattr(vae, "latent_channels", 24) != 24:
            raise ValueError("Connect the MiniMax H3 video VAE.")
        phases = len(FRAME_PER_TOKEN)
        start = end - end % phases
        start_frame = start // phases * sum(FRAME_PER_TOKEN)
        cycles, remainder = divmod(source.shape[2], phases)
        source_length = cycles * sum(FRAME_PER_TOKEN) + sum(FRAME_PER_TOKEN[:remainder])
        if lock_window not in ("through_selected", "opening_only") or qwen_image not in ("source_token", "source_frame"):
            raise ValueError("Unknown video lock or Qwen image mode.")
        count = end - start + 1 if lock_window == "through_selected" else 1
        anchor = source[:, :, start:start + count].detach().clone(memory_format=torch.contiguous_format)
        height, width = (d * 16 for d in source.shape[-2:])
        target, frame_count = _empty_av_latent(width, height, length)
        video, audio = target["samples"].unbind()
        if video.shape[2] <= count:
            raise ValueError("Increase length to leave at least one new video token after the locked overlap.")
        video[:, :, :count].copy_(anchor)
        video_mask = video.new_ones((1, 1, video.shape[2], 1, 1))
        video_mask[:, :, :count] = 0
        # past_context has no head trim. Use the same source boundary the
        # Trim output will report, including its minimum of one retained frame.
        source_overlap = source_length - start_frame
        tail_trim = min(source_length - 1, source_overlap)
        offset_frames = tail_trim if audio_context_offset_frames == -1 else audio_context_offset_frames
        audio_mask, audio_keyframe, trim_frames = apply_audio_context(
            first_latent, audio, audio_context_frames, audio_mode,
            source_frames=source_length, offset_frames=offset_frames,
        )
        # locked_overlap already removes frames at the head of the next clip.
        if trim_frames:
            tail_trim = min(source_length - 1, max(0, source_overlap - trim_frames))
        target["noise_mask"] = NestedTensor((video_mask, audio_mask))
        keyframes = [{"resolved_frame_index": 0, "latent": anchor}]

        if qwen_image == "source_token":
            image = vae.decode(anchor[:, :, :1].contiguous())[:, 0]
        elif source_frames is None:
            image = _context_image(vae, source, start)
        else:
            if source_frames.ndim != 4 or source_frames.shape[:3] != (source_length, height, width) or source_frames.shape[-1] < 3:
                raise ValueError(f"source_frames needs the full untrimmed {source_length}-frame source at {width}x{height}.")
            image = source_frames[start_frame:start_frame + 1, ..., :3]
        images = [image]
        if last_frame is not None:
            last_image = _resize(last_frame[:1], width, height, "center")
            images.append(last_image)
            keyframes.append({"resolved_frame_index": frame_count - 1, "latent": vae.encode(last_image)})
        if audio_keyframe is not None:
            keyframes.append(audio_keyframe)
        payload = {"minimax_keyframes": keyframes}
        if ref_images and any(v is not None for v in ref_images.values()):
            positive, payload["minimax_refs"] = build_reference_conditioning(
                clip, prompt, images, ref_images, width, height, ref_image_size, vae)
        else:
            positive = clip.encode_from_tokens_scheduled(clip.tokenize(prompt, images=images))
        return io.NodeOutput(node_helpers.conditioning_set_values(positive, payload), target, trim_frames, tail_trim)


class PhaseLockExtension(ComfyExtension):
    async def get_node_list(self):
        return [MiniMaxH3FirstLatentPhaseLock, H3TrimAVContext]


async def comfy_entrypoint():
    return PhaseLockExtension()


