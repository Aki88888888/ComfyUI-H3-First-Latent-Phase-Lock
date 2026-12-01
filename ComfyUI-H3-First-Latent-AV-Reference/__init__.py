"""Native MiniMax H3 conditioning with a locked opening latent and optional AV history."""

import torch

import node_helpers
from comfy.nested_tensor import NestedTensor
from comfy_api.latest import ComfyExtension, io
from comfy_extras.nodes_minimax_h3 import _empty_av_latent, _resize

from .audio_context import H3TrimAVContext, apply_audio_context
from .references import build_reference_conditioning


def _source_token(first_latent, index):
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
    return video[:, :, index].unsqueeze(2).detach().clone(memory_format=torch.contiguous_format)


class MiniMaxH3FirstLatentAVReference(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3FirstLatentAVReference",
            display_name="MiniMax H3 FL2VA First Latent + References & Audio",
            category="model/conditioning/minimax",
            description=(
                "Lock the first video token and optionally supply Ref2VA images and previous audio. "
                "Qwen sees the decoded first token, then the optional end image, then the connected references."
            ),
            inputs=[
                io.Clip.Input("clip"),
                io.Vae.Input("vae", tooltip="MiniMax H3 video VAE."),
                io.Latent.Input("first_latent", tooltip="Clean H3 video or sampled H3 AV latent. Audio history uses the AV tail."),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True),
                io.Int.Input("length", default=124, min=5, max=3600, step=17,
                             tooltip="Output frames at 24 fps. Rounds up to the H3 grid (5, 22, 39, ...)."),
                io.Int.Input("source_index", default=-1, min=-3600, max=3600,
                             tooltip="Input video token to copy to time zero. -1 uses the last token. Audio always comes from the tail."),
                io.Combo.Input("ref_image_size", options=["match", "max"], default="match",
                               tooltip="Reference size follows the native H3 match (target area) or max (2048 short edge) policy."),
                io.Combo.Input("audio_context_frames", options=["0", "12", "18", "24"], default="0",
                               tooltip="Duration of previous audio at 24 fps. 0 disables audio inheritance."),
                io.Combo.Input("audio_mode", options=["locked_overlap", "past_context"], default="locked_overlap",
                               tooltip="past_context places audio before the new clip. locked_overlap copies and locks it inside the clip; trim the opening from both decoded streams when joining."),
                io.Image.Input("last_frame", optional=True, tooltip="Optional FL2VA end image. Occupies <Picture 2> when connected."),
                io.Autogrow.Input("ref_images", optional=True, template=io.Autogrow.TemplatePrefix(
                    input=io.Image.Input("ref_image", tooltip="One reference still per socket, in numeric socket order."),
                    prefix="ref_image_", min=0, max=9)),
            ],
            outputs=[io.Conditioning.Output(display_name="positive"), io.Latent.Output(display_name="latent"),
                     io.Int.Output(display_name="trim_frames")],
        )

    @classmethod
    def execute(cls, clip, vae, first_latent, prompt, length, source_index=-1, ref_image_size="match",
                audio_context_frames="0", audio_mode="locked_overlap", last_frame=None, ref_images=None):
        first = _source_token(first_latent, source_index)
        height, width = (dim * 16 for dim in first.shape[-2:])
        if getattr(vae, "latent_channels", 24) != 24:
            raise ValueError("Connect the MiniMax H3 video VAE to the vae input.")
        target, frame_count = _empty_av_latent(width, height, length)
        video, audio = target["samples"].unbind()
        audio_mask, audio_keyframe, trim_frames = apply_audio_context(first_latent, audio, audio_context_frames, audio_mode)
        video[:, :, :1].copy_(first)
        video_mask = video.new_ones((1, 1, video.shape[2], 1, 1))
        video_mask[:, :, 0] = 0
        target["noise_mask"] = NestedTensor((video_mask, audio_mask))

        images = [vae.decode(first)[:, 0]]
        keyframes = [{"resolved_frame_index": 0, "latent": first}]
        if last_frame is not None:
            last_image = _resize(last_frame[:1], width, height, "center")
            images.append(last_image)
            keyframes.append({"resolved_frame_index": frame_count - 1, "latent": vae.encode(last_image)})
        if audio_keyframe is not None:
            keyframes.append(audio_keyframe)

        payload = {"minimax_keyframes": keyframes}
        if ref_images and any(image is not None for image in ref_images.values()):
            positive, payload["minimax_refs"] = build_reference_conditioning(
                clip, prompt, images, ref_images, width, height, ref_image_size, vae)
        else:
            positive = clip.encode_from_tokens_scheduled(clip.tokenize(prompt, images=images))
        return io.NodeOutput(node_helpers.conditioning_set_values(positive, payload), target, trim_frames)


class FirstLatentAVReferenceExtension(ComfyExtension):
    async def get_node_list(self):
        return [MiniMaxH3FirstLatentAVReference, H3TrimAVContext]


async def comfy_entrypoint():
    return FirstLatentAVReferenceExtension()
