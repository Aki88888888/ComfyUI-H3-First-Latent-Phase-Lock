"""Original AV trim node, extracted without behavioral changes."""

import torch
from comfy_api.latest import io
from comfy_extras.nodes_minimax_h3 import AUDIO_LATENT_FPS, FPS

from .audio_context import AUDIO_CONTEXT_FRAMES, AUDIO_CONTEXT_OPTIONS


class H3TrimAVContext(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3TrimAVContext",
            display_name="MiniMax H3 Trim AV Context",
            category="model/conditioning/minimax",
            description="Trim the start and end of decoded video and audio before joining clips at 24 fps.",
            inputs=[
                io.Image.Input("images", tooltip="Decoded frames of the new clip at native 24 fps."),
                io.Audio.Input("audio", tooltip="Decoded audio of the same new clip."),
                io.Int.Input("trim_frames", default=0, min=0, max=max(AUDIO_CONTEXT_FRAMES), force_input=True,
                             tooltip="Connect trim_frames from the first-latent conditioning node."),
                io.Boolean.Input("align_audio_to_video", default=True,
                                 tooltip="Fit the audio end to the retained frame duration. Crop surplus samples or pad missing samples with silence from native 40 Hz rounding."),
                io.Int.Input("tail_trim_frames", default=0, min=0, step=1, optional=True,
                             tooltip="Number of frames to remove from the decoded video and corresponding audio at the end, at 24 fps."),
            ],
            outputs=[io.Image.Output(display_name="images"), io.Audio.Output(display_name="audio")],
        )

    @classmethod
    def execute(cls, images, audio, trim_frames, align_audio_to_video=True, tail_trim_frames=0):
        if trim_frames not in AUDIO_CONTEXT_FRAMES:
            raise ValueError(f"trim_frames must be one of {', '.join(AUDIO_CONTEXT_OPTIONS)} from the conditioning node.")
        if tail_trim_frames < 0:
            raise ValueError("tail_trim_frames must be 0 or greater.")
        if trim_frames == 0 and tail_trim_frames == 0 and not align_audio_to_video:
            return io.NodeOutput(images, audio)
        waveform = audio["waveform"]
        sample_rate = int(audio["sample_rate"])
        if sample_rate <= 0:
            raise ValueError("Audio sample_rate must be positive.")
        head_samples = round(trim_frames * sample_rate / FPS)
        tail_samples = round(tail_trim_frames * sample_rate / FPS)
        if trim_frames + tail_trim_frames >= images.shape[0] or head_samples + tail_samples >= waveform.shape[-1]:
            trim_kind = "Head/tail" if tail_trim_frames else "Overlap"
            raise ValueError(f"{trim_kind} trim would consume the whole clip. Connect both decoded streams from the new clip.")
        kept_images = images
        if trim_frames or tail_trim_frames:
            kept_images = images[trim_frames:images.shape[0] - tail_trim_frames]
        kept_waveform = waveform
        if head_samples or tail_samples:
            kept_waveform = waveform[..., head_samples:waveform.shape[-1] - tail_samples]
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
