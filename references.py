"""Joint FL2VA and Ref2VA image presentation for the native MiniMax H3 model."""

import math

from comfy_extras.nodes_minimax_h3 import CANVAS_MULTIPLE, REF_IMAGE_SHORT_EDGE, _resize


def build_reference_conditioning(clip, prompt, images, ref_images, width, height, ref_image_size, vae):
    if ref_image_size not in ("match", "max"):
        raise ValueError("ref_image_size must be 'match' or 'max'.")
    # H3 and ClipProj ignore images= whenever minimax_ref_items is nonempty.
    # One presentation preserves the FL2VA endpoint ordinals, then numbers the references.
    items = [{"type": "image", "data": image} for image in images]
    ref_blocks = []
    # Prompt JSON key order can differ from the order of the numbered sockets.
    for name in sorted(ref_images, key=lambda name: int(name.rsplit("_", 1)[1])):
        image = ref_images[name]
        if image is None:
            continue
        h, w = image.shape[1:3]
        if ref_image_size == "match":
            scale = min(1.0, math.sqrt(width * height / (w * h)))
        else:
            scale = min(1.0, REF_IMAGE_SHORT_EDGE / min(w, h))
        # Use the same 32-pixel canvas rounding and sampling as native Ref2VA.
        tw = max(CANVAS_MULTIPLE, round(w * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
        th = max(CANVAS_MULTIPLE, round(h * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
        resized = _resize(image[:1], tw, th, "disabled")
        items.append({"type": "image", "data": resized})
        ref_blocks.append({"kind": "image", "latent_h": th // 16, "latent_w": tw // 16,
                           "latent": vae.encode(resized)})

    tokens = clip.tokenize(prompt, minimax_ref_items=items)
    return clip.encode_from_tokens_scheduled(tokens), ref_blocks
