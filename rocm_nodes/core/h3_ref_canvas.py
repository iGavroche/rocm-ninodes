"""Reference-frame canvas sizing for MiniMax-H3 R2VA.

Reference tokens ride through every sampling step, so a reference video sized
to the generation canvas instead of the pipeline's fixed 768p canvas costs
proportionally fewer tokens at low output resolutions.
"""

import math

import comfy.utils
from comfy_api.latest import io

CANVAS_MULTIPLE = 32
OFFICIAL_SHORT_EDGE = 768
OFFICIAL_MAX_PIXELS = 768 * 1344


def _round_dim(value):
    return max(CANVAS_MULTIPLE, round(value / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)


def _official_canvas(w, h):
    ratio = w / h
    if ratio >= 1.0:
        nom_w, nom_h = OFFICIAL_SHORT_EDGE * ratio, OFFICIAL_SHORT_EDGE
    else:
        nom_w, nom_h = OFFICIAL_SHORT_EDGE, OFFICIAL_SHORT_EDGE / ratio
    if nom_w * nom_h > OFFICIAL_MAX_PIXELS:
        scale = math.sqrt(OFFICIAL_MAX_PIXELS / (nom_w * nom_h))
        nom_w, nom_h = nom_w * scale, nom_h * scale
    return _round_dim(nom_w), _round_dim(nom_h)


class ROCmH3RefCanvas(io.ComfyNode):
    """Scale H3 reference frames to the generation canvas, down only."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ROCmH3RefCanvas",
            display_name="ROCm H3 Reference Canvas",
            category="ROCm Ninodes/Optimization",
            description="Scales MiniMax-H3 reference video frames to the generation's pixel area "
                        "('match') or to the reference pipeline's fixed 768p canvas ('official'), "
                        "keeping aspect and never upscaling. Reference tokens ride through every "
                        "sampling step, so 'match' is much cheaper at low output resolutions.",
            inputs=[
                io.Image.Input("image", tooltip="Reference video frames."),
                io.Int.Input("width", default=480, min=32, max=16384, step=32,
                             tooltip="Target generation width, usually from Resolution Selector."),
                io.Int.Input("height", default=864, min=32, max=16384, step=32,
                             tooltip="Target generation height, usually from Resolution Selector."),
                io.Combo.Input("canvas", options=["match", "official"], default="match",
                               tooltip="'match' scales each reference frame (down only, keeping aspect) "
                                       "to the generation's pixel area; 'official' uses the reference "
                                       "pipeline's 768p canvas."),
            ],
            outputs=[io.Image.Output()],
        )

    @classmethod
    def execute(cls, image, width, height, canvas="match"):
        _, h, w, _ = image.shape
        if canvas == "match":
            scale = min(1.0, math.sqrt((width * height) / (w * h)))
            tw, th = _round_dim(w * scale), _round_dim(h * scale)
        else:
            tw, th = _official_canvas(w, h)
            if w * h < tw * th:
                tw, th = _round_dim(w), _round_dim(h)
        samples = image[..., :3].movedim(-1, 1)
        samples = comfy.utils.common_upscale(samples, tw, th, "lanczos", "disabled")
        return io.NodeOutput(samples.movedim(1, -1))
