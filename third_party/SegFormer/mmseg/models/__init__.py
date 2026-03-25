from .builder import (BACKBONES, HEADS, LOSSES, SEGMENTORS, build_backbone,
                      build_head, build_loss, build_segmentor)
from .losses import *  # noqa: F401,F403
from .necks import *  # noqa: F401,F403

# Keep inference imports minimal on platforms where mmcv compiled ops are
# unavailable. DGGT only needs SegFormer inference, which resolves through
# mit_* backbones, SegFormerHead and EncoderDecoder.
from .backbones import *  # noqa: F401,F403
from .decode_heads import *  # noqa: F401,F403
from .segmentors import *  # noqa: F401,F403

__all__ = [
    'BACKBONES', 'HEADS', 'LOSSES', 'SEGMENTORS', 'build_backbone',
    'build_head', 'build_loss', 'build_segmentor'
]
