"""Convert policy observations to validated RGB images."""

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from PIL import Image


def rgb_image(rgb: Any) -> "Image.Image":
    from PIL import Image

    array = np.asarray(rgb)
    if array.ndim != 3 or array.shape[2] != 3 or array.dtype != np.uint8 or not array.size:
        raise ValueError("Policy RGB images must be nonempty H×W×3 uint8 arrays")
    return Image.fromarray(array)
