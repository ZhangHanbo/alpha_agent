"""Content-addressed image and processor assets for sampled policy turns."""

from hashlib import sha256
import io
from pathlib import Path
import re


class TraceStore:
    """Content-addressed lossless images and processor tensors in a run directory."""

    def __init__(self, root):
        self.root = Path(root)
        (self.root / "images").mkdir(parents=True, exist_ok=True)
        (self.root / "inputs").mkdir(parents=True, exist_ok=True)

    def _write(self, directory, suffix, data):
        from tempfile import NamedTemporaryFile

        path = self.root / directory / (sha256(data).hexdigest() + suffix)
        if not path.exists():
            with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                try:
                    stream.write(data)
                    stream.close()
                    temporary.replace(path)
                finally:
                    temporary.unlink(missing_ok=True)
        return path.relative_to(self.root).as_posix()

    def _read(self, relative, directory, suffix):
        if not re.fullmatch(rf"{directory}/[0-9a-f]{{64}}{re.escape(suffix)}", relative):
            raise ValueError(f"Invalid trace artifact path {relative!r}")
        path = self.root / relative
        data = path.read_bytes()
        if sha256(data).hexdigest() != path.stem:
            raise ValueError(f"Trace artifact checksum failed for {relative}")
        return data

    def image(self, image):
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return self._write("images", ".png", buffer.getvalue())

    def read_image(self, relative):
        import numpy as np
        from PIL import Image

        with Image.open(io.BytesIO(self._read(relative, "images", ".png"))) as image:
            return np.array(image.convert("RGB"))

    def inputs(self, values):
        from safetensors.torch import save

        tensors = {name: value.detach().cpu().contiguous() for name, value in values.items()}
        return self._write("inputs", ".safetensors", save(tensors))

    def read_inputs(self, relative):
        from safetensors.torch import load

        return load(self._read(relative, "inputs", ".safetensors"))
