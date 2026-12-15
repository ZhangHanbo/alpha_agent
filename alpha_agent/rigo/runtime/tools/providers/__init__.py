"""Optional providers for the Rigo tool runtime."""

_SEGMENTATION = {}


def register_segmentation(name, open_provider):
    """Register a trusted RGB-to-mask provider behind the existing segment contract."""
    if not isinstance(name, str) or not name.isidentifier() or not callable(open_provider):
        raise ValueError("The segmentation provider requires a registered name and factory")
    if name == "sam3" or name in _SEGMENTATION:
        raise ValueError(f"Segmentation provider {name!r} is already registered")
    _SEGMENTATION[name] = open_provider


def segmentation_factory(name):
    try:
        return _SEGMENTATION[name]
    except KeyError as error:
        raise ValueError(f"Unknown segmentation provider {name!r}") from error
