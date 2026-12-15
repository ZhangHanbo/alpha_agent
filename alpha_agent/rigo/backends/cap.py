"""Optional CAP-backed simulator for the unified experiment host."""


def create_backend(**bindings):
    from cap_harness.hosted.cap_backend import CAPBackend

    return CAPBackend(**bindings)
