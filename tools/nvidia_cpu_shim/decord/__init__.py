"""Placeholder for decord (no macOS ARM wheels). Any use raises, so NVIDIA's loader falls back to PyAV."""


class VideoReader:
    def __init__(self, *args, **kwargs):
        raise RuntimeError("decord unavailable on this platform (SurgOS CPU shim); use PyAV fallback")


def __getattr__(name):
    raise RuntimeError(f"decord.{name} unavailable on this platform (SurgOS CPU shim)")
