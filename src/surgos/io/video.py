"""Video decoding / encoding with explicit frame-alignment checks and an on-disk decode cache."""

from __future__ import annotations

import hashlib
import os
import uuid
from pathlib import Path

import numpy as np


class VideoError(ValueError):
    pass


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _as_uint8_video(arr: np.ndarray, source: str) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim == 4 and a.shape[1] == 3 and a.shape[-1] != 3:  # (T, C, H, W)
        a = np.transpose(a, (0, 2, 3, 1))
    if a.ndim == 4 and a.shape[0] == 3 and a.shape[-1] != 3:  # (C, T, H, W) as in upstream datasets
        a = np.transpose(a, (1, 2, 3, 0))
    if a.ndim == 3:  # grayscale (T, H, W)
        a = np.repeat(a[..., None], 3, axis=-1)
    if a.ndim != 4 or a.shape[-1] not in (3, 4):
        raise VideoError(f"{source}: expected (T, H, W, 3) video, got shape {a.shape}")
    a = a[..., :3]
    if a.dtype != np.uint8:
        if np.issubdtype(a.dtype, np.floating):
            mx = float(np.nanmax(a)) if a.size else 0.0
            mn = float(np.nanmin(a)) if a.size else 0.0
            if mn >= -1.0 - 1e-6 and mx <= 1.0 + 1e-6 and mn < 0:
                a = (a + 1.0) * 127.5  # [-1, 1]
            elif mx <= 1.0 + 1e-6:
                a = a * 255.0  # [0, 1]
            a = np.clip(np.round(a), 0, 255)
        a = a.astype(np.uint8)
    if a.shape[0] == 0:
        raise VideoError(f"{source}: video has zero frames")
    return np.ascontiguousarray(a)


def read_video(path: str | Path, cache_dir: str | Path | None = None) -> np.ndarray:
    """Decode a video into (T, H, W, 3) uint8.

    Supports .mp4/.avi/.mov/.mkv/.webm (imageio-ffmpeg), .npy, .npz (key ``video`` or first array)
    and a directory of image frames (sorted lexicographically). Decoded mp4s are cached as .npy
    keyed by (sha256 of file) when ``cache_dir`` is given.
    """
    p = Path(path)
    if not p.exists():
        raise VideoError(f"video not found: {p}")
    if p.is_dir():
        import imageio.v3 as iio

        files = sorted(f for f in p.iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp"))
        if not files:
            raise VideoError(f"{p}: directory contains no image frames")
        frames = [np.asarray(iio.imread(f)) for f in files]
        shapes = {fr.shape for fr in frames}
        if len(shapes) != 1:
            raise VideoError(f"{p}: frames have inconsistent shapes {shapes}")
        return _as_uint8_video(np.stack(frames), str(p))
    suf = p.suffix.lower()
    if suf == ".npy":
        return _as_uint8_video(np.load(p), str(p))
    if suf == ".npz":
        with np.load(p) as z:
            key = "video" if "video" in z else next(iter(z.keys()))
            return _as_uint8_video(z[key], str(p))
    if suf in (".mp4", ".avi", ".mov", ".mkv", ".webm", ".gif"):
        cached: Path | None = None
        if cache_dir is not None:
            digest = file_sha256(p)
            cached = Path(cache_dir) / f"{digest}.npy"
            if cached.exists():
                return np.load(cached)
        import imageio.v3 as iio

        try:
            arr = iio.imread(p, plugin="pyav") if _has_pyav() else iio.imread(p)
        except Exception as e:  # pragma: no cover - backend specific
            raise VideoError(f"failed to decode {p}: {e}") from e
        vid = _as_uint8_video(arr, str(p))
        if cached is not None:
            # Unique temp name per process AND thread: concurrent requests may decode the same file.
            cached.parent.mkdir(parents=True, exist_ok=True)
            tmp = cached.with_name(f"{cached.stem}.{os.getpid()}.{uuid.uuid4().hex}.tmp.npy")
            try:
                np.save(tmp, vid)
                os.replace(tmp, cached)  # atomic; last writer wins with identical content
            finally:
                if tmp.exists():
                    tmp.unlink()
        return vid
    raise VideoError(f"unsupported video format: {p.suffix}")


def _has_pyav() -> bool:
    try:
        import av  # noqa: F401

        return True
    except ImportError:
        return False


def write_video(path: str | Path, video: np.ndarray, fps: float = 10.0) -> Path:
    """Write (T, H, W, 3) uint8 as browser-compatible H.264 mp4 (yuv420p, even dimensions).

    Odd dimensions are padded by edge replication (never resized) so pixel coordinates are preserved.
    """
    import imageio.v2 as iio2

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    v = _as_uint8_video(video, str(p))
    if p.suffix == ".npy":
        np.save(p, v)
        return p
    H, W = v.shape[1:3]
    ph, pw = H % 2, W % 2
    if ph or pw:
        v = np.pad(v, ((0, 0), (0, ph), (0, pw), (0, 0)), mode="edge")
    writer = iio2.get_writer(
        str(p),
        fps=fps,
        codec="libx264",
        quality=None,
        pixelformat="yuv420p",
        ffmpeg_params=["-crf", "12", "-preset", "veryfast"],
        macro_block_size=1,
    )
    try:
        for fr in v:
            writer.append_data(fr)
    finally:
        writer.close()
    return p


def split_side_by_side(video: np.ndarray, n_panels: int = 2) -> list[np.ndarray]:
    """Split a horizontally concatenated comparison video (upstream ``comparison/*.mp4`` is GT|pred)."""
    W = video.shape[2]
    if W % n_panels != 0:
        raise VideoError(f"comparison video width {W} is not divisible by {n_panels}")
    w = W // n_panels
    return [np.ascontiguousarray(video[:, :, i * w : (i + 1) * w]) for i in range(n_panels)]


def align_pair(gt: np.ndarray, pred: np.ndarray, allow_truncate: bool = True) -> tuple[np.ndarray, np.ndarray, dict]:
    """Check spatial compatibility and temporally align two videos (frame 0 = conditioning frame).

    Returns the aligned pair and a record of what was done. Spatial mismatch is an error: SurgOS
    never silently resizes, because pixel-space metrics (TCD, ARC) depend on the pixel grid.
    """
    if gt.shape[1:] != pred.shape[1:]:
        raise VideoError(f"spatial shape mismatch: gt {gt.shape[1:]} vs pred {pred.shape[1:]}")
    info = {"gt_frames": int(gt.shape[0]), "pred_frames": int(pred.shape[0]), "truncated": False}
    if gt.shape[0] != pred.shape[0]:
        if not allow_truncate:
            raise VideoError(f"frame count mismatch: gt {gt.shape[0]} vs pred {pred.shape[0]}")
        T = min(gt.shape[0], pred.shape[0])
        gt, pred = gt[:T], pred[:T]
        info["truncated"] = True
    info["frames"] = int(gt.shape[0])
    return gt, pred, info
