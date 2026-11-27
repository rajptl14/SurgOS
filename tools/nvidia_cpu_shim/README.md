# CPU shim for NVIDIA's Open-H data loader

Lets NVIDIA's unmodified `cosmos_predict2` dataset/transform code run on a CPU-only machine (e.g. macOS)
for data preparation. It contains no model code and changes no NVIDIA file.

* `cosmos_cuda/`: `cosmos_predict2/__init__.py` refuses to import unless the CUDA extra package is
  installed (`_check_cuda_extra`). The data loader uses no CUDA code; this placeholder reports the same
  version as the checked-out `cosmos_predict2` so the import-time check passes.
* `decord/`: `utils/video.py` imports `decord`, which has no macOS ARM build. The placeholder's
  `VideoReader` raises, which triggers NVIDIA's own fallback in `LeRobotSingleDataset` to the
  `torchvision_av` (PyAV) backend.

Never put this directory on `PYTHONPATH` for model inference.

`tools/openh_extract.py` additionally applies two runtime adaptations (no file is modified):
`torch.Tensor.cuda` becomes a no-op for four placeholder fields that `WrappedLeRobotSingleDataset.__getitem__`
moves to the GPU (video and actions do not depend on them), and the loader's silent random-index retry
on error is disabled so that a failure raises instead of substituting a different clip.
