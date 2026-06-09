# Performance Journal - Bolt

## Export IO Optimization
- **What**: Replaced intermediate disk save/load in `onnx_exporter.py` with `io.BytesIO()` memory buffer.
- **Why**: The hotfix was exporting the model to disk via `torch.onnx.export`, reloading it via `onnx.load`, applying the hotfix, and then resaving. This was highly inefficient due to duplicate Disk I/O.
- **Impact**: Significant reduction in Export Time, particularly for larger models. Memory IO was measured to be ~3.3x faster than Disk IO (4.8s -> 1.4s) in basic benchmarking.
- **Measurement**: Tested using `time.time()` comparing disk IO vs memory IO for a dummy PyTorch export + load + modify loop.
