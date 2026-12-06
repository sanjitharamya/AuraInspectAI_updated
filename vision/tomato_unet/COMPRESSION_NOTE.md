# Compact model archive

The two original FP32 checkpoints were converted to per-tensor symmetric INT8 weights to reduce archive size. The inference loaders reconstruct FP32 tensors automatically when loading these checkpoints. This is lossy quantization and can affect prediction quality; validate segmentation and defect metrics on your held-out dataset before using this package for evaluation or deployment. Keep the original FP32 checkpoints as a backup. Git history, Python bytecode, and pytest cache were omitted; source code, tests, examples, and reports were retained.
