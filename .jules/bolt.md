# Performance Journal: RCSIM_AIforge

## PyTorch Dataset `__getitem__` Optimizations
**Date:** 2026-06-09
**Context:** `src/data/loader.py` `SingleSessionDataset`
**Learning:** Avoid repeated work, especially list comprehensions evaluating dataframe columns, inside PyTorch Dataset `__getitem__` methods.
**Details:** `__getitem__` is called frequently (e.g., once per image/row during training). Computing dynamic columns lists like `[c for c in self.data.columns if "lidar_zone" in c]` inside `__getitem__` creates unnecessary overhead and string comparison operations for every single data access.
**Optimization:** Pre-compute and cache these column lists in the `__init__` method, and simply reference the cached list `self.lidar_cols` inside `__getitem__`.
