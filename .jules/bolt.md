## 2026-06-09 - CLI Startup Time Optimization
**Learning:** In CLI applications, importing heavy Machine Learning SDKs (like `hailo_sdk_client` or `torch`/`tensorflow`) at the top level causes significant startup latency, even for simple commands like `--help` or rendering an interactive menu.
**Action:** Always lazy-load heavy dependencies in CLI tools. Move their imports inside the functions that actually require them to ensure the CLI remains lightning fast for all other operations.
