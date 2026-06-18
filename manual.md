# 🏭 RCSIM AI Forge - Hailo Converter (User Manual)

**RCSIM AI Forge** is a dedicated tool for converting and optimizing neural network models from **ONNX** format to **HEF** binary format, optimized for **Hailo-8** and **Hailo-8L** AI processors (used in Raspberry Pi 5 AI Kit).

---

## 🚀 Quick Start / Szybki Start (Bilingual)

### 1. Installation / Instalacja
1. **[ENG]** Place the file `hailo_dataflow_compiler-3.33.0-py3-none-linux_x86_64.whl` in the main folder.
   **[PL]** Umieść plik `.whl` kompilatora w głównym folderze projektu.
2. **[ENG]** Run the file **`1HAILO ENVIRONMENT INSTALLER.bat`** (Run as Administrator if WSL is not installed).
   **[PL]** Uruchom plik **`1HAILO ENVIRONMENT INSTALLER.bat`** (Uruchom jako Administrator, jeśli WSL nie jest zainstalowany).
3. **[ENG]** The script will automatically configure WSL and Hailo environment.
   **[PL]** Skrypt automatycznie skonfiguruje WSL i środowisko Hailo.

### 2. Model Conversion / Konwersja Modelu
1. **[ENG]** Copy your `.onnx` model to the `models/` folder.
   **[PL]** Skopiuj swój model `.onnx` do folderu `models/`.
2. **[ENG]** (Optional) Place calibration data `.npy` in `data_tubes/`.
   **[PL]** (Opcjonalnie) Umieść dane kalibracyjne `.npy` w `data_tubes/`.
3. **[ENG]** Run **`2Dedicated for Hailo Converter.bat`**.
   **[PL]** Uruchom skrypt **`2Dedicated for Hailo Converter.bat`**.
4. **[ENG]** Follow numeric instructions (0-9).
   **[PL]** Postępuj zgodnie z instrukcjami numerycznymi (0-9).

---

## 🛠️ Key Features / Kluczowe Funkcje

### 🔢 Numeric Selection / Wybór Numeryczny (0-9)
**[ENG]** The interface is optimized for speed. Simply enter numbers to navigate.
**[PL]** Interfejs zoptymalizowany pod kątem szybkości. Używaj cyfr do nawigacji.

### 🔄 Automatic Transposition / Automatyczna Transpozycja (NCHW -> NHWC)
**[ENG]** Automatically transposes PyTorch format to Hailo format.
**[PL]** Automatycznie zmienia format PyTorch na format wymagany przez Hailo.

### 🧠 INT8 Quantization / Kalibracja (INT8)
**[ENG]** Supports Post-Training Quantization using `.npy` files.
**[PL]** Wsparcie dla kwantyzacji po treningu z użyciem plików `.npy`.

---

## 💡 Troubleshooting / Rozwiązywanie Problemów

### ❌ Error: "StopIteration"
**[ENG]** Optimization started without data. Use a valid `.npy` file.
**[PL]** Optymalizacja bez danych. Użyj poprawnego pliku `.npy`.

### ❌ Error: "BadInputsShape"
**[ENG]** Input dimensions mismatch. Fixed automatically in v9.5.
**[PL]** Niezgodność wymiarów wejścia. Naprawione automatycznie w v9.5.

### ❌ Windows closes immediately / Okno się zamyka
**[ENG]** Fixed. The window now waits for user input after error.
**[PL]** Naprawione. Okno czeka na Enter po wystąpieniu błędu.

---
*Copyright (c) 2026 RCSIM Team. All rights reserved.*