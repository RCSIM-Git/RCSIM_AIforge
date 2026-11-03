# 🏭 RCSIM AI Forge (Studio Konwersji Modelu Hailo)

> 🌐 **Language / Język:** [English](README.md) | **Polski**


**RCSIM AI Forge** to dedykowane środowisko narzędziowe służące do konwersji i optymalizacji modeli sieci neuronowych z formatu **ONNX** do formatu binarnego **HEF** (Hailo Executable Format). Pliki HEF są bezpośrednio uruchamiane na koprocesorach **Hailo-8** oraz **Hailo-8L** (np. Raspberry Pi 5 AI Kit) w systemie RCSIM.

Projekt w pełni automatyzuje konfigurację środowiska WSL (Windows Subsystem for Linux), instalację dystrybucji Ubuntu, konfigurację środowiska Conda z interpreterem Python 3.10 oraz kompilację i kwantyzację modeli (INT8).

---

## 📋 Wymagania systemowe
* System operacyjny Windows 10/11.
* Pobrany plik kompilatora w głównym folderze: `hailo_dataflow_compiler-3.33.0-py3-none-linux_x86_64.whl`.
* Uprawnienia Administratora (wymagane jednorazowo przy instalacji WSL).

---

## 🚀 Szybki Start

1. **Instalacja Środowiska**:
   * Upewnij się, że plik `.whl` kompilatora Hailo znajduje się w głównym katalogu.
   * Uruchom skrypt **[1HAILO ENVIRONMENT INSTALLER.bat]** (kliknij prawym przyciskiem myszy i wybierz **"Uruchom jako administrator"**, jeśli nie masz jeszcze skonfigurowanego WSL).
   * Skrypt zainstaluje WSL Ubuntu 22.04, Minicondę oraz zainstaluje pakiet Hailo DFC.

2. **Konwersja Modelu**:
   * Skopiuj swój model w formacie `.onnx` do katalogu `models/`.
   * (Opcjonalnie) Umieść pliki z danymi kalibracyjnymi `.npy` w katalogu `data_tubes/`.
   * Uruchom skrypt **[2Dedicated for Hailo Converter.bat]** i postępuj zgodnie z instrukcjami numerycznymi wyświetlanymi w konsoli.

---

## 📖 Instrukcja Obsługi
Szczegółowy przewodnik dotyczący konfiguracji, opcji konwersji (transpozycja NCHW -> NHWC, kwantyzacja INT8) oraz rozwiązywania typowych problemów znajdziesz w pliku **[manual.md]**.
