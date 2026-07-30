# TODO - RCSIM AI Forge (Hailo Converter)

## Priorytety (V9)
- [x] Implementacja dedykowanego CLI do konwersji modeli ONNX -> HEF
- [x] Uproszczenie instalacji WSL (tylko niezbędne moduły dla Hailo DFC)
- [x] Wsparcie dla kalibracji (INT8) w interfejsie CLI
- [x] Uproszczony interfejs CMD (Rich Library)
- [x] Standaryzacja kodu (Licencje GNU GPLv3, Typowanie, Logging) [V9.6]
- [ ] Testy konwersji modeli bezpośrednio z RCSIM GCS
- [ ] Optymalizacja parametrów kompilacji dla architektury Hailo-8L

## Znane Problemy
- Hailo Dataflow Compiler 3.33.0 wymaga Python 3.10 w WSL Ubuntu 22.04.
- Niektóre modele ONNX z niestandardowymi warstwami mogą wymagać ręcznego mapowania.

## Historia Zmian
- **V8.0**: Całkowita przebudowa projektu na dedykowane narzędzie do konwersji Hailo. Usunięcie zbędnych modułów treningowych i UI Streamlit na rzecz wydajnego CLI.
- **V7.0 i starsze**: Moduł "Studio" (Trening + UI) - zdeprecjonowane na rzecz obsługi treningu bezpośrednio w RCSIM GCS.

---
*Status: Gotowy do przetwarzania modeli na format Hailo.*
