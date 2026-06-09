# -*- coding: utf-8 -*-
"""
Copyright (c) 2026 RCSIM Team. All rights reserved.

RCSIM AI Forge - Hailo Converter CLI (V9.6 BILINGUAL)
Tool for converting ONNX models to HEF format optimized for Hailo-8/8L.
"""

import argparse
import glob
import logging
import os
import sys
import traceback
from typing import Any, Dict, List, Optional, Union

import numpy as np
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.prompt import Prompt

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler("hailo_converter.log", encoding="utf-8")]
)
logger = logging.getLogger("HailoForge")

# Try to import Hailo SDK
try:
    from hailo_sdk_client import ClientRunner
except ImportError:
    ClientRunner = None
    logger.error("Hailo SDK Client not found. Please install hailo_sdk_client.")

console = Console()


def get_files(directory: str, extension: str) -> List[str]:
    """Helper to list files with specific extension."""
    if not os.path.exists(directory):
        os.makedirs(directory)
    return glob.glob(os.path.join(directory, f"*.{extension}"))


def convert(
    onnx_path: str,
    arch: str,
    calib_path: Optional[str] = None,
    output_name: Optional[str] = None
) -> bool:
    """
    Konwertuje model ONNX na format HEF.
    Converts ONNX model to HEF format.
    """
    if ClientRunner is None:
        console.print("[bold red]ERROR / BŁĄD: Hailo DFC not installed / nie zainstalowano![/bold red]")
        return False

    if not output_name:
        output_name = os.path.basename(onnx_path).replace(".onnx", ".hef")
    
    output_path = os.path.join("models", output_name)
    logger.info(f"Starting conversion: {onnx_path} -> {output_path} (Arch: {arch})")

    try:
        runner = ClientRunner(hw_arch=arch)
        model_name = os.path.splitext(os.path.basename(onnx_path))[0]
        
        # [NEW] V9.6: Look for matching .alls script
        alls_path = onnx_path.replace(".onnx", ".alls")
        if not os.path.exists(alls_path):
            # Try in models/ directory if not found relative to onnx
            alls_path = os.path.join("models", f"{model_name}.alls")

        console.print(
            f"\n[bold blue]Conversion / Konwersja: [white]{onnx_path}[/white] -> "
            f"[white]{output_path}[/white] ({arch})[/bold blue]"
        )

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console
        ) as progress:
            # 1. Parsing
            progress.add_task(description="[1/3] Parsing ONNX / Parsowanie ONNX...", total=None)
            runner.translate_onnx_model(onnx_path, model_name)
            
            # Apply model script if exists
            if os.path.exists(alls_path):
                console.print(f"[dim grey]Applying script / Stosowanie skryptu: {alls_path}[/dim grey]")
                runner.load_model_script(alls_path)
            else:
                # Default performance optimization
                console.print("[dim grey]Applying default optimizations / Stosowanie domyślnych optymalizacji...[/dim grey]")
                runner.load_model_script("performance_param(compiler_optimization_level=max)")

            # 2. Optimization
            if calib_path and os.path.exists(calib_path):
                progress.add_task(description="[2/3] Optimization (INT8) / Optymalizacja...", total=None)
                logger.info(f"Using calibration data from: {calib_path}")
                
                try:
                    loaded_data = np.load(calib_path, allow_pickle=False)
                    raw_data = dict(loaded_data) if hasattr(loaded_data, 'files') else loaded_data
                except ValueError:
                    logger.error("Failed to load calibration data. Please ensure it is saved as a secure .npz archive, not a pickled .npy file.")
                    console.print("[bold red]ERROR: Insecure or invalid calibration format. Use .npz format (allow_pickle=False).[/bold red]")
                    return False
                except Exception as e:
                    logger.error(f"Error loading calibration data: {e}")
                    console.print(f"[bold red]ERROR: Could not load {calib_path}[/bold red]")
                    return False
                
                # Dynamic input detection by index (robust against renaming)
                input_layers = runner.get_hn_model().get_input_layers()
                input_names = [l.name for l in input_layers]
                logger.info(f"Detected input layers: {input_names}")
                
                # Knowledge: input_img is index 0, input_sensors is index 1
                final_calib: Dict[str, np.ndarray] = {}
                
                # Get data keys in order (expecting ['input_img', 'input_sensors'])
                # We sorted them to be sure
                calib_keys = sorted(raw_data.keys(), key=lambda x: 0 if 'img' in x else 1)
                
                for i, name in enumerate(input_names):
                    if i < len(calib_keys):
                        k = calib_keys[i]
                        data = raw_data[k]
                        # Transpose if NCHW (PyTorch) -> NHWC (Hailo)
                        if isinstance(data, np.ndarray) and len(data.shape) == 4:
                            data = np.transpose(data, (0, 2, 3, 1))
                        final_calib[name] = data
                        logger.info(f"Mapped index {i}: {k} -> {name}")
                    else:
                        logger.warning(f"No calibration data for input layer index {i}: {name}")

                runner.optimize(final_calib)
            else:
                progress.add_task(description="[2/3] Compression / Kompresja (FP32)...", total=None)
                try:
                    runner.optimize_full_precision()
                except Exception as opt_err:
                    logger.warning(f"Full precision optimization failed: {opt_err}")

            # 3. Compilation
            progress.add_task(description="[3/3] Compiling to HEF / Kompilacja...", total=None)
            # [OPTIMIZATION] V38.01: Maximize performance for Hailo-8L
            hef = runner.compile()
            
            os.makedirs("models", exist_ok=True)
            with open(output_path, "wb") as f:
                f.write(hef)

        console.print(
            Panel(
                f"[bold green]SUCCESS / SUKCES![/bold green]\nSaved / Zapisano: [white]{output_path}[/white]",
                border_style="green"
            )
        )
        logger.info(f"Successfully converted model to {output_path}")
        return True

    except Exception:
        error_msg = traceback.format_exc()
        logger.error(f"Conversion failed:\n{error_msg}")
        console.print(Panel(f"[bold red]ERROR / BŁĄD:[/bold red]\n{error_msg}", border_style="red"))
        return False


def interactive_mode() -> None:
    """Interfejs użytkownika w trybie konsoli."""
    console.clear()
    console.print(
        Panel.fit(
            "[bold green]RCSIM AI Forge - Hailo Converter[/bold green]",
            subtitle="v9.6 ENG / PL Edition"
        )
    )
    
    # 1. Model selection
    onnx_files = get_files("models", "onnx")
    if not onnx_files:
        console.print("[yellow]No models found / Brak modeli w 'models/'.[/yellow]")
        return
    
    console.print("\n[bold]1. Select ONNX model / Wybierz model ONNX:[/bold]")
    for i, f in enumerate(onnx_files):
        console.print(f" [{i}] {os.path.basename(f)}")
    
    try:
        choice = int(Prompt.ask(
            "Selection / Wybór",
            choices=[str(i) for i in range(len(onnx_files))],
            default="0"
        ))
        onnx_path = onnx_files[choice]
    except (ValueError, IndexError):
        return

    # 2. Architecture selection
    console.print(
        "\n[bold]2. Select Target / Wybierz architekturę:[/bold]\n"
        " [0] hailo8 (Main/Główny)\n"
        " [1] hailo8l (RPi 5 / Lite)"
    )
    arch_choice = Prompt.ask("Selection / Wybór", choices=["0", "1"], default="1")
    arch = "hailo8" if arch_choice == "0" else "hailo8l"
    
    # 3. Calibration selection
    calib_files = get_files("data_tubes", "npz")
    calib_path = None
    if calib_files:
        console.print("\n[bold]3. Use calibration? / Czy użyć kalibracji (INT8)?[/bold]\n [0] Yes / Tak\n [1] No / Nie")
        if Prompt.ask("Selection / Wybór", choices=["0", "1"], default="0") == "0":
            console.print("\n[bold]4. Select Calibration File / Wybierz plik kalibracyjny:[/bold]")
            for i, f in enumerate(calib_files):
                console.print(f" [{i}] {os.path.basename(f)}")
            
            try:
                cal_choice = int(Prompt.ask(
                    "Selection / Wybór",
                    choices=[str(i) for i in range(len(calib_files))],
                    default="0"
                ))
                calib_path = calib_files[cal_choice]
            except (ValueError, IndexError):
                pass
    
    # 4. Output filename
    default_out = os.path.basename(onnx_path).replace(".onnx", ".hef")
    out_name = Prompt.ask("\nOutput filename / Nazwa wyjściowa", default=default_out)
    
    convert(onnx_path, arch, calib_path, out_name)
    console.print("\n[bold cyan]Press Enter to exit / Naciśnij Enter, aby wyjść...[/bold cyan]")
    input()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RCSIM AI Forge - ONNX to HEF Converter")
    parser.add_argument("--onnx", type=str, help="Path to input ONNX model")
    parser.add_argument("--arch", type=str, choices=["hailo8", "hailo8l"], default="hailo8l", help="Target architecture")
    parser.add_argument("--calib", type=str, help="Path to calibration .npz file")
    parser.add_argument("--output", type=str, help="Output HEF filename")
    
    args = parser.parse_args()
    
    if args.onnx:
        convert(args.onnx, args.arch, args.calib, args.output)
    else:
        interactive_mode()
