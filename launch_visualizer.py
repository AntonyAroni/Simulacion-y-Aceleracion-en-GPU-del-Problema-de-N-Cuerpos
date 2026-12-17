"""
Lanzador del Visualizador Científico Interactivo en Tiempo Real (PySide6 + GPU CUDA).
Uso:
    python3 0_PROYECTO/launch_visualizer.py
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ui.visualizer_app import run_visualizer_app


if __name__ == "__main__":
    run_visualizer_app(project_root=PROJECT_ROOT)
