# Simulación, Visualización y Aceleración en GPU del Problema de $N$-Cuerpos
## Integradores Simplécticos (Yoshida 4.º Orden) vs. RK4, Transformers $E(3)$-Equivariantes, Caos Fractal y Diagnóstico Visual con Vision Transformers

**Universidad Nacional de San Agustín de Arequipa (UNSA)** — Escuela Profesional de Ciencia de la Computación  
**Asignatura:** Física Computacional (E) — Semestre 2026-B  
**Docente:** Dr. Danny Giancarlo Apaza Veliz  
**Autores:** Aroni Jarata, Antony · Colque Flores, Gerardo Javier · Llampi Hancco, Yamil Yonder  
**Hardware de Experimentación:** NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM, Ada Lovelace, CUDA 13.5 / PyTorch 2.15)  

---

### Estructura Modular del Proyecto (Principios SOLID + Pipeline-Farm)

```
0_PROYECTO/
├── README.md                                  # Guía general de arquitectura y ejecución
├── launch_visualizer.py                       # Lanzador del visualizador científico interactivo (PySide6 + GPU)
├── run_full_ablation_suite.py                 # Suite integral: 6 experimentos, ablaciones, fractales, ViT y 6 figuras
├── run_benchmark_pipeline.py                  # Benchmark base de integradores y escalabilidad HPC
├── src/                                       # Paquete modular bajo principios SOLID
│   ├── core/                                  # Configuraciones inmutables, PhaseSpaceState e interfaces SOLID
│   ├── physics/
│   │   ├── gravity_kernel.py                  # Kernel O(N^2) dual: FP64 exacto (N<=32) y GEMM Tensor-Core (N>32)
│   │   ├── invariants.py                      # Auditoría de Hamiltoniano H, Momento Lineal P, Angular L y Virial
│   │   ├── initial_conditions.py              # Órbita Figura-8 (Chenciner-Montgomery) y Cúmulo de Plummer
│   │   └── chaos_fractals.py                  # Cuencas Fractales de Escape, FTLE en GPU y Dimensión Box-Counting D0
│   ├── integrators/                           # Euler, Euler-Cromer, RK2, RK4, Velocity Verlet, Yoshida 4.º Orden
│   ├── models/
│   │   ├── baselines.py                       # Baselines de comparación: MLP Caja Negra y Vanilla Transformer
│   │   ├── embeddings.py                      # Tokenizador + Activación espectral Wavelet-Fourier (PINNsFormer)
│   │   ├── attention.py                       # Autoatención guiada por potencial gravitacional
│   │   ├── projection.py                      # Proyección ortogonal 3D exacta sobre invariantes de Noether (P0, L0, E0)
│   │   ├── transformer.py                     # SymplecticTransformerOperator v1 + adaptador Liskov universales
│   │   └── equivariant_transformer.py         # Arquitectura Propuesta v2: E(3)-Equivariant Symplectic Transformer
│   ├── optimization/
│   │   ├── losses.py                          # SelfAdaptivePhysicsLoss (incertidumbre homocedástica aprendible)
│   │   ├── soap_optimizer.py                  # Optimizador SOAP (ICLR 2025) + Fábrica de optimizadores en SurrogateTrainer
│   │   └── muon_optimizer.py                  # Optimizador Muon (Newton-Schulz) e Híbrido SOAP-Muon (arXiv:2607.02499)
│   ├── vision/
│   │   └── phase_vit.py                       # BaselinePhaseCNN vs. HybridCNNViTChaosMonitor (Attention Rollout 2D)
│   ├── pipeline/
│   │   └── pipeline_farm.py                   # Esqueleto paralelo Pipeline-Farm sobre CUDA Streams
│   ├── ui/
│   │   └── visualizer_app.py                  # Visualizador interactivo PySide6 (Gaussian Splats + Fractal + Monitor ViT)
│   └── visualization/
│       └── plotter.py                         # Generador de las 6 figuras científicas (300 DPI)
├── tests/
│   └── test_solid_suite.py                    # 5 pruebas unitarias: Newton, Yoshida, Equivariancia SO(3), SOAP-Muon, ViT
├── checkpoints/                               # Pesos entrenados en GPU para carga inmediata en el visualizador
├── results/
│   ├── REPORTE_ABLACIONES_COMPLETO.md         # Tablas experimentales completas (Tablas 1 a 6)
│   ├── fractal_basin.npz                      # Caché de 9,216 universos fractales FTLE
│   └── figures/                               # 6 figuras científicas de 300 DPI (fig1..fig6)
└── informe/
    ├── informe.tex                            # Informe científico completo en LaTeX (con diagrama TikZ y 26 citas)
    └── informe.pdf                            # Documento compilado final (13 páginas)
```

---

### Comandos de Ejecución

1. **Verificar pruebas unitarias (SOLID, Equivariancia $SO(3)$, Noether 3D, SOAP-Muon y CNN-ViT):**
   ```bash
   PYTHONPATH=0_PROYECTO python3 -m unittest discover -s 0_PROYECTO/tests -p "test_*.py" -v
   ```

2. **Ejecutar la suite completa de ablaciones, fractales en GPU, Visión y generación de figuras:**
   ```bash
   PYTHONPATH=0_PROYECTO python3 0_PROYECTO/run_full_ablation_suite.py
   ```

3. **Lanzar el visualizador científico interactivo en tiempo real (`PySide6` + GPU, con Sparkline y cámara 3D Plummer):**
   ```bash
   python3 0_PROYECTO/launch_visualizer.py
   ```

4. **Portal Web y Simulador Interactivo en el Navegador (GitHub Pages — sin instalación):**
   * Abre `0_PROYECTO/docs/index.html` (o `0_PROYECTO/docs/simulador.html`) localmente, o activa **GitHub Pages** (`Settings → Pages → Branch: main /docs`) para publicarlo en:
     `https://antonyaroni.github.io/Simulacion-y-Aceleracion-en-GPU-del-Problema-de-N-Cuerpos/`
