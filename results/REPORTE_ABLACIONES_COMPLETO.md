# Reporte Consolidado de Ablaciones, Caos Fractal y Visión por Computadora

**GPU de Experimentación:** `NVIDIA GeForce RTX 4050 Laptop GPU`  

## Tabla 1. Integradores Clásicos vs. Operador E(3)-Equivariante Simpléctico ($t \in [0, 18.0]$)

| Método / Operador | Simpléctico | Orden | Deriva Media $|\Delta E/E_0|$ | Deriva Máx. $|\Delta E/E_0|$ | Deriva Máx. $|\Delta \mathbf{L}|$ | Tiempo (ms) | Pasos |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Euler-Cromer** | Sí | 1 | `1.729e-03` | `3.305e-03` | `1.566e-15` | `110.95` | `1200` |
| **Velocity Verlet (Orden 2)** | Sí | 2 | `5.740e-05` | `1.328e-04` | `3.109e-15` | `211.33` | `1200` |
| **Runge-Kutta 4 (RK4)** | No | 4 | `2.639e-08` | `5.662e-08` | `2.827e-09` | `527.24` | `1200` |
| **Yoshida Simpléctico 4.º Orden** | Sí | 4 | `4.206e-08` | `9.836e-08` | `4.774e-15` | `350.73` | `1200` |
| **E(3)-Symp. Trans. (Prop.)** | Sí | 4 | `1.012e-14` | `2.790e-12` | `2.220e-16` | `1432.39` | `600` |

## Tabla 2. Ablación de Optimizadores (45 Épocas sobre `EquivariantSymplecticTransformer`)

| Optimizador | Referencia Base | MSE Posición $\mathcal{L}_q$ | MSE Velocidad $\mathcal{L}_v$ | Residuo Hamiltoniano $\mathcal{L}_H$ | Residuo Angular $\mathcal{L}_L$ | Tiempo (s) |
|---|---|:---:|:---:|:---:|:---:|:---:|
| **AdamW** | Loshchilov & Hutter (2019) | `7.687e-12` | `4.906e-11` | `1.568e-11` | `5.686e-13` | `26.34` |
| **Muon** | Jordan (2024) — Newton-Schulz | `9.572e-12` | `5.638e-11` | `2.124e-11` | `8.265e-13` | `37.35` |
| **SOAP** | Vyas et al. (ICLR 2025) | `8.495e-12` | `5.257e-11` | `1.641e-11` | `9.895e-13` | `97.25` |
| **SOAP-Muon** | Harari et al. (2026) — Híbrido Propuesto | `8.458e-12` | `5.082e-11` | `1.633e-11` | `9.187e-13` | `132.22` |

## Tabla 3. Ablación de Arquitecturas Neuronales (Rollout 600 Macro-Pasos, $t \in [0, 18.0]$)

| Arquitectura | Parámetros | MSE Entren. $\mathcal{L}_q$ | RMSE Rollout vs Yoshida4 | Deriva Máx. $|\Delta E/E_0|$ | Deriva Máx. $|\Delta \mathbf{L}|$ | Error Equiv. $SO(3)$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **MLP Caja Negra** | `92,178` | `2.852e-08` | `1.492e-01` | `5.342e-01` | `4.848e-01` | `1.598e-02` |
| **Vanilla Transformer** | `227,430` | `6.207e-09` | `1.564e+00` | `1.483e+00` | `1.186e+01` | `1.618e-02` |
| **Symplectic Trans. v1** | `249,762` | `1.087e-10` | `4.994e-03` | `2.790e-12` | `8.951e-14` | `1.704e-03` |
| **E(3)-Symp. Trans. (Prop.)** | `257,468` | `8.458e-12` | `1.493e-03` | `2.790e-12` | `2.220e-16` | `2.220e-16` |

## Tabla 4. Análisis de Caos Determinista y Geometría Fractal en GPU (3 Cuerpos)

- **Universos simulados en paralelo (GPU):** `9,216` ($96 \times 96$)
- **Tiempo total de simulación GPU:** `1823.75 ms`
- **Dimensión Fractal de Frontera (Box-Counting $D_0$):** `1.6314` ($R^2 = 0.9957$)
- **FTLE medio / máximo:** `0.9767` / `7.7153`
- **Fracción de órbitas acotadas vs. escape:** `85.89%` acotadas / `14.11%` escape

## Tabla 5. Diagnóstico Visual de Regímenes Físicos: Baseline CNN vs. Hybrid CNN-ViT

| Modelo de Visión | Parámetros | Accuracy (%) | Macro-F1 (%) | Latencia GPU (ms/frame) | Interpretabilidad |
|---|:---:|:---:|:---:|:---:|:---:|
| **Baseline Phase CNN** | `57,795` | `100.00%` | `100.00%` | `0.0201` | Ninguna (caja negra) |
| **Hybrid CNN-ViT (Propuesto)** | `306,339` | `100.00%` | `100.00%` | `0.0253` | Attention Rollout 2D |

## Tabla 6. Escalabilidad HPC en GPU (Cúmulo de Plummer $O(N^2)$, Lote $B=4$)

| Cuerpos ($N$) | Interacciones ($B\cdot N^2$) | CPU (ms) | GPU RTX 4050 (ms) | Speedup | GFLOPS |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **16** | `1,024` | `10.19` | `7.82` | **`1.30x`** | **`0.28`** |
| **64** | `16,384` | `42.66` | `9.28` | **`4.59x`** | **`3.81`** |
| **128** | `65,536` | `27.05` | `10.80` | **`2.51x`** | **`13.11`** |
| **256** | `262,144` | `104.09` | `14.09` | **`7.39x`** | **`40.20`** |
| **512** | `1,048,576` | `549.48` | `13.50` | **`40.72x`** | **`167.83`** |
| **1024** | `4,194,304` | `1891.43` | `147.26` | **`12.84x`** | **`61.52`** |
| **2048** | `16,777,216` | `8666.82` | `768.12` | **`11.28x`** | **`47.18`** |
