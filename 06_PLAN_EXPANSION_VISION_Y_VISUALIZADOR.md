# Plan Maestro de Expansión: Visualización Científica en Tiempo Real, Visión por Computadora (ViT) y Arquitecturas/Optimizadores de Frontera

**Objetivo Estratégico:** Maximizar la calificación en ambos ítems de la **Rúbrica de Investigación Formativa** (20/20 en Informe Científico + 20/20 en Exposición Oral), expandiendo el proyecto actual (`0_PROYECTO/`) mediante **Visualización GPU Interactiva + Visión por Computadora (ViT / 3D Gaussian Splatting) + Nuevas Arquitecturas Equivariantes y Optimizadores Matriciales (SOAP-Muon)** sin perder la pertinencia estricta con el Sílabo de Física Computacional (UNSA).

---

## 1. Diagnóstico frente a la Rúbrica de Evaluación

### A. Ítem 1: Informe Científico (20 puntos)
| Criterio (5.0 pts c/u) | Exigencia para "Excelente" | Cómo lo potenciamos con la Expansión |
|---|---|---|
| **Pertinencia con el Sílabo** | Profundidad teórica y actualización respecto a unidades del curso. | Mantener los métodos del sílabo (**RK4, Euler-Cromer, Mapas de Fase, Dinámica de $N$-cuerpos, Caos**) como base matemática obligatoria; la Visión/Transformers se aplican a *analizar estabilidad orbital, detectar caos visualmente y acelerar la simulación*. |
| **Estructura y Rigor Metodológico** | Todas las secciones con coherencia lógica y análisis sólido. | Añadir **Estudios de Ablación** formales: (1) Optimizadores (`AdamW` vs `SOAP` vs `Muon` vs `SOAP-Muon`), (2) Arquitecturas (`Transformer` vs `E(n)-Equivariant Symplectic Transformer`), (3) Diagnóstico visual con ViT frente a Exponentes de Lyapunov. |
| **Fuentes y Citación** | Al menos 5 fuentes arbitradas recientes sin errores de citación. | Ampliar nuestras 15 referencias con papers arbitrados/preprints reales de **2024–2026** (CVPR, ICML, ICLR, NeurIPS, SC26, MDPI, arXiv) verificados con DOI/arXiv ID. |
| **Redacción y Ortografía** | Tercera persona, redacción técnica impecable y objetiva. | Revisión integral en tercera persona del singular/impersonal en `informe.tex` (eliminar cualquier giro en primera persona). |

### B. Ítem 2: Exposición Oral (20 puntos) — *Aquí es donde un Visualizador te da el 20/20*
* **Recursos Visuales (5.0 pts):** Un **visualizador en tiempo real (OpenGL 3.3 / CUDA o WebGPU / Python OpenGL)** mostrando lado a lado la órbita colapsada de Euler/RK4 frente a Yoshida y el Transformer Simpléctico + **mapas de atención / segmentación ViT de zonas caóticas** convierte la sustentación en una demostración de alto impacto.
* **Dominio del Tema y Ronda de Preguntas (10.0 pts):** Permite responder visualmente en vivo qué ocurre al aumentar $\Delta t$, qué pasa con la energía $H(t)$ y cómo la Visión por Computadora detecta visualmente la transición al caos (corroborada por el espectro de Lyapunov).

---

## 2. Papers Reales de Frontera (2024–2026) por Línea de Expansión

### Línea 1: Visión por Computadora y Vision Transformers (ViT) para Análisis Visual de Dinámicas y Caos
1. **Poincaré Vision Transformer (PVT)** — *Vittorio Peano (Nov 2026), `arXiv:2611.36115`*  
   * **Qué hace:** Modelo fundacional basado en **Vision Transformer (ViT-L + decodificador UNETR convolucional)** entrenado para analizar **mapas de Poincaré** (imágenes de sección del espacio de fases de sistemas Hamiltonianos).
   * **Tareas visuales:** Segmentación binaria (regiones orbitales regulares vs. caóticas), segmentación semántica de períodos de retorno y segmentación de instancias de islas de estabilidad.
   * **Preentrenamiento físico:** Dado un mapa generado por trayectorias cortas, predice el mapa de evolución a largo plazo, transfiriéndose *zero-shot* a sistemas Hamiltonianos reales (como Hénon–Heiles).
2. **Hybrid Lyapunov–Vision Framework for Chaos Identification** — *MDPI Fractal and Fractional (Jun 2026)*  
   * **Qué hace:** Simula sistemas dinámicos no lineales, calcula el espectro de exponentes de Lyapunov ($\lambda_{\max}$) como *ground truth* físico y transforma las trayectorias en imágenes espectrales (**escalogramas wavelet / retratos de fase**), entrenando un **Vision Transformer (ViT)** para clasificar regímenes regulares vs. caóticos (alcanzando AUC = 1.00).

### Línea 2: Visualización Científica de Partículas en Tiempo Real y 3D Gaussian Splatting (CUDA / OpenGL)
3. **ParticleGS: 3D Gaussian Splatting for Scientific Particle Data Compression and Rendering** — *Bo Jiang et al. (SC26 / Jul 2026), `arXiv:2607.22956`*  
   * **Qué hace:** Usa **3D Gaussian Splatting (3DGS)** consciente de visualización + una red ligera **VizMapper** y partición espacial KD-Tree para comprimir y renderizar en tiempo real simulaciones masivas de $N$-cuerpos cosmológicos (cientos de millones de partículas) superando ampliamente en FPS a ParaView.
4. **ParticleGS: Particle-Based Dynamics Modeling of 3D Gaussians for Prior-free Motion Extrapolation** — *Jinsheng Quan et al. (CVPR / May 2025), `arXiv:2505.20270`*  
   * **Qué hace:** Modela gaussianas 3D como un sistema físico de partículas acoplando un codificador latente y **Neural ODEs** para extrapolar movimiento continuo.
5. **PhysGaussian: Physics-Integrated 3D Gaussians for Generative Dynamics** — *Tianyi Xie et al. (CVPR 2024), `arXiv:2311.12198`*  
   * **Qué hace:** Introduce el paradigma *"What You See Is What You Simulate"* ($WS^2$), donde la misma primitiva visual (gaussiana 3D) porta las propiedades cinemáticas y físicas de simulación sin mallas intermedias.
6. **Fast N-Body Simulation with CUDA** (*Nyland, Harris & Prins, GPU Gems 3*) & **Efficient CUDA Implementation of Tree-Based Barnes-Hut** (*Burtscher & Pingali, GPU Computing Gems*)  
   * **Qué hace:** Interoperabilidad **CUDA–OpenGL** (*zero-copy* vía VBOs) y ordenamiento espacial por códigos de Morton (Z-order) / Octree para escalar de $\mathcal{O}(N^2)$ a $\mathcal{O}(N \log N)$ en tiempo real a 60 FPS.

### Línea 3: Arquitecturas Equivariantes y Predicción Caótica de Largo Horizonte
7. **Chaos Meets Attention: Transformers for Large-Scale Dynamical Prediction** — *Yi He et al. (Abr 2025), `arXiv:2504.20858`*  
   * **Qué hace:** Adapta el mecanismo de autoatención mediante el **Teorema Ergódico Medio de Von Neumann** para preservar las estadísticas del atractor en horizontes temporales donde el exponente de Lyapunov amplifica errores exponencialmente.
8. **Spacetime $E(n)$-Transformers (SET) / SympGNNs** — *Varghese, Zhang & Karniadakis (`arXiv:2408.15139`, 2024/2025)*  
   * **Qué hace:** Impone equivariancia geométrica $SE(3)/E(n)$ en el espacio-tiempo (rotación, traslación y permutación) para conservar el momento angular $\mathbf{L}$ de forma estructural. *(En nuestros resultados actuales de `REPORTE_RESULTADOS_EXPERIMENTALES.md`, el Symplectic Transformer tuvo $|\Delta \mathbf{L}| = 9.33 \times 10^{-6}$ frente a $4.77 \times 10^{-15}$ de Yoshida 4; una arquitectura $E(3)$-equivariante corrige exactamente esta brecha).*

### Línea 4: Optimizadores Matriciales de Última Generación (Muon & SOAP-Muon)
9. **Beyond Adam: SOAP and Muon for Faster, Label-Efficient Training of MLIPs** — *Gil Harari, Boris Kozinsky et al. (Jul 2026), `arXiv:2607.02499`*  
   * **Qué hace:** Compara sistemáticamente **Adam**, **Muon** (MomentUm Orthogonalized by Newton-Schulz, *Keller Jordan, 2024*) y **SOAP-Muon** en potenciales físicos interatómicos/de interacción, demostrando convergencia superior con datos escasos.
10. **Equivariance Breaks the Learning Rate** — *Andrei Manolache & Mathias Niepert (NeurIPS 2026), `arXiv:2609.08381`*  
    * **Qué hace:** Demuestra matemáticamente por qué los optimizadores escalares como Adam desequilibran los tamaños de paso efectivos en capas equivariantes, y por qué la ortogonalización matricial (**Muon / SOAP**) restaura la escala espectral óptima.

---

## 3. Propuesta de Arquitectura Expandida (Fusionando tu CV de Visión + GPU + Física)

Puedes unificar tu experiencia en **C++17 / OpenGL 3.3**, **Vision Transformers (ViT)**, **CNN-ViT / RT-DETR** y **Pipeline-Farm GPU** en una plataforma de 4 módulos integrados:

```
┌─────────────────────────────────────────────────────────────────────────────────────────────────┐
│            PLATAFORMA EXTENDIDA: SIMULADOR GPU + VISUALIZADOR 3D + MONITOR VISUAL ViT           │
├─────────────────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                                 │
│  [1. MOTOR FÍSICO & HPC EN GPU]                                                                 │
│  • Clásicos (Sílabo): Euler-Cromer, Verlet, RK4, Yoshida 4.º Orden.                             │
│  • Escalado Masivo: Kernel CUDA/PyTorch GEMM O(N^2) + Barnes-Hut Octree O(N log N) con Morton.  │
│                                                                                                 │
│  [2. MODELO SURROGATE EQUIVARIANTE + ABLACIÓN DE OPTIMIZADORES]                                  │
│  • E(3)-Equivariant Symplectic Transformer (conserva H, P y L por construcción geométrica).     │
│  • Comparativa formal de optimizadores: AdamW vs. SOAP vs. Muon (Newton-Schulz) vs. SOAP-Muon.  │
│                                                                                                 │
│  [3. VISUALIZADOR CIENTÍFICO 3D INTERACTIVO EN TIEMPO REAL]                                     │
│  • Opción A (Tu fuerte nativo): Motor C++17 / OpenGL 3.3 Core (shaders GLSL, trails orbitales,   │
│    bloom gaussiano estilo ParticleGS, cámara orbital, sliders de dt y cambio de integrador).    │
│  • Opción B (Híbrido Python/Web): Visor PyQt/ModernGL o React+WebGPU conectado por WebSocket.    │
│                                                                                                 │
│  [4. MÓDULO DE VISIÓN POR COMPUTADORA (EL DIFERENCIAL ÚNICO)]                                   │
│  • Renderiza en vivo mapas de fase / secciones de Poincaré / escalogramas de trayectorias.      │
│  • Un Vision Transformer (Poincaré-ViT / Hybrid CNN-ViT) inspecciona las imágenes generadas     │
│    para clasificar/segmentar en tiempo real:                                                    │
│      (a) Órbita Estable vs. Transición al Caos (validado con Exponente de Lyapunov).            │
│      (b) Detección visual de deriva numérica / colapso en RK4 vs. estabilidad en Yoshida.       │
└─────────────────────────────────────────────────────────────────────────────────────────────────┘
```

### ¿Qué aporta esto científicamente? (La Nueva Contribución)
En lugar de tener un "visor bonito" separado de la física, creas un **ciclo cerrado Simulación $\rightarrow$ Visualización $\rightarrow$ Visión por Computadora ($\text{ViT}$)**:
1. El simulador en GPU calcula órbitas y proyecta el **espacio de fases / sección de Poincaré** como textura 2D o mapa de densidad gaussiana (inspirado en *ParticleGS*).
2. Un **Vision Transformer híbrido (CNN-ViT / estilo Poincaré-ViT)** analiza visualmente dicha representación gráfica para **diagnosticar estabilidad orbital, detectar bifurcaciones al caos o anomalías de integración numérica**, contrastando su predicción visual con el cálculo analítico de **Exponentes de Lyapunov ($\lambda_{\max}$)** y la **deriva energética ($\Delta E / E_0$)**.
3. Para el entorno de entrenamiento de los modelos, se propone y evalúa un **optimizador híbrido `SOAP-Muon`** frente a `AdamW` y `SOAP` puro.

---

## 4. Plan de Trabajo General por Fases

### Fase 1: Fortalecimiento del Núcleo Físico-Matemático y Optimizadores (Semana 1)
* **Módulo `src/optimization/muon_optimizer.py`:** Implementar el optimizador **Muon** (ortogonalización de momento mediante iteraciones de Newton-Schulz en FP32/BF16) y el híbrido **SOAP-Muon**.
* **Módulo `src/models/equivariant_transformer.py`:** Actualizar el *Symplectic Transformer* incorporando características invariantes a rotaciones $SO(3)$ (productos escalares relativos $\mathbf{q}_{ij}\cdot\mathbf{v}_{ij}$ y proyección en la base ortonormal local de cada cuerpo) para llevar la deriva de momento angular $|\Delta \mathbf{L}|$ de $10^{-6}$ hacia $\sim 10^{-14}$.
* **Módulo `src/physics/chaos_metrics.py`:** Implementar cálculo numérico del **Exponente Máximo de Lyapunov ($\lambda_{\max}$)** (método variacional de Benettin con renormalización periódica) y generador de **Secciones de Poincaré / Retratos de Fase** de alta resolución para el sistema Figura-8 perturbado y el sistema Hénon–Heiles / 3-cuerpos restringido.

### Fase 2: Módulo de Visión por Computadora para Diagnóstico Orbital (Semana 2)
* **Generación del Dataset Visual Físico:** Renderizar automáticamente mapas de Poincaré / retratos de fase $(q_x, p_x)$ y escalogramas de trayectoria etiquetados automáticamente con su régimen físico real ($\lambda_{\max} \approx 0$ regular/periódico vs. $\lambda_{\max} > 0$ caótico, más etiqueta de deriva numérica RK4).
* **Modelo `src/vision/phase_vit.py`:** Diseñar un **Hybrid CNN-ViT (o Poincaré-ViT compacto)** aprovechando tu experiencia en ViT híbridos (SCCC 2025):
  * *Backbone híbrido:* Extractor espacial convolucional ligero + bloques ViT con *Multi-Head Self-Attention*.
  * *Cabeza dual:* (1) Clasificación de régimen (*Estable / Cuasi-periódico / Caótico / Inestable Numéricamente*) y (2) Mapa de atención (*Grad-CAM / Attention Rollout*) resaltando qué regiones del espacio de fases exhiben la inestabilidad.
* **Validación:** Curvas ROC-AUC, F1-Score y matriz de confusión frente a un clasificador base CNN y validación cruzada contra el cálculo de Lyapunov.

### Fase 3: Visualizador Interactivo en Tiempo Real en GPU (Semana 3)
* **Arquitectura recomendada (Modular y Reutilizable de tu CV):**
  * **Núcleo de renderizado en C++17 + OpenGL 3.3 Core (GLFW, GLAD, GLM, Shaders GLSL)** — *o bien Python `moderngl` + `PyQt6`/`ImGui` si se prefiere integración directa sin IPC con PyTorch/CUDA*:
    * **Splatting Gaussiano Científico (estilo *ParticleGS*):** En lugar de simples puntos cuadrados, renderizar cada partícula mediante *point sprites* con shader de kernel gaussiano radial suave + coloración dinámica por energía cinética local o curvatura de aceleración + estelas orbitales (*orbit trails* con *alpha decay*).
    * **Vista Comparativa Split-Screen / Overlay:** Mostrar simultáneamente **RK4 vs. Yoshida 4 vs. Transformer** sobre las mismas condiciones iniciales, permitiendo variar $\Delta t$ en tiempo real con un *slider* para observar el colapso de RK4.
    * **Panel de Telemetría y Visión en Vivo:** Mostrar gráficas en tiempo real de $\Delta E / E_0$, $|\Delta \mathbf{L}|$, FPS/GFLOPS, el **mapa de Poincaré generado al vuelo** y el **mapa de atención del Vision Transformer** diagnosticando el régimen orbital.
  * *(Opcional HPC extra):* Implementación de ordenamiento espacial por **códigos Z de Morton / Barnes-Hut** para visualizar galaxias de $N = 10{,}000+$ partículas a 60 FPS fluidos.

### Fase 4: Experimentación Integral, Artículo Científico y Diapositivas de Exposición (Semana 4)
* **Nuevas Tablas y Figuras para el Informe:**
  * *Ablación de Optimizadores:* `AdamW` vs `Muon` vs `SOAP` vs `SOAP-Muon` (velocidad de convergencia, épocas hasta $\mathcal{L}_q < 10^{-10}$, conservación de energía).
  * *Ablación Arquitectónica:* `Transformer Estándar` vs `Symplectic Transformer` vs `E(3)-Equivariant Symplectic Transformer` (deriva de $\mathbf{L}$ y $E$).
  * *Evaluación del Monitor Visual ViT:* Accuracy/AUC en detección de caos y visualización de mapas de atención sobre retratos de fase.
  * *Rendimiento del Visualizador:* FPS vs número de partículas $N$ (con y sin *ParticleGS* splatting).
* **Actualización de `informe.tex` (Rúbrica Ítem 1):** Redacción pulcra en tercera persona, citas nuevas de 2024–2026 integradas en Marco Teórico y Discusión.
* **Preparación de Diapositivas Limpias + Guion de Defensa (Rúbrica Ítem 2):** Presentación Beamer/Slides visual (máximo 10–12 láminas con diagramas, tablas comparativas y demo grabada/en vivo del visualizador OpenGL + diagnóstico ViT).

---

## 5. Recomendación Práctica de Alcance (Decisión de Ingeniería)

Para garantizar **éxito total sin sobre-complejidad riesgosa**, considera estas dos configuraciones de alcance:

| Nivel | Componentes incluidos | Esfuerzo Estimado | Impacto en Rúbrica |
|---|---|---:|---|
| **Opción A (Óptima / Equilibrada)** | 1. Optimizador `SOAP-Muon` + Ablación vs `AdamW`/`SOAP`/`Muon`.<br>2. Mejora $E(3)$-equivariante del Transformer.<br>3. **Visualizador OpenGL 3.3 / ModernGL en tiempo real** con *Gaussian Splatting* 2D/3D (trails, comparación RK4 vs Yoshida, slider $\Delta t$).<br>4. **Hybrid CNN-ViT** que clasifica estabilidad/caos sobre los mapas de fase generados y muestra su *Attention Map*. | ~2–3 semanas (modular) | **20/20** Informe + **20/20** Exposición |
| **Opción B (Máxima / Publicación Q1-Q2)** | Todo lo de la Opción A + **Barnes-Hut Octree en GPU** para escalar a $N=20{,}000$ partículas + **UNet/Poincaré-ViT** para segmentación píxel a píxel de islas orbitales regulares vs. mar caótico. | ~4–5 semanas | **20/20** + Paper enviables a conferencia IEEE / Scopus |
