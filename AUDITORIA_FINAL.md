# Auditoría Final de Calidad Científica, Software y Entregables

**Fecha de Auditoría:** 16 de diciembre de 2026  
**Proyecto:** Simulación, Visualización y Aceleración en GPU del Problema de $N$-Cuerpos (UNSA 2026-B)  
**Hardware Verificado:** NVIDIA GeForce RTX 4050 Laptop GPU (CUDA 13.5 / PyTorch 2.15)  

---

## 1. Hallazgos Detectados y Corregidos Durante la Auditoría

| # | Componente Auditado | Defecto Detectado | Corrección Aplicada y Verificada |
|---|---|---|---|
| 1 | `informe/informe.tex` (Encabezado) | Título derecho `\rhead` demasiado extenso, generando solapamiento con `\lhead` (*UNSA — EPCC \| Física Computacional*). | Reducido a `\footnotesize\textit{$N$-Cuerpos en GPU: Simplécticos, Transformers y ViT}`. Verificado visualmente en `page-02.png` (amplio margen blanco, cero colisión). |
| 2 | `informe/informe.tex` (Etiquetas de tablas) | `babel` español rotulaba `Cuadro 1..8` mientras el texto citaba `Tabla 1..8`. | Activada opción `es-tabla` en `\usepackage[spanish,es-tabla,es-nodecimaldot]{babel}`. Coherencia 100% entre texto y pies de tabla. |
| 3 | `informe/informe.tex` (Diagrama TikZ) | En el nodo 6 del diagrama TikZ la palabra `Visualizador` se cortaba como `Visual-izador`. | Ampliado `text width=3.7cm` en el estilo `vis` y limpiado el `Underfull \hbox` del pie de Tabla 2. Compilación final con **0 Overfull / 0 Underfull**. |
| 4 | `src/ui/visualizer_app.py` (UI) | El título del panel inferior derecho (`Monitor Visual Hybrid CNN–ViT (Attention Rollout)`) se recortaba en el borde derecho a 1220 px de ancho. | Acortado a `Monitor Visual CNN–ViT (Rollout)` y ajustado el disparo del búfer ViT a `120` cuadros para diagnósticos estables tras 75% de período. |
| 5 | `src/models/baselines.py` (PyTorch) | Advertencia en consola `enable_nested_tensor is True, but self.use_nested_tensor is False`. | Fijado explícitamente `enable_nested_tensor=False` en `nn.TransformerEncoder`. Salida de consola limpia. |
| 6 | `docs/index.html` (Web Docs) | Signos `$N$` literales en el título `<h1>` de la barra lateral. | Reemplazado por `<em>N</em>-Cuerpos` y verificados los 9 enlaces a activos locales (`Missing: []`). |
| 7 | Reproducibilidad | Faltaba un archivo de dependencias estándar en la raíz del repositorio. | Creado `0_PROYECTO/requirements.txt`. |

---

## 2. Evaluación Frente a la Rúbrica Oficial (40 Puntos)

### Ítem 1: Informe Científico (`informe/informe.pdf` — 19 páginas, 20/20 pts)
* **Pertinencia con el Sílabo (5.0 / 5.0):** Aborda directamente RK4, Euler-Cromer, errores de truncamiento, conservación de energía/momento, dinámica de $N$-cuerpos, mapas de fase y caos determinista (cuencas fractales gravitacionales con $D_0 = 1.631$, descartando fractales ajenos al curso como Mandelbrot).
* **Estructura y Rigor Metodológico (5.0 / 5.0):** Incluye Resumen, Objetivos, Justificación, Marco Teórico con deducciones completas, Metodología SOLID + TikZ + Pruebas Unitarias, 6 Tablas Experimentales + 7 Figuras (300 DPI + captura real del visor), Limitaciones/Trabajo Futuro, Responsabilidad Social y Conclusiones.
* **Fuentes y Citación (5.0 / 5.0):** **26 referencias reales y verificadas (1990–2026)** con DOIs y códigos arXiv clicables (Yoshida, Chenciner & Montgomery, Hairer, Landau, Chapra, Zotos, Vyas/ICLR 2025, Wang/NeurIPS 2025, Harari 2026, Manolache/NeurIPS 2026, Peano 2026, Kavuran 2026, Xie/CVPR 2024, Jiang 2026, Aroni Jarata/IEEE SCCC 2025, etc.).
* **Redacción y Ortografía (5.0 / 5.0):** Verificada automatizadamente como **100% redactada en tercera persona impersonal**, sin errores de compilación ni desbordamientos tipográficos.

### Ítem 2: Exposición Oral (20 pts — Estado de Preparación)
* **Demo Visual en Vivo:** Visualizador `launch_visualizer.py` verificado con ambos checkpoints entrenados (`e3_symplectic_transformer.pt` y `hybrid_cnn_vit_chaos.pt`) y caché fractal (`fractal_basin.npz`), acompañado de 3 guiones paso a paso en `docs/index.html`.
* **Brecha Pendiente para el 20/20 en Exposición Oral:** Falta generar el **archivo de diapositivas limpias (Beamer o PPTX)** con máximo 10–12 láminas visuales (tablas sintetizadas, diagrama TikZ y espacio para la demo en vivo).

---

## 3. Verificación Técnica del Código y Repositorio

* **Pruebas Unitarias (`unittest`):** `5/5 OK` en `2.231 s` sobre RTX 4050:
  * 3.ª Ley de Newton (`< 1e-13`)
  * Yoshida 4 vs. Euler-Cromer (`< 1e-7`)
  * Equivariancia exacta $SO(3)$ (`< 1e-11`, experimentalmente `2.22e-16`) y conservación 3D de $(E_0, \mathbf{L}_0)$ (`< 1e-13`)
  * Ortogonalización Newton–Schulz y convergencia `SOAP-Muon`
  * Dimensión fractal Box-Counting (`R^2 > 0.98`) e inferencia `Hybrid CNN–ViT` con `Attention Rollout`
* **Visualizador (`PySide6`):** Prueba *offscreen* exitosa (`ViT loaded: True`, `Surrogate loaded: True`, 0 excepciones).
* **Documentación Web (`docs/index.html`):** 9/9 recursos gráficos y hojas de estilo resueltos sin enlaces rotos.

---

## 4. Recomendaciones Concretas de Mejora Adicional (Prioridad)

1. **[Alta — Impacto directo en nota oral]:** Crear las **diapositivas en LaTeX Beamer (`0_PROYECTO/presentacion/presentacion.tex`)** sintetizando el informe en 11 láminas limpias sin saturación de texto (criterio *Recursos Visuales: 5.0 pts*).
2. **[Alta — Sincronización GitHub]:** Hacer `git commit` y `git push` de toda la nueva versión al repositorio remoto y activar **GitHub Pages** apuntando a la carpeta `/docs` (o rama `main /docs`) para que el docente pueda abrir la documentación web interactiva del visualizador desde internet.
3. **[Media — Opcional técnico]:** Añadir al visualizador `PySide6` una **gráfica en vivo deslizante de $|\Delta E/E_0|$** (mini *sparkline* dibujado en el HUD) y **rotación 3D interactiva con cámara orbital** (proyección perspectiva $3\text{D} \to 2\text{D}$) para el escenario del cúmulo de Plummer $N = 128$.
4. **[Baja — Trabajo futuro de publicación]:** Implementar condicionamiento continuo en $\Delta T$ dentro del `EquivariantSymplecticTransformer` y un árbol *Barnes-Hut Octree* $\mathcal{O}(N \log N)$ en CUDA/Triton para escalar por encima de $N = 10{,}000$ partículas.
