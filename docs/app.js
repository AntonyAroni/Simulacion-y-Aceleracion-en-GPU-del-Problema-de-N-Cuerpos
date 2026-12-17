const HOTSPOTS_DATA = {
  "1": {
    title: "1. HUD de Telemetría Física en Tiempo Real",
    body: "Muestra el dispositivo GPU CUDA activo (NVIDIA GeForce RTX 4050), la tasa de cuadros por segundo (FPS), el tiempo físico acumulado t, la deriva energética relativa |ΔE/E₀| y la deriva del momento angular |ΔL| del integrador primario y del integrador comparado."
  },
  "2": {
    title: "2. Lienzo Orbital Interactivo con Gaussian Splats",
    body: "Renderiza los cuerpos mediante gradientes radiales gaussianos suaves (inspirados en ParticleGS) y estelas orbitales. Las curvas sólidas en cian/verde/violeta representan el integrador primario (ej. Yoshida 4 o E(3)-Transformer); las líneas rojas discontinuas representan el integrador comparado (ej. RK4 o Euler). Soporta zoom con la rueda del ratón y paneo arrastrando con clic izquierdo."
  },
  "3": {
    title: "3. Selector de Escenario Astrofísico",
    body: "Permite alternar instantáneamente entre tres sistemas físicos: (a) Figura-8 Estable de Chenciner-Montgomery (3 cuerpos), (b) 3-Cuerpos Caótico (perturbación en la frontera fractal), y (c) Cúmulo Globular de Plummer con N = 128 partículas coloreadas dinámicamente según su energía cinética local."
  },
  "4": {
    title: "4. Selectores de Integrador Primario y Comparado",
    body: "Aplica el Principio de Sustitución de Liskov (LSP): cualquier método que implemente IIntegrator puede ejecutarse lado a lado sobre las mismas condiciones iniciales. Permite comparar Yoshida 4.º Orden, Runge-Kutta 4 (RK4), Velocity Verlet, Euler-Cromer, Euler Explícito y el operador neuronal E(3)-Symplectic Transformer (salto 10×)."
  },
  "5": {
    title: "5. Deslizador de Paso Temporal (Δt)",
    body: "Ajusta en vivo el tamaño de paso Δt entre 0.002 y 0.095. Al incrementar Δt por encima de 0.045, se evidencia visualmente cómo Euler Explícito o RK4 inyectan o drenan energía artificial provocando el colapso orbital, mientras Yoshida 4.º Orden preserva la figura en ocho."
  },
  "6": {
    title: "6. Botones Pausar / Reanudar y Reiniciar",
    body: "Pausar congela el bucle QTimer (~60 Hz) para analizar una divergencia específica durante la exposición oral o clase. Reiniciar restaura el estado inicial en t = 0, recalcula E₀ y L₀, limpia las estelas y vacía el búfer histórico del Transformer y del monitor ViT."
  },
  "7": {
    title: "7. Mapa Fractal Interactivo FTLE (Clic para Simular)",
    body: "Visualiza el mapa de Exponentes de Lyapunov de Tiempo Finito (FTLE) precalculado sobre 9,216 universos paralelos en GPU (dimensión fractal D₀ = 1.631). Al hacer clic sobre cualquier píxel (δvx, δvy), el visualizador traslada esa perturbación exacta al cuerpo 3 (re-centrando P = 0) y lanza esa órbita al instante."
  },
  "8": {
    title: "8. Monitor Visual Hybrid CNN–ViT (Attention Rollout)",
    body: "Una vez recolectada una ventana de 120 estados orbitales, rasteriza la trayectoria en una imagen multicanal [3, 64, 64] (plano XY en rojo, retrato de fase qx-vx en verde, qy-vy + deriva en azul), ejecuta inferencia en GPU con HybridCNNViTChaosMonitor (0.025 ms) y superpone el mapa de calor Attention Rollout junto con el diagnóstico de régimen y su porcentaje de confianza."
  }
};

document.addEventListener("DOMContentLoaded", () => {
  const hotspots = document.querySelectorAll(".hotspot");
  const titleEl = document.getElementById("inspector-title");
  const bodyEl = document.getElementById("inspector-body");

  function selectHotspot(id) {
    hotspots.forEach((btn) => btn.classList.toggle("active", btn.dataset.id === id));
    const info = HOTSPOTS_DATA[id];
    if (info && titleEl && bodyEl) {
      titleEl.textContent = info.title;
      bodyEl.textContent = info.body;
    }
  }

  hotspots.forEach((btn) => {
    btn.addEventListener("click", () => selectHotspot(btn.dataset.id));
  });
  selectHotspot("2");

  // Tabs para los escenarios de demostración
  const tabBtns = document.querySelectorAll(".tab-btn");
  const tabPanels = document.querySelectorAll(".tab-panel");
  tabBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      tabBtns.forEach((b) => b.classList.toggle("active", b.dataset.tab === target));
      tabPanels.forEach((p) => p.classList.toggle("active", p.id === target));
    });
  });

  // Lightbox para ampliación de figuras científicas
  const modal = document.getElementById("img-modal");
  const modalImg = document.getElementById("modal-img");
  document.querySelectorAll(".zoomable").forEach((img) => {
    img.addEventListener("click", () => {
      modalImg.src = img.src;
      modal.classList.add("open");
    });
  });
  if (modal) {
    modal.addEventListener("click", () => modal.classList.remove("open"));
  }

  // Resaltado activo en barra lateral al hacer scroll
  const navLinks = document.querySelectorAll(".nav-link");
  const sections = Array.from(document.querySelectorAll("section[id]"));
  window.addEventListener("scroll", () => {
    let current = sections[0]?.id || "";
    for (const sec of sections) {
      if (window.scrollY >= sec.offsetTop - 120) {
        current = sec.id;
      }
    }
    navLinks.forEach((link) => {
      const href = link.getAttribute("href") || "";
      if (href.startsWith("#")) {
        link.classList.toggle("active", href === `#${current}`);
      }
    });
  });
});
