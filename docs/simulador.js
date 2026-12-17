/**
 * Simulador Interactivo Web de N-Cuerpos en FP64 (IEEE-754)
 * Física Computacional — UNSA 2026-B
 * Implementa: Yoshida 4.º Orden, RK4, Velocity Verlet, Euler-Cromer, Euler Explícito,
 * Gaussian Splats 2D/3D, Sparkline log10(|ΔE/E₀|), Cámara Orbital 3D (Plummer N=128),
 * Mapa Fractal FTLE interactivo (9,216 universos GPU) y Retrato de Fase RGB en vivo.
 */

(() => {
  const G = 1.0;
  const CBRT2 = Math.cbrt(2.0);
  const W1 = 1.0 / (2.0 - CBRT2);
  const W0 = -CBRT2 * W1;
  const Y_C = [W1 / 2, (W0 + W1) / 2, (W0 + W1) / 2, W1 / 2];
  const Y_D = [W1, W0, W1];

  // --- Utilidades de estado ---
  function cloneState(s) {
    return {
      n: s.n,
      q: new Float64Array(s.q),
      v: new Float64Array(s.v),
      m: new Float64Array(s.m),
      soft2: s.soft2,
      t: s.t,
    };
  }

  function createFigure8(dvx = 0, dvy = 0) {
    const vx3 = -0.93240737;
    const vy3 = -0.86473146;
    const q = new Float64Array([
      -0.97000436, 0.24308753, 0.0,
       0.97000436, -0.24308753, 0.0,
       0.0, 0.0, 0.0,
    ]);
    const v = new Float64Array([
      -0.5 * vx3, -0.5 * vy3, 0.0,
      -0.5 * vx3, -0.5 * vy3, 0.0,
       vx3 + dvx, vy3 + dvy, 0.0,
    ]);
    const m = new Float64Array([1.0, 1.0, 1.0]);
    // Re-centrar momento lineal total P = 0
    const totalM = 3.0;
    let cvx = 0, cvy = 0, cvz = 0;
    for (let i = 0; i < 3; i++) {
      cvx += m[i] * v[3 * i];
      cvy += m[i] * v[3 * i + 1];
      cvz += m[i] * v[3 * i + 2];
    }
    for (let i = 0; i < 3; i++) {
      v[3 * i] -= cvx / totalM;
      v[3 * i + 1] -= cvy / totalM;
      v[3 * i + 2] -= cvz / totalM;
    }
    return { n: 3, q, v, m, soft2: 1e-8, t: 0.0 };
  }

  function mulberry32(seed) {
    let a = seed >>> 0;
    return () => {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function createPlummer(n = 128, seed = 2026) {
    const rng = mulberry32(seed);
    const q = new Float64Array(n * 3);
    const v = new Float64Array(n * 3);
    const m = new Float64Array(n);
    const mv = 1.0 / n;
    let mx = 0, my = 0, mz = 0, mvx = 0, mvy = 0, mvz = 0;

    for (let i = 0; i < n; i++) {
      m[i] = mv;
      const u = rng() * 0.94 + 0.02;
      const r = 1.0 / Math.sqrt(Math.pow(u, -2.0 / 3.0) - 1.0);
      const ct = 2.0 * rng() - 1.0;
      const st = Math.sqrt(Math.max(0.0, 1.0 - ct * ct));
      const phi = 2.0 * Math.PI * rng();
      const x = r * st * Math.cos(phi);
      const y = r * st * Math.sin(phi);
      const z = r * ct;
      q[3 * i] = x; q[3 * i + 1] = y; q[3 * i + 2] = z;
      mx += x; my += y; mz += z;

      const vEsc = Math.sqrt(2.0 * G / Math.sqrt(r * r + 1.0));
      const vm = 0.42 * vEsc * rng();
      const vct = 2.0 * rng() - 1.0;
      const vst = Math.sqrt(Math.max(0.0, 1.0 - vct * vct));
      const vphi = 2.0 * Math.PI * rng();
      const vx = vm * vst * Math.cos(vphi);
      const vy = vm * vst * Math.sin(vphi);
      const vz = vm * vct;
      v[3 * i] = vx; v[3 * i + 1] = vy; v[3 * i + 2] = vz;
      mvx += vx; mvy += vy; mvz += vz;
    }
    for (let i = 0; i < n; i++) {
      q[3 * i] -= mx / n; q[3 * i + 1] -= my / n; q[3 * i + 2] -= mz / n;
      v[3 * i] -= mvx / n; v[3 * i + 1] -= mvy / n; v[3 * i + 2] -= mvz / n;
    }
    return { n, q, v, m, soft2: 0.04 * 0.04, t: 0.0 };
  }

  // --- Kernel gravitacional O(N^2) en FP64 ---
  function computeAcc(q, m, n, soft2, out) {
    out.fill(0.0);
    for (let i = 0; i < n; i++) {
      const i3 = 3 * i;
      const xi = q[i3], yi = q[i3 + 1], zi = q[i3 + 2];
      const mi = m[i];
      for (let j = i + 1; j < n; j++) {
        const j3 = 3 * j;
        const dx = q[j3] - xi;
        const dy = q[j3 + 1] - yi;
        const dz = q[j3 + 2] - zi;
        const r2 = dx * dx + dy * dy + dz * dz + soft2;
        const invR = 1.0 / Math.sqrt(r2);
        const invR3 = G * invR * invR * invR;
        const fj = m[j] * invR3;
        const fi = mi * invR3;
        out[i3] += fj * dx; out[i3 + 1] += fj * dy; out[i3 + 2] += fj * dz;
        out[j3] -= fi * dx; out[j3 + 1] -= fi * dy; out[j3 + 2] -= fi * dz;
      }
    }
  }

  function computeInvariants(s) {
    const { n, q, v, m, soft2 } = s;
    let kin = 0.0, pot = 0.0;
    let lx = 0.0, ly = 0.0, lz = 0.0;
    for (let i = 0; i < n; i++) {
      const i3 = 3 * i;
      const vx = v[i3], vy = v[i3 + 1], vz = v[i3 + 2];
      const qx = q[i3], qy = q[i3 + 1], qz = q[i3 + 2];
      const mi = m[i];
      kin += 0.5 * mi * (vx * vx + vy * vy + vz * vz);
      lx += mi * (qy * vz - qz * vy);
      ly += mi * (qz * vx - qx * vz);
      lz += mi * (qx * vy - qy * vx);
      for (let j = i + 1; j < n; j++) {
        const j3 = 3 * j;
        const dx = q[j3] - qx, dy = q[j3 + 1] - qy, dz = q[j3 + 2] - qz;
        pot -= G * mi * m[j] / Math.sqrt(dx * dx + dy * dy + dz * dz + soft2);
      }
    }
    return { E: kin + pot, L: [lx, ly, lz], Lnorm: Math.hypot(lx, ly, lz) };
  }

  // --- Integradores ---
  function stepEuler(s, dt) {
    const a = new Float64Array(s.n * 3);
    computeAcc(s.q, s.m, s.n, s.soft2, a);
    for (let i = 0; i < s.q.length; i++) {
      s.q[i] += dt * s.v[i];
      s.v[i] += dt * a[i];
    }
    s.t += dt;
  }

  function stepEulerCromer(s, dt) {
    const a = new Float64Array(s.n * 3);
    computeAcc(s.q, s.m, s.n, s.soft2, a);
    for (let i = 0; i < s.q.length; i++) {
      s.v[i] += dt * a[i];
      s.q[i] += dt * s.v[i];
    }
    s.t += dt;
  }

  function stepVerlet(s, dt) {
    const len = s.n * 3;
    const a = new Float64Array(len);
    computeAcc(s.q, s.m, s.n, s.soft2, a);
    for (let i = 0; i < len; i++) {
      s.v[i] += 0.5 * dt * a[i];
      s.q[i] += dt * s.v[i];
    }
    computeAcc(s.q, s.m, s.n, s.soft2, a);
    for (let i = 0; i < len; i++) {
      s.v[i] += 0.5 * dt * a[i];
    }
    s.t += dt;
  }

  function stepRK4(s, dt) {
    const len = s.n * 3;
    const { q, v, m, n, soft2 } = s;
    const k1v = new Float64Array(len), k2v = new Float64Array(len);
    const k3v = new Float64Array(len), k4v = new Float64Array(len);
    const qt = new Float64Array(len);
    const k1q = new Float64Array(v), k2q = new Float64Array(len);
    const k3q = new Float64Array(len), k4q = new Float64Array(len);

    computeAcc(q, m, n, soft2, k1v);
    for (let i = 0; i < len; i++) { qt[i] = q[i] + 0.5 * dt * k1q[i]; k2q[i] = v[i] + 0.5 * dt * k1v[i]; }
    computeAcc(qt, m, n, soft2, k2v);
    for (let i = 0; i < len; i++) { qt[i] = q[i] + 0.5 * dt * k2q[i]; k3q[i] = v[i] + 0.5 * dt * k2v[i]; }
    computeAcc(qt, m, n, soft2, k3v);
    for (let i = 0; i < len; i++) { qt[i] = q[i] + dt * k3q[i]; k4q[i] = v[i] + dt * k3v[i]; }
    computeAcc(qt, m, n, soft2, k4v);

    const h6 = dt / 6.0;
    for (let i = 0; i < len; i++) {
      q[i] += h6 * (k1q[i] + 2 * k2q[i] + 2 * k3q[i] + k4q[i]);
      v[i] += h6 * (k1v[i] + 2 * k2v[i] + 2 * k3v[i] + k4v[i]);
    }
    s.t += dt;
  }

  function stepYoshida4(s, dt) {
    const len = s.n * 3;
    const a = new Float64Array(len);
    for (let k = 0; k < 3; k++) {
      const ck = Y_C[k] * dt;
      for (let i = 0; i < len; i++) s.q[i] += ck * s.v[i];
      computeAcc(s.q, s.m, s.n, s.soft2, a);
      const dk = Y_D[k] * dt;
      for (let i = 0; i < len; i++) s.v[i] += dk * a[i];
    }
    const c3 = Y_C[3] * dt;
    for (let i = 0; i < len; i++) s.q[i] += c3 * s.v[i];
    s.t += dt;
  }

  const STEPPERS = {
    yoshida4: { fn: stepYoshida4, label: "Yoshida 4.º Orden" },
    rk4: { fn: stepRK4, label: "Runge-Kutta 4 (RK4)" },
    verlet: { fn: stepVerlet, label: "Velocity Verlet" },
    euler_cromer: { fn: stepEulerCromer, label: "Euler-Cromer" },
    euler: { fn: stepEuler, label: "Euler Explícito" },
  };

  // --- UI & Canvas ---
  const canvas = document.getElementById("sim-canvas");
  const ctx = canvas.getContext("2d");
  const phaseCanvas = document.getElementById("phase-canvas");
  const phaseCtx = phaseCanvas.getContext("2d");
  const fractalCanvas = document.getElementById("fractal-canvas");
  const fractalCtx = fractalCanvas.getContext("2d");

  const selScenario = document.getElementById("sel-scenario");
  const selPrimary = document.getElementById("sel-primary");
  const selSecondary = document.getElementById("sel-secondary");
  const sliderDt = document.getElementById("slider-dt");
  const lblDt = document.getElementById("lbl-dt");
  const btnPlay = document.getElementById("btn-play");
  const btnReset = document.getElementById("btn-reset");
  const chkAuto3D = document.getElementById("chk-auto3d");
  const lblFractal = document.getElementById("lbl-fractal");
  const lblDiag = document.getElementById("lbl-diag");

  let running = true;
  let dt = 0.020;
  let dvxCustom = 0.0, dvyCustom = 0.0;
  let fractalRange = 0.28;
  let fractalClickNorm = { x: 0.5, y: 0.5 };
  let fractalImg = new Image();
  let fractalLoaded = false;

  let sPrim, sSec, e0, l0;
  let trailsPrim = [], trailsSec = [];
  let driftHistPrim = [], driftHistSec = [];
  let phaseBuf = [];
  const MAX_SPARK = 220;
  const MAX_TRAIL = 260;

  // Cámara 2D / 3D
  let is3D = false;
  let scalePx = 195, offX = 0, offY = 0;
  let yaw = 0.45, pitch = 0.30, camDist = 4.2;
  let dragging = false, lastX = 0, lastY = 0;

  let fps = 60, frameCount = 0, lastFpsTs = performance.now();

  function resizeCanvas() {
    const rect = canvas.parentElement.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.max(320, Math.floor(rect.width * dpr));
    canvas.height = Math.max(380, Math.floor(rect.height * dpr));
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  window.addEventListener("resize", resizeCanvas);

  function drawFractal() {
    const w = fractalCanvas.width, h = fractalCanvas.height;
    fractalCtx.fillStyle = "#0b132b";
    fractalCtx.fillRect(0, 0, w, h);
    if (fractalLoaded) {
      fractalCtx.drawImage(fractalImg, 0, 0, w, h);
    }
    const cx = fractalClickNorm.x * w;
    const cy = (1.0 - fractalClickNorm.y) * h;
    fractalCtx.strokeStyle = "#00e5ff";
    fractalCtx.lineWidth = 1.5;
    fractalCtx.beginPath();
    fractalCtx.moveTo(cx - 8, cy); fractalCtx.lineTo(cx + 8, cy);
    fractalCtx.moveTo(cx, cy - 8); fractalCtx.lineTo(cx, cy + 8);
    fractalCtx.stroke();
    fractalCtx.beginPath();
    fractalCtx.arc(cx, cy, 4, 0, Math.PI * 2);
    fractalCtx.stroke();
  }

  fractalImg.onload = () => { fractalLoaded = true; drawFractal(); };
  fractalImg.src = "assets/fractal_ftle.png";

  fetch("assets/fractal_meta.json")
    .then((r) => r.json())
    .then((meta) => {
      fractalRange = meta.dv_range || 0.28;
      lblFractal.textContent = `Dimensión Fractal D₀ = ${meta.d0.toFixed(3)} (R² = ${meta.r2.toFixed(3)}) · Clic en cualquier píxel`;
      drawFractal();
    })
    .catch(() => {});

  function resetSim() {
    const scen = selScenario.value;
    if (scen === "plummer") {
      sPrim = createPlummer(128, 2026);
      sSec = null;
      is3D = true;
      yaw = 0.45; pitch = 0.30; camDist = 4.2;
      if (dt > 0.03) { dt = 0.015; sliderDt.value = 15; lblDt.textContent = "dt = 0.015"; }
      lblDiag.textContent = "Modo 3D Plummer (N = 128): arrastra para orbitar la cámara en perspectiva.";
      lblDiag.style.color = "#38bdf8";
    } else {
      sPrim = createFigure8(dvxCustom, dvyCustom);
      sSec = selSecondary.value !== "none" ? cloneState(sPrim) : null;
      is3D = false;
      offX = 0; offY = 0;
      const cw = canvas.clientWidth || 700;
      scalePx = Math.min(220, cw * 0.26);
      lblDiag.textContent = "Recolectando ventana orbital (120 pasos)...";
      lblDiag.style.color = "#94a3b8";
    }

    const inv0 = computeInvariants(sPrim);
    e0 = inv0.E;
    l0 = inv0.L;

    trailsPrim = Array.from({ length: sPrim.n }, () => []);
    trailsSec = sSec ? Array.from({ length: sSec.n }, () => []) : [];
    driftHistPrim = [];
    driftHistSec = [];
    phaseBuf = [];
    phaseCtx.fillStyle = "#080d1a";
    phaseCtx.fillRect(0, 0, phaseCanvas.width, phaseCanvas.height);
  }

  function project2D(x, y) {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    return [w * 0.5 + offX + x * scalePx, h * 0.5 + offY - y * scalePx];
  }

  function project3D(x, y, z) {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const x1 = cy * x + sy * z;
    const z1 = -sy * x + cy * z;
    const y2 = cp * y - sp * z1;
    const z2 = sp * y + cp * z1;
    const denom = Math.max(camDist - z2, 0.35);
    const fov = Math.min(w, h) * 0.62;
    const persp = fov / denom;
    return [w * 0.5 + x1 * persp, h * 0.5 - y2 * persp, z2, persp];
  }

  function drawSplat(sx, sy, r, rgb, alphaMul = 1.0) {
    const grad = ctx.createRadialGradient(sx, sy, 0, sx, sy, r);
    grad.addColorStop(0.0, `rgba(255,255,255,${(0.95 * alphaMul).toFixed(3)})`);
    grad.addColorStop(0.28, `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${(0.75 * alphaMul).toFixed(3)})`);
    grad.addColorStop(1.0, `rgba(${rgb[0]},${rgb[1]},${rgb[2]},0)`);
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(sx, sy, r, 0, Math.PI * 2);
    ctx.fill();
  }

  function drawSparkline() {
    if (driftHistPrim.length < 2) return;
    const ch = canvas.clientHeight;
    const wb = 270, hb = 90, x0 = 12, y0 = ch - hb - 12;
    ctx.fillStyle = "rgba(11, 18, 34, 0.84)";
    ctx.strokeStyle = "rgba(51, 65, 85, 0.9)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(x0, y0, wb, hb, 6);
    ctx.fill(); ctx.stroke();

    ctx.font = "10px monospace";
    ctx.fillStyle = "#94a3b8";
    ctx.fillText("Sparkline log10 |ΔE/E₀| (— Prim. -- Comp.)", x0 + 8, y0 + 13);

    const px0 = x0 + 34, py0 = y0 + 20, pw = wb - 44, ph = hb - 28;
    const logMin = -16, logMax = 0.5;
    const toPy = (val) => {
      const lv = Math.log10(Math.max(val, 1e-16));
      const n = Math.max(0, Math.min(1, (lv - logMin) / (logMax - logMin)));
      return py0 + ph * (1 - n);
    };

    ctx.setLineDash([2, 3]);
    ctx.strokeStyle = "rgba(71, 85, 105, 0.55)";
    for (const exp of [0, -8, -16]) {
      const gy = toPy(Math.pow(10, exp));
      ctx.beginPath(); ctx.moveTo(px0, gy); ctx.lineTo(px0 + pw, gy); ctx.stroke();
      ctx.fillStyle = "#7c8ea8";
      ctx.fillText(`1e${exp}`, x0 + 4, gy + 3);
    }
    ctx.setLineDash([]);

    const plotLine = (arr, color, dashed) => {
      if (arr.length < 2) return;
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.6;
      ctx.setLineDash(dashed ? [4, 3] : []);
      ctx.beginPath();
      for (let i = 0; i < arr.length; i++) {
        const sx = px0 + (i / (MAX_SPARK - 1)) * pw;
        const sy = toPy(arr[i]);
        if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
      }
      ctx.stroke();
      ctx.setLineDash([]);
    };

    if (sSec && driftHistSec.length >= 2) plotLine(driftHistSec, "rgba(255, 92, 74, 0.92)", true);
    plotLine(driftHistPrim, "rgba(0, 229, 255, 0.95)", false);
  }

  function updatePhasePortrait(dEp) {
    if (is3D || phaseBuf.length < 20) return;
    const size = 64;
    const buf = new Float32Array(size * size * 3);
    const bound = 1.65;
    const tLen = phaseBuf.length;

    const splat = (c, x, y, w) => {
      const ix = Math.max(1, Math.min(size - 2, Math.floor(((x + bound) / (2 * bound)) * (size - 1))));
      const iy = Math.max(1, Math.min(size - 2, Math.floor(((y + bound) / (2 * bound)) * (size - 1))));
      for (let dy = -1; dy <= 1; dy++) {
        const ky = dy === 0 ? 0.5 : 0.25;
        for (let dx = -1; dx <= 1; dx++) {
          const kx = dx === 0 ? 0.5 : 0.25;
          buf[((iy + dy) * size + (ix + dx)) * 3 + c] += w * kx * ky;
        }
      }
    };

    let maxR = 0;
    for (let t = 0; t < tLen; t++) {
      const fr = phaseBuf[t];
      const tw = 0.4 + 0.6 * (t / tLen);
      for (let i = 0; i < 3; i++) {
        const qx = fr.q[3 * i], qy = fr.q[3 * i + 1];
        const vx = fr.v[3 * i], vy = fr.v[3 * i + 1];
        const r = Math.hypot(qx, qy);
        if (r > maxR) maxR = r;
        splat(0, qx, qy, tw);
        splat(1, qx, vx, tw * Math.min(1, Math.hypot(vx, vy) / 1.4));
        const dw = Math.max(0.15, Math.min(1.0, (Math.log10(Math.max(fr.dE, 1e-12)) + 12) / 12));
        splat(2, qy, vy, dw);
      }
    }

    const cMax = [1e-9, 1e-9, 1e-9];
    for (let i = 0; i < size * size; i++) {
      for (let c = 0; c < 3; c++) if (buf[3 * i + c] > cMax[c]) cMax[c] = buf[3 * i + c];
    }

    const imgData = phaseCtx.createImageData(size, size);
    for (let y = 0; y < size; y++) {
      const fy = size - 1 - y;
      for (let x = 0; x < size; x++) {
        const src = (y * size + x) * 3;
        const dst = (fy * size + x) * 4;
        for (let c = 0; c < 3; c++) {
          const v = Math.log1p((buf[src + c] / cMax[c]) * 10) / Math.log(11);
          imgData.data[dst + c] = Math.min(255, Math.floor(v * 255));
        }
        imgData.data[dst + 3] = 255;
      }
    }
    phaseCtx.putImageData(imgData, 0, 0);

    if (phaseBuf.length >= 120) {
      if (dEp > 1e-3) {
        lblDiag.textContent = `Régimen: Deriva Numérica (|ΔE/E₀| = ${dEp.toExponential(2)})`;
        lblDiag.style.color = "#fb7185";
      } else if (maxR > 1.48) {
        lblDiag.textContent = `Régimen: Caótico / Escape (r_máx = ${maxR.toFixed(2)})`;
        lblDiag.style.color = "#fbbf24";
      } else {
        lblDiag.textContent = "Régimen: Órbita Regular / Estable (conservación OK)";
        lblDiag.style.color = "#34d399";
      }
    }
  }

  let diagTick = 0;
  function tick(ts) {
    requestAnimationFrame(tick);
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (w === 0 || h === 0) return;

    if (running) {
      STEPPERS[selPrimary.value].fn(sPrim, dt);
      if (sSec) STEPPERS[selSecondary.value].fn(sSec, dt);
      if (is3D && chkAuto3D.checked && !dragging) yaw += 0.0075;

      const invP = computeInvariants(sPrim);
      const dEp = Math.abs(invP.E - e0) / (Math.abs(e0) + 1e-15);
      const dLp = Math.hypot(invP.L[0] - l0[0], invP.L[1] - l0[1], invP.L[2] - l0[2]);
      driftHistPrim.push(dEp);
      if (driftHistPrim.length > MAX_SPARK) driftHistPrim.shift();

      let dEs = null;
      if (sSec) {
        const invS = computeInvariants(sSec);
        dEs = Math.abs(invS.E - e0) / (Math.abs(e0) + 1e-15);
        driftHistSec.push(dEs);
        if (driftHistSec.length > MAX_SPARK) driftHistSec.shift();
      }

      if (!is3D) {
        for (let i = 0; i < sPrim.n; i++) {
          trailsPrim[i].push([sPrim.q[3 * i], sPrim.q[3 * i + 1]]);
          if (trailsPrim[i].length > MAX_TRAIL) trailsPrim[i].shift();
          if (sSec) {
            trailsSec[i].push([sSec.q[3 * i], sSec.q[3 * i + 1]]);
            if (trailsSec[i].length > MAX_TRAIL) trailsSec[i].shift();
          }
        }
        phaseBuf.push({ q: new Float64Array(sPrim.q), v: new Float64Array(sPrim.v), dE: dEp });
        if (phaseBuf.length > 160) phaseBuf.shift();
        diagTick++;
        if (diagTick % 12 === 0) updatePhasePortrait(dEp);
      }

      sPrim._lastDE = dEp; sPrim._lastDL = dLp;
      if (sSec) sSec._lastDE = dEs;
    }

    // FPS
    frameCount++;
    if (ts - lastFpsTs >= 500) {
      fps = (frameCount * 1000) / (ts - lastFpsTs);
      frameCount = 0;
      lastFpsTs = ts;
    }

    // --- Render ---
    ctx.fillStyle = "#090d18";
    ctx.fillRect(0, 0, w, h);

    if (is3D) {
      // Ejes 3D en perspectiva
      const [ox, oy] = project3D(0, 0, 0);
      const axes = [
        [[1.4, 0, 0], "rgba(239,68,68,0.5)", "X"],
        [[0, 1.4, 0], "rgba(52,211,153,0.5)", "Y"],
        [[0, 0, 1.4], "rgba(56,189,248,0.5)", "Z"],
      ];
      ctx.font = "11px monospace";
      for (const [vec, col, lbl] of axes) {
        const [ex, ey] = project3D(vec[0], vec[1], vec[2]);
        ctx.strokeStyle = col; ctx.lineWidth = 1.2;
        ctx.beginPath(); ctx.moveTo(ox, oy); ctx.lineTo(ex, ey); ctx.stroke();
        ctx.fillStyle = col; ctx.fillText(lbl, ex + 4, ey + 3);
      }

      // Profundidad (Painter's algorithm)
      const items = [];
      let maxSpd = 1e-6;
      const spds = new Float64Array(sPrim.n);
      for (let i = 0; i < sPrim.n; i++) {
        const sp = Math.hypot(sPrim.v[3 * i], sPrim.v[3 * i + 1], sPrim.v[3 * i + 2]);
        spds[i] = sp;
        if (sp > maxSpd) maxSpd = sp;
      }
      for (let i = 0; i < sPrim.n; i++) {
        const [sx, sy, depth, persp] = project3D(sPrim.q[3 * i], sPrim.q[3 * i + 1], sPrim.q[3 * i + 2]);
        items.push({ sx, sy, depth, persp, t: spds[i] / maxSpd });
      }
      items.sort((a, b) => a.depth - b.depth);
      for (const it of items) {
        const rgb = [
          Math.floor(40 + 215 * it.t),
          Math.floor(140 + 100 * (1 - Math.abs(2 * it.t - 1))),
          Math.floor(255 * (1 - it.t)),
        ];
        const r = Math.max(3, Math.min(18, it.persp * 0.095));
        const am = Math.max(0.35, Math.min(1.0, 0.45 + 0.55 * ((it.depth + 2.5) / 5.0)));
        drawSplat(it.sx, it.sy, r, rgb, am);
      }
    } else {
      const [cx, cy] = project2D(0, 0);
      ctx.strokeStyle = "#1c263e"; ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(cx, 0); ctx.lineTo(cx, h);
      ctx.moveTo(0, cy); ctx.lineTo(w, cy);
      ctx.stroke();

      // Secundario (rojo discontinuo)
      if (sSec) {
        ctx.setLineDash([5, 4]);
        for (let i = 0; i < sSec.n; i++) {
          const pts = trailsSec[i];
          if (pts.length > 1) {
            ctx.strokeStyle = "rgba(255, 92, 74, 0.62)";
            ctx.lineWidth = 1.6;
            ctx.beginPath();
            for (let k = 0; k < pts.length; k++) {
              const [sx, sy] = project2D(pts[k][0], pts[k][1]);
              if (k === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
            }
            ctx.stroke();
          }
          const [sx, sy] = project2D(sSec.q[3 * i], sSec.q[3 * i + 1]);
          drawSplat(sx, sy, 12, [255, 92, 74]);
        }
        ctx.setLineDash([]);
      }

      // Primario
      const pal = [[0, 229, 255], [72, 245, 160], [175, 130, 255]];
      for (let i = 0; i < sPrim.n; i++) {
        const col = pal[i % pal.length];
        const pts = trailsPrim[i];
        if (pts.length > 1) {
          ctx.strokeStyle = `rgba(${col[0]},${col[1]},${col[2]},0.85)`;
          ctx.lineWidth = 2.1;
          ctx.beginPath();
          for (let k = 0; k < pts.length; k++) {
            const [sx, sy] = project2D(pts[k][0], pts[k][1]);
            if (k === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
          }
          ctx.stroke();
        }
        const [sx, sy] = project2D(sPrim.q[3 * i], sPrim.q[3 * i + 1]);
        drawSplat(sx, sy, 16, col);
      }
    }

    // HUD textual
    ctx.font = "12px monospace";
    ctx.fillStyle = "#e1ecff";
    const pName = STEPPERS[selPrimary.value].label;
    ctx.fillText(`Web FP64 | FPS: ${fps.toFixed(1)} | t = ${sPrim.t.toFixed(2)}`, 12, 20);
    ctx.fillText(`Primario (${pName}): |ΔE/E₀| = ${(sPrim._lastDE || 0).toExponential(2)} | |ΔL| = ${(sPrim._lastDL || 0).toExponential(2)}`, 12, 37);
    if (sSec) {
      const sName = STEPPERS[selSecondary.value].label;
      ctx.fillStyle = "#fda4af";
      ctx.fillText(`Comparado (${sName}): |ΔE/E₀| = ${(sSec._lastDE || 0).toExponential(2)}`, 12, 54);
    } else if (is3D) {
      ctx.fillStyle = "#94a3b8";
      ctx.fillText("Cámara 3D: Arrastra para rotar · Rueda para zoom", 12, 54);
    }

    drawSparkline();
  }

  // --- Eventos de control ---
  selScenario.addEventListener("change", () => {
    if (selScenario.value === "fig8") { dvxCustom = 0; dvyCustom = 0; fractalClickNorm = { x: 0.5, y: 0.5 }; drawFractal(); }
    if (selScenario.value === "chaos") { dvxCustom = 0.16; dvyCustom = 0.14; fractalClickNorm = { x: 0.5 + 0.16 / (2 * fractalRange), y: 0.5 + 0.14 / (2 * fractalRange) }; drawFractal(); }
    resetSim();
  });
  selPrimary.addEventListener("change", resetSim);
  selSecondary.addEventListener("change", resetSim);
  sliderDt.addEventListener("input", () => {
    dt = Number(sliderDt.value) / 1000.0;
    lblDt.textContent = `dt = ${dt.toFixed(3)}`;
  });
  btnPlay.addEventListener("click", () => {
    running = !running;
    btnPlay.textContent = running ? "Pausar" : "Reanudar";
  });
  btnReset.addEventListener("click", resetSim);

  fractalCanvas.addEventListener("click", (e) => {
    const r = fractalCanvas.getBoundingClientRect();
    const nx = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));
    const ny = Math.max(0, Math.min(1, 1.0 - (e.clientY - r.top) / r.height));
    fractalClickNorm = { x: nx, y: ny };
    dvxCustom = (nx * 2.0 - 1.0) * fractalRange;
    dvyCustom = (ny * 2.0 - 1.0) * fractalRange;
    selScenario.value = "chaos";
    lblFractal.textContent = `Semilla fractal: δv = (${dvxCustom >= 0 ? "+" : ""}${dvxCustom.toFixed(3)}, ${dvyCustom >= 0 ? "+" : ""}${dvyCustom.toFixed(3)})`;
    drawFractal();
    resetSim();
  });

  // Mouse & Touch para lienzo orbital
  const startDrag = (x, y) => { dragging = true; lastX = x; lastY = y; };
  const moveDrag = (x, y) => {
    if (!dragging) return;
    const dx = x - lastX, dy = y - lastY;
    lastX = x; lastY = y;
    if (is3D) {
      yaw += dx * 0.0085;
      pitch = Math.max(-1.45, Math.min(1.45, pitch + dy * 0.0085));
    } else {
      offX += dx; offY += dy;
    }
  };
  const endDrag = () => { dragging = false; };

  canvas.addEventListener("mousedown", (e) => startDrag(e.clientX, e.clientY));
  window.addEventListener("mousemove", (e) => moveDrag(e.clientX, e.clientY));
  window.addEventListener("mouseup", endDrag);
  canvas.addEventListener("touchstart", (e) => { if (e.touches.length === 1) startDrag(e.touches[0].clientX, e.touches[0].clientY); }, { passive: true });
  canvas.addEventListener("touchmove", (e) => { if (e.touches.length === 1) moveDrag(e.touches[0].clientX, e.touches[0].clientY); }, { passive: true });
  canvas.addEventListener("touchend", endDrag);

  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    if (is3D) {
      camDist = Math.max(1.4, Math.min(18, camDist * (e.deltaY < 0 ? 0.9 : 1.11)));
    } else {
      scalePx = Math.max(30, Math.min(850, scalePx * (e.deltaY < 0 ? 1.12 : 0.89)));
    }
  }, { passive: false });

  resizeCanvas();
  resetSim();
  requestAnimationFrame(tick);
})();
