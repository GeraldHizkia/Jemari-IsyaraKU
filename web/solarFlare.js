/**
 * Solar flare WebGL Simplex Flow Shader (with 2D Canvas fallback) for Jemari IsyaraKu.
 * Colors: ROSE RICE (#FFF6DE), SAPPAN ROSE (#FFC24B), WILD PLUM (#F4664D), INKED VIOLET (#8A2E5E).
 * Respects prefers-reduced-motion and supports explicit pause/play control (R-39).
 */

const STOPS = [
  { pos: 0.125, rgb: [255, 246, 222] },
  { pos: 0.375, rgb: [255, 194, 75] },
  { pos: 0.625, rgb: [244, 102, 77] },
  { pos: 0.875, rgb: [138, 46, 94] },
];

const VS_SOURCE = `
attribute vec2 a_position;
varying vec2 v_texCoord;
void main() {
  v_texCoord = a_position * 0.5 + 0.5;
  gl_Position = vec4(a_position, 0.0, 1.0);
}`;

const FS_SOURCE = `
precision highp float;
uniform float u_time;
uniform vec2 u_resolution;
uniform vec2 u_mouse;

vec3 mod289(vec3 x) { return x - floor(x * (1.0 / 289.0)) * 289.0; }
vec2 mod289(vec2 x) { return x - floor(x * (1.0 / 289.0)) * 289.0; }
vec3 permute(vec3 x) { return mod289(((x * 34.0) + 1.0) * x); }

float snoise(vec2 v) {
  const vec4 C = vec4(
    0.211324865405187,
    0.366025403784439,
    -0.577350269189626,
    0.024390243902439
  );
  vec2 i = floor(v + dot(v, C.yy));
  vec2 x0 = v - i + dot(i, C.xx);
  vec2 i1 = (x0.x > x0.y) ? vec2(1.0, 0.0) : vec2(0.0, 1.0);
  vec4 x12 = x0.xyxy + C.xxzz;
  x12.xy -= i1;
  i = mod289(i);
  vec3 p = permute(permute(i.y + vec3(0.0, i1.y, 1.0)) + i.x + vec3(0.0, i1.x, 1.0));
  vec3 m = max(0.5 - vec3(dot(x0, x0), dot(x12.xy, x12.xy), dot(x12.zw, x12.zw)), 0.0);
  m = m * m;
  m = m * m;
  vec3 x = 2.0 * fract(p * C.www) - 1.0;
  vec3 h = abs(x) - 0.5;
  vec3 ox = floor(x + 0.5);
  vec3 a0 = x - ox;
  m *= 1.79284291400159 - 0.85373472095314 * (a0 * a0 + h * h);
  vec3 g;
  g.x = a0.x * x0.x + h.x * x0.y;
  g.yz = a0.yz * x12.xz + h.yz * x12.yw;
  return 130.0 * dot(m, g);
}

void main() {
  vec2 st = gl_FragCoord.xy / max(u_resolution.xy, vec2(1.0));
  st.x *= u_resolution.x / max(u_resolution.y, 1.0);

  vec3 c_rose_rice = vec3(1.0, 0.965, 0.871);
  vec3 c_sappan_rose = vec3(1.0, 0.761, 0.294);
  vec3 c_wild_plum = vec3(0.957, 0.400, 0.302);
  vec3 c_inked_violet = vec3(0.541, 0.180, 0.369);

  float t = u_time * 0.28;

  vec2 q = vec2(0.0);
  q.x = snoise(st * 1.5 + vec2(t * 0.2, t * 0.15));
  q.y = snoise(st * 1.5 + vec2(t * 0.1, t * 0.25));

  vec2 r = vec2(0.0);
  r.x = snoise(st * 2.5 + 1.2 * q + vec2(1.7, 9.2) + 0.18 * t);
  r.y = snoise(st * 2.5 + 1.2 * q + vec2(8.3, 2.8) + 0.14 * t);

  float flow = (st.x * 0.45 + st.y * 0.55) + 0.35 * r.x + 0.25 * q.y;

  vec3 color = c_rose_rice;
  color = mix(color, c_sappan_rose, smoothstep(0.1, 0.45, flow));
  color = mix(color, c_wild_plum, smoothstep(0.4, 0.75, flow));
  color = mix(color, c_inked_violet, smoothstep(0.7, 1.15, flow));

  color += vec3(0.04) * snoise(st * 4.0 + t * 0.3);
  gl_FragColor = vec4(color, 1.0);
}`;

function samplePalette(t) {
  const clamped = Math.max(0, Math.min(1, t));
  if (clamped <= STOPS[0].pos) return STOPS[0].rgb;
  if (clamped >= STOPS[STOPS.length - 1].pos) return STOPS[STOPS.length - 1].rgb;
  for (let i = 0; i < STOPS.length - 1; i++) {
    const a = STOPS[i];
    const b = STOPS[i + 1];
    if (clamped >= a.pos && clamped <= b.pos) {
      const u = (clamped - a.pos) / (b.pos - a.pos || 1);
      const s = u * u * (3 - 2 * u);
      return [
        Math.round(a.rgb[0] + (b.rgb[0] - a.rgb[0]) * s),
        Math.round(a.rgb[1] + (b.rgb[1] - a.rgb[1]) * s),
        Math.round(a.rgb[2] + (b.rgb[2] - a.rgb[2]) * s),
      ];
    }
  }
  return STOPS[0].rgb;
}

export function initSolarFlare(canvas, toggleBtn) {
  if (!canvas) return null;

  const reducedMotionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
  let isPaused = reducedMotionQuery.matches;
  let rafId = null;
  let elapsedSec = 1.8;
  let lastTs = 0;

  const gl = canvas.getContext("webgl") || canvas.getContext("experimental-webgl");
  let renderFrame = null;

  if (gl) {
    const compile = (type, src) => {
      const s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      return s;
    };
    const prog = gl.createProgram();
    gl.attachShader(prog, compile(gl.VERTEX_SHADER, VS_SOURCE));
    gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, FS_SOURCE));
    gl.linkProgram(prog);
    gl.useProgram(prog);

    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const pos = gl.getAttribLocation(prog, "a_position");
    gl.enableVertexAttribArray(pos);
    gl.vertexAttribPointer(pos, 2, gl.FLOAT, false, 0, 0);

    const uTime = gl.getUniformLocation(prog, "u_time");
    const uRes = gl.getUniformLocation(prog, "u_resolution");
    const uMouse = gl.getUniformLocation(prog, "u_mouse");
    const mouse = { x: 640, y: 360 };

    window.addEventListener("mousemove", (event) => {
      const rect = canvas.getBoundingClientRect();
      if (rect.width && rect.height) {
        const nx = (event.clientX - rect.left) / rect.width;
        const ny = 1.0 - (event.clientY - rect.top) / rect.height;
        mouse.x = nx * canvas.width;
        mouse.y = ny * canvas.height;
      }
    });

    renderFrame = (sec) => {
      gl.viewport(0, 0, canvas.width, canvas.height);
      if (uTime) gl.uniform1f(uTime, sec);
      if (uRes) gl.uniform2f(uRes, canvas.width, canvas.height);
      if (uMouse) gl.uniform2f(uMouse, mouse.x, mouse.y);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    };
  } else {
    const ctx2d = canvas.getContext("2d", { alpha: false });
    if (!ctx2d) return null;
    const offscreen = document.createElement("canvas");
    offscreen.width = 96;
    offscreen.height = 54;
    const offCtx = offscreen.getContext("2d");
    const imgData = offCtx.createImageData(offscreen.width, offscreen.height);

    renderFrame = (sec) => {
      const w = offscreen.width;
      const h = offscreen.height;
      const d = imgData.data;
      for (let y = 0; y < h; y++) {
        const ny = y / h;
        for (let x = 0; x < w; x++) {
          const nx = x / w;
          const sample =
            nx * 0.55 +
            ny * 0.45 +
            Math.sin(nx * 2.4 + sec * 0.25) * 0.16 +
            Math.cos(ny * 2.1 - sec * 0.18 + nx * 1.3) * 0.14;
          const [r, g, b] = samplePalette(sample);
          const p = (y * w + x) * 4;
          d[p] = r;
          d[p + 1] = g;
          d[p + 2] = b;
          d[p + 3] = 255;
        }
      }
      offCtx.putImageData(imgData, 0, 0);
      ctx2d.drawImage(offscreen, 0, 0, canvas.width, canvas.height);
    };
  }

  function syncSize() {
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(320, Math.round(rect.width || 1280));
    const h = Math.max(180, Math.round(rect.height || 460));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
      renderFrame(elapsedSec);
    }
  }

  function tick(ts) {
    if (isPaused || document.hidden) {
      rafId = null;
      return;
    }
    if (!lastTs) lastTs = ts;
    const dt = Math.min(0.1, (ts - lastTs) / 1000);
    lastTs = ts;
    elapsedSec += dt;
    renderFrame(elapsedSec);
    rafId = requestAnimationFrame(tick);
  }

  function syncButton() {
    if (!toggleBtn) return;
    toggleBtn.setAttribute("aria-pressed", String(isPaused));
    const labelEl = toggleBtn.querySelector("[data-motion-label]");
    const iconEl = toggleBtn.querySelector("[data-motion-icon]");
    if (labelEl) {
      labelEl.textContent = isPaused ? "Putar latar" : "Jeda latar";
    }
    if (iconEl) {
      iconEl.innerHTML = isPaused
        ? '<path d="M5 3.5v9l7-4.5-7-4.5Z" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/>'
        : '<path d="M5.5 3.5v9M10.5 3.5v9" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>';
    }
  }

  function setPaused(nextPaused) {
    isPaused = Boolean(nextPaused);
    syncButton();
    if (isPaused) {
      if (rafId) cancelAnimationFrame(rafId);
      rafId = null;
    } else {
      lastTs = 0;
      if (!rafId) rafId = requestAnimationFrame(tick);
    }
  }

  if (toggleBtn) {
    toggleBtn.addEventListener("click", () => setPaused(!isPaused));
  }

  reducedMotionQuery.addEventListener("change", (e) => {
    setPaused(e.matches);
  });

  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && !isPaused && !rafId) {
      lastTs = 0;
      rafId = requestAnimationFrame(tick);
    }
  });

  if (typeof ResizeObserver !== "undefined") {
    new ResizeObserver(syncSize).observe(canvas);
  } else {
    window.addEventListener("resize", syncSize);
  }

  syncSize();
  renderFrame(elapsedSec);
  syncButton();
  if (!isPaused) {
    rafId = requestAnimationFrame(tick);
  }

  return { setPaused };
}
