"""Write an interactive 4D viewer (one self-contained HTML file, three.js from a CDN) for point clouds that move over time.

    from phystate.viewer import Cloud, Overlay, write_viewer
    write_viewer("out.html", "My clip", [Cloud("PhyState", pos, rgb, vel=vel, coll=coll, frames=jpegs)], observed=6)

Coordinates are z-up (convert camera coordinates first, see `opencv_to_zup`). One button per Cloud; the orbit camera is
shared, so switching compares the same view. Layers: point colours, velocity arrows (plasma = speed), collision tint.
"""
import base64
import io
import json
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Overlay:
    """Extra points drawn on top of a cloud, e.g. ground truth or the robot gripper. pos (T,M,3); mask (T,M) hides."""
    name: str
    pos: np.ndarray
    color: tuple = (1.0, 0.2, 0.2)
    size: float = 1.5
    mask: np.ndarray = None
    on: bool = True


@dataclass
class Cloud:
    """One switchable view. pos (T,N,3), rgb (N,3) uint8; optional vel (T,N,3) per second, coll (T,N) probability,
    frames: T JPEG bytes shown next to the 3D view (e.g. the decoded RGB)."""
    name: str
    pos: np.ndarray
    rgb: np.ndarray
    vel: np.ndarray = None
    coll: np.ndarray = None
    frames: list = None
    overlays: list = field(default_factory=list)


def opencv_to_zup(p):
    """OpenCV camera axes (x right, y down, z forward) -> z-up viewing axes (x right, y forward, z up)."""
    p = np.asarray(p)
    return np.stack([p[..., 0], p[..., 2], -p[..., 1]], -1)


def moving_center(pos, vel, observed, vmin):
    """Orbit target: the median position, from the last observed frame on, of the points that move faster than vmin
    in the predicted frames (the moving objects); the median of the last observed frame if nothing moves.
    pos, vel (T,N,3); observed = number of observed frames."""
    pos, k = np.asarray(pos, np.float64), max(observed, 1)
    moving = np.linalg.norm(np.asarray(vel, np.float64)[k:], axis=-1).max(0) > vmin if len(pos) > k else None
    if moving is None or not moving.any():
        return np.median(pos[k - 1], 0)
    return np.median(pos[k - 1:, moving].reshape(-1, 3), 0)


def jpeg(img, quality=85):
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(np.asarray(img, np.uint8)).save(b, "JPEG", quality=quality)
    return b.getvalue()


def _b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def _pos(p, lo, hi):
    return _b64(np.round((np.asarray(p, np.float64) - lo) / (hi - lo) * 65535).clip(0, 65535).astype(np.uint16))


def write_viewer(path, title, clouds, observed=None, eye=None, target=None, arrow_every=37, arrow_min=0.5,
                 vmax=None, vunit="m/s", fps=4):
    """clouds: list of Cloud. observed: frames before this index are labelled "input". eye / target: start camera
    (default: behind and above the first cloud). Velocity arrows are drawn for every arrow_every-th point whose speed
    exceeds arrow_min."""
    allp = np.concatenate([c.pos.reshape(-1, 3) for c in clouds] +
                          [o.pos.reshape(-1, 3) for c in clouds for o in c.overlays])
    allp = allp[np.isfinite(allp).all(1)]
    lo, hi = np.percentile(allp, 0.1, 0), np.percentile(allp, 99.9, 0)
    lo, hi = lo - 0.05 * (hi - lo) - 1e-3, hi + 0.05 * (hi - lo) + 1e-3      # positions are stored as uint16 in [lo, hi]
    p0 = clouds[0].pos[0 if observed is None else observed - 1]
    tg = np.median(p0, 0) if target is None else np.asarray(target, float)
    r = float(np.percentile(np.linalg.norm(p0 - tg, axis=1), 90))           # scene size: sets the arrow length
    q = p0[np.random.default_rng(0).choice(len(p0), min(1000, len(p0)), replace=False)]
    nn = [np.sort(np.linalg.norm(q[i:i + 100, None] - p0[None], axis=-1), 1)[:, 1] for i in range(0, len(q), 100)]
    spacing = float(np.median(np.concatenate(nn)))                          # point size = 1.6 x typical neighbour distance
    if eye is None:
        eye = tg + 2.2 * r * np.array([0.0, -0.9, 0.45])
    speeds = [np.linalg.norm(c.vel, axis=-1) for c in clouds if c.vel is not None]
    vmax = vmax or (float(np.percentile(np.concatenate([s.ravel() for s in speeds]), 99)) if speeds else 1.0)
    data = dict(title=title, lo=lo.tolist(), hi=hi.tolist(), unit=r, psize=1.6 * spacing, eye=np.asarray(eye, float).tolist(), target=tg.tolist(),
                observed=observed, vmax=round(vmax, 2), vunit=vunit, amin=arrow_min, fps=fps, clouds=[])
    for c in clouds:
        T, N = c.pos.shape[:2]
        d = dict(name=c.name, T=T, N=N, pos=_pos(c.pos, lo, hi), rgb=_b64(np.asarray(c.rgb, np.uint8)), overlays=[])
        if c.vel is not None:
            idx = np.arange(0, N, arrow_every)
            d.update(aidx=_b64(idx.astype(np.uint32)), avel=_b64(c.vel[:, idx].astype(np.float32)), A=len(idx))
        if c.coll is not None:
            d["coll"] = _b64((np.asarray(c.coll) > 0.5).astype(np.uint8))
        if c.frames:
            d["frames"] = [base64.b64encode(f).decode() for f in c.frames]
        for o in c.overlays:
            m = np.ones(o.pos.shape[:2], bool) if o.mask is None else np.asarray(o.mask, bool)
            d["overlays"].append(dict(name=o.name, M=o.pos.shape[1], pos=_pos(o.pos, lo, hi), mask=_b64(m.astype(np.uint8)),
                                      color=list(o.color), size=o.size, on=o.on))
        data["clouds"].append(d)
    html = TEMPLATE.replace("__TITLE__", title).replace("__DATA__", json.dumps(data, separators=(",", ":")))
    with open(path, "w") as f:
        f.write(html)


TEMPLATE = r"""<!doctype html>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
[hidden] { display: none !important; }
body { margin: 0; background: #f5f6f8; color: #1a1f27; font: 14px/1.5 system-ui, sans-serif; }
.wrap { max-width: 1280px; margin: 0 auto; padding: 16px; }
h1 { font-size: 20px; font-weight: 600; margin: 0 0 12px; }
.main { display: grid; grid-template-columns: minmax(0, 1fr) 320px; gap: 16px; align-items: start; }
@media (max-width: 900px) { .main { grid-template-columns: minmax(0, 1fr); } }
.stage { position: relative; background: #fff; border: 1px solid #dde1e7; border-radius: 10px; overflow: hidden;
  aspect-ratio: 1 / 1; max-width: 820px; touch-action: none; cursor: grab; }
.stage canvas { display: block; width: 100%; height: 100%; }
.hint { position: absolute; left: 10px; bottom: 8px; font-size: 11.5px; color: #5f6b7a; pointer-events: none; }
.panel { background: #fff; border: 1px solid #dde1e7; border-radius: 10px; padding: 14px; display: grid; gap: 12px; }
.lbl { font: 500 11px/1 ui-monospace, monospace; letter-spacing: .08em; text-transform: uppercase; color: #5f6b7a; }
.row { display: grid; gap: 6px; } .seg { display: flex; flex-wrap: wrap; gap: 6px; }
button { min-height: 30px; border: 1px solid #dde1e7; background: #f5f6f8; border-radius: 6px; padding: 3px 10px; font: inherit; cursor: pointer; }
button[aria-pressed="true"] { background: #3b5bdb; border-color: #3b5bdb; color: #fff; }
input[type=range] { width: 100%; } label { display: flex; gap: 6px; align-items: center; }
img.frame { width: 100%; border-radius: 6px; border: 1px solid #dde1e7; }
.bar { height: 10px; width: 140px; border-radius: 3px; }
</style>
<div class="wrap"><h1>__TITLE__</h1><div class="main">
  <div class="stage" id="stage"><div class="hint">drag: orbit · shift / right-drag: pan · wheel: zoom</div></div>
  <div class="panel">
    <div class="row"><span class="lbl">View</span><div class="seg" id="clouds"></div></div>
    <div class="row"><span class="lbl">Colour</span><div class="seg" id="modes"></div></div>
    <div class="row" id="ovrow"><span class="lbl">Layers</span><div id="ovs"></div></div>
    <div class="row"><span class="lbl">Frame <span id="tlbl"></span></span>
      <div class="seg"><button id="play">Play</button></div><input id="t" type="range" min="0" step="1"></div>
    <div class="row"><span class="lbl">Point size</span><input id="ps" type="range" min="0.3" max="3" step="0.05" value="1"></div>
    <div class="row" id="legend"><span class="lbl">Speed</span><div><span>0</span> <canvas class="bar" id="cbar" width="128" height="1"></canvas>
      <span id="vmaxl"></span></div></div>
    <img class="frame" id="img" alt="">
  </div></div></div>
<script id="data" type="application/json">__DATA__</script>
<script src="https://cdn.jsdelivr.net/npm/three@0.149.0/build/three.min.js"></script>
<script>
const D = JSON.parse(document.getElementById("data").textContent), $ = id => document.getElementById(id);
const dec = (s, T) => { const b = atob(s), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return new T(u.buffer); };
const unq = (s, n) => { const q = dec(s, Uint16Array), o = new Float32Array(q.length);
  for (let i = 0; i < q.length; i++) { const k = i % 3; o[i] = D.lo[k] + q[i] / 65535 * (D.hi[k] - D.lo[k]); } return o; };
const STOPS = [[13, 8, 135], [126, 3, 168], [204, 71, 120], [248, 149, 64], [240, 249, 33]];   // plasma
const plasma = s => { const x = Math.max(0, Math.min(1, s / D.vmax)) * 4, i = Math.min(3, Math.floor(x)), w = x - i;
  return STOPS[i].map((a, k) => (a + w * (STOPS[i + 1][k] - a)) / 255); };
const C = D.clouds.map(c => ({ ...c, P: unq(c.pos, c.T * c.N * 3), RGB: dec(c.rgb, Uint8Array),
  AI: c.aidx ? dec(c.aidx, Uint32Array) : null, AV: c.avel ? dec(c.avel, Float32Array) : null, CO: c.coll ? dec(c.coll, Uint8Array) : null,
  OV: c.overlays.map(o => ({ ...o, P: unq(o.pos, c.T * o.M * 3), K: dec(o.mask, Uint8Array) })) }));
const T = C[0].T, st = { c: 0, mode: "rgb", t: D.observed ? D.observed - 1 : 0, ov: {} };
C.forEach(c => c.OV.forEach(o => { if (!(o.name in st.ov)) st.ov[o.name] = o.on; }));

const stage = $("stage"), R = new THREE.WebGLRenderer({ antialias: true }); R.setPixelRatio(Math.min(2, devicePixelRatio || 1));
R.setClearColor(0xffffff); stage.prepend(R.domElement);
const S3 = new THREE.Scene(), cam = new THREE.PerspectiveCamera(45, 1, 0.01, 500); cam.up.set(0, 0, 1);
const mat = () => new THREE.ShaderMaterial({ uniforms: { u: { value: 1 } }, vertexColors: true,
  vertexShader: `attribute float size; uniform float u; varying vec3 vC; void main() { vC = color;
    if (size <= 0.0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 0.0; return; }
    vec4 mv = modelViewMatrix * vec4(position, 1.0); gl_Position = projectionMatrix * mv; gl_PointSize = max(1.5, size * u / -mv.z); }`,
  fragmentShader: `varying vec3 vC; void main() { vec2 c = gl_PointCoord - 0.5; if (dot(c, c) > 0.25) discard; gl_FragColor = vec4(vC, 1.0); }` });
function cloud(n) { const g = new THREE.BufferGeometry();
  for (const [k, d] of [["position", 3], ["color", 3], ["size", 1]]) g.setAttribute(k, new THREE.BufferAttribute(new Float32Array(d * n), d));
  const p = new THREE.Points(g, mat()); p.frustumCulled = false; S3.add(p); return p; }
const NMAX = Math.max(...C.map(c => c.N)), main = cloud(NMAX);
const ovs = {}; C.forEach(c => c.OV.forEach(o => { if (!ovs[o.name] || ovs[o.name].n < o.M) ovs[o.name] = { n: o.M }; }));
for (const k in ovs) { ovs[k].p = cloud(ovs[k].n); ovs[k].p.renderOrder = 3; }
const AMAX = Math.max(1, ...C.map(c => c.A || 0)), sh = new THREE.InstancedMesh(new THREE.CylinderGeometry(1, 1, 1, 8).translate(0, 0.5, 0), new THREE.MeshBasicMaterial(), AMAX),
  hd = new THREE.InstancedMesh(new THREE.ConeGeometry(1, 1, 12).translate(0, 0.5, 0), new THREE.MeshBasicMaterial(), AMAX);
for (const M of [sh, hd]) { M.setColorAt(0, new THREE.Color(1, 1, 1)); M.frustumCulled = false; S3.add(M); }
const Y = new THREE.Vector3(0, 1, 0), mM = new THREE.Matrix4(), qQ = new THREE.Quaternion(), cC = new THREE.Color();

// orbit around the target (spherical coordinates, z up)
const tg = new THREE.Vector3(...D.target), e0 = new THREE.Vector3(...D.eye).sub(tg);
const orb = { r: e0.length(), az: Math.atan2(e0.y, e0.x), el: Math.asin(e0.z / e0.length()) };
function update() {
  const c = C[st.c], t = st.t, N = c.N, g = main.geometry.attributes, w = st.mode === "rgb" ? 0 : 0.55;
  g.position.array.set(c.P.subarray(t * N * 3, (t + 1) * N * 3));
  for (let i = 0; i < NMAX; i++) {
    g.size.array[i] = i < N ? D.psize : 0;
    if (i >= N) continue;
    let r = c.RGB[3 * i] / 255, gg = c.RGB[3 * i + 1] / 255, b = c.RGB[3 * i + 2] / 255;
    if (st.mode === "coll" && c.CO && c.CO[t * N + i]) { r = 1; gg = 0.33; b = 0.2; } else { r = r + w * (1 - r); gg = gg + w * (1 - gg); b = b + w * (1 - b); }
    g.color.array[3 * i] = r; g.color.array[3 * i + 1] = gg; g.color.array[3 * i + 2] = b;
  }
  for (const k in ovs) { const o = c.OV.find(x => x.name === k), a = ovs[k].p.geometry.attributes; a.size.array.fill(0);
    if (o && st.ov[k]) for (let i = 0; i < o.M; i++) { if (!o.K[t * o.M + i]) continue;
      for (let d = 0; d < 3; d++) { a.position.array[3 * i + d] = o.P[(t * o.M + i) * 3 + d]; a.color.array[3 * i + d] = o.color[d]; }
      a.size.array[i] = D.psize * o.size; }
    for (const at of Object.values(a)) at.needsUpdate = true; }
  let n = 0;
  if (st.mode === "vel" && c.AV) { const rad = 0.0025 * orb.r, L = 0.15 * D.unit;
    for (let j = 0; j < c.A; j++) { const o = (t * c.A + j) * 3, v = [c.AV[o], c.AV[o + 1], c.AV[o + 2]], sp = Math.hypot(...v);
      if (sp <= D.amin) continue; const i = c.AI[j], p = new THREE.Vector3(...c.P.subarray((t * N + i) * 3, (t * N + i) * 3 + 3)),
        dir = new THREE.Vector3(v[0] / sp, v[1] / sp, v[2] / sp), hl = Math.min(0.4 * L, 6 * rad);
      qQ.setFromUnitVectors(Y, dir); mM.compose(p, qQ, new THREE.Vector3(rad, L - hl, rad)); sh.setMatrixAt(n, mM);
      mM.compose(p.clone().addScaledVector(dir, L - hl), qQ, new THREE.Vector3(2.4 * rad, hl, 2.4 * rad)); hd.setMatrixAt(n, mM);
      cC.setRGB(...plasma(sp)); sh.setColorAt(n, cC); hd.setColorAt(n, cC); n++; } }
  for (const M of [sh, hd]) { M.count = n; M.instanceMatrix.needsUpdate = true; if (M.instanceColor) M.instanceColor.needsUpdate = true; }
  for (const at of Object.values(g)) at.needsUpdate = true;
  $("tlbl").textContent = `${String(t).padStart(2, "0")} / ${T - 1}` + (D.observed ? (t < D.observed ? " · input" : " · predicted") : "");
  if (c.frames) { $("img").src = "data:image/jpeg;base64," + c.frames[Math.min(t, c.frames.length - 1)]; $("img").hidden = false; } else $("img").hidden = true;
  draw();
}
function draw() {
  const W = stage.clientWidth; R.setSize(W, W, false);
  cam.position.set(tg.x + orb.r * Math.cos(orb.el) * Math.cos(orb.az), tg.y + orb.r * Math.cos(orb.el) * Math.sin(orb.az), tg.z + orb.r * Math.sin(orb.el));
  cam.lookAt(tg); cam.updateMatrixWorld();
  const u = R.domElement.height / (2 * Math.tan(cam.fov * Math.PI / 360)) * +$("ps").value;
  for (const p of [main, ...Object.values(ovs).map(o => o.p)]) p.material.uniforms.u.value = u;
  R.render(S3, cam);
}
// controls
C.forEach((c, i) => { const b = document.createElement("button"); b.textContent = c.name; b.onclick = () => { st.c = i; mark(); update(); }; $("clouds").appendChild(b); });
const MODES = [["rgb", "RGB"]].concat(C.some(c => c.AV) ? [["vel", "Velocity"]] : [], C.some(c => c.CO) ? [["coll", "Collision"]] : []);
MODES.forEach(([k, l]) => { const b = document.createElement("button"); b.textContent = l; b.dataset.k = k; b.onclick = () => { st.mode = k; mark(); update(); }; $("modes").appendChild(b); });
for (const k in st.ov) { const l = document.createElement("label"), x = document.createElement("input"); x.type = "checkbox"; x.checked = st.ov[k];
  x.onchange = () => { st.ov[k] = x.checked; update(); }; l.append(x, k); $("ovs").appendChild(l); }
$("ovrow").hidden = !Object.keys(st.ov).length; $("modes").parentElement.hidden = MODES.length < 2; $("legend").hidden = !C.some(c => c.AV);
const mark = () => { [...$("clouds").children].forEach((b, i) => b.setAttribute("aria-pressed", i === st.c));
  [...$("modes").children].forEach(b => b.setAttribute("aria-pressed", b.dataset.k === st.mode)); };
{ const g = $("cbar").getContext("2d"); for (let i = 0; i < 128; i++) { g.fillStyle = `rgb(${plasma(i / 127 * D.vmax).map(x => Math.round(255 * x))})`; g.fillRect(i, 0, 1, 1); }
  $("vmaxl").textContent = `${D.vmax} ${D.vunit}`; }
$("t").max = T - 1; $("t").value = st.t; $("t").oninput = e => { st.t = +e.target.value; update(); };
let timer = null; $("play").onclick = () => { if (timer) { clearInterval(timer); timer = null; $("play").textContent = "Play"; return; }
  $("play").textContent = "Pause"; timer = setInterval(() => { st.t = (st.t + 1) % T; $("t").value = st.t; update(); }, 1000 / D.fps); };
$("ps").oninput = draw;
let drag = null; stage.oncontextmenu = e => e.preventDefault();
stage.onpointerdown = e => { drag = { x: e.clientX, y: e.clientY, pan: e.shiftKey || e.button === 2 }; stage.setPointerCapture(e.pointerId); };
stage.onpointerup = () => { drag = null; };
stage.onpointermove = e => { if (!drag) return; const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.x = e.clientX; drag.y = e.clientY;
  if (drag.pan) { const k = orb.r / stage.clientWidth, r = new THREE.Vector3().setFromMatrixColumn(cam.matrixWorld, 0), u = new THREE.Vector3().setFromMatrixColumn(cam.matrixWorld, 1);
    tg.addScaledVector(r, -dx * k).addScaledVector(u, dy * k); }
  else { orb.az -= dx * 0.006; orb.el = Math.max(-1.4, Math.min(1.5, orb.el + dy * 0.006)); }
  draw(); };
stage.addEventListener("wheel", e => { e.preventDefault(); orb.r *= Math.pow(1.1, Math.sign(e.deltaY)); update(); }, { passive: false });
addEventListener("resize", draw);
mark(); update();
</script>
"""
