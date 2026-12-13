// Titanic 2090: the ship, the sea and the night, as a film you can watch or step into in VR.
// Everything is built in code from the ship's published dimensions (scene unit = 10 m): no models, textures or images.
import * as THREE from "three";
import { Water } from "three/addons/objects/Water.js";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";
import { VRButton } from "three/addons/webxr/VRButton.js";
import { boat, BOATS, BREAK_AT, carpathia, funnelFall, lights, ROCKETS, shipPose, venting } from "./ship-pose.js";

const L = 26.9, HB = 1.4, DRAFT = 1.05;              // length 269 m, beam 28 m, draught 10.5 m
const deckH = (s) => 1.97 + 0.16 * Math.pow(Math.abs(s - 0.45) / 0.55, 2); // keel to C deck, with sheer
const X = (s) => (s - 0.5) * L;                       // s: 0 = stern, 1 = bow
const BREAK_S = 0.41;                                 // between the 3rd and 4th funnels
const FUNNELS = [0.695, 0.58, 0.465, 0.35];
const rand = (() => { let a = 1912; return () => ((a = Math.imul(a ^ (a >>> 15), 2246822519) ^ (a + 0x6d2b79f5)) >>> 0) / 4294967296; })();

function halfBeam(s) {
  if (s > 0.78) return HB * Math.pow(Math.cos(((s - 0.78) / 0.22) * Math.PI / 2), 0.62);
  if (s < 0.13) return HB * (0.3 + 0.7 * Math.pow(Math.sin((s / 0.13) * Math.PI / 2), 0.55));
  return HB;
}
function section(t, s) {
  const bilge = t < 0.16 ? 0.5 + 0.5 * Math.sin((t / 0.16) * Math.PI / 2) : 1;
  const e = s > 0.78 ? (s - 0.78) / 0.22 : s < 0.13 ? (0.13 - s) / 0.13 : 0;
  const under = t < 0.55 ? 1 - e * 0.88 * (1 - t / 0.55) : 1;
  return Math.max(0.015, bilge * under);
}

/** Hull plating from s0 to s1: sides (with portholes) and the deck on top. */
function hullGeometry(s0, s1) {
  const NS = Math.max(8, Math.round((s1 - s0) * 140)), NH = 16, pos = [], uv = [], idx = [], deckIdx = [];
  const stride = (NH + 1) * 2;
  for (let i = 0; i <= NS; i++) {
    const s = s0 + ((s1 - s0) * i) / NS, D = deckH(s), hb = halfBeam(s);
    for (const side of [1, -1]) for (let j = 0; j <= NH; j++) {
      const t = j / NH;
      pos.push(X(s), t * D - DRAFT, side * hb * section(t, s)); uv.push(side > 0 ? s : 1 - s, t * D / 2.3);
    }
  }
  const v = (i, side, j) => i * stride + (side > 0 ? 0 : NH + 1) + j;
  for (let i = 0; i < NS; i++) {
    for (let j = 0; j < NH; j++) {
      idx.push(v(i, 1, j), v(i + 1, 1, j), v(i, 1, j + 1), v(i + 1, 1, j), v(i + 1, 1, j + 1), v(i, 1, j + 1));
      idx.push(v(i, -1, j), v(i, -1, j + 1), v(i + 1, -1, j), v(i + 1, -1, j), v(i, -1, j + 1), v(i + 1, -1, j + 1));
    }
    idx.push(v(i, 1, 0), v(i, -1, 0), v(i + 1, 1, 0), v(i + 1, 1, 0), v(i, -1, 0), v(i + 1, -1, 0)); // keel
    deckIdx.push(v(i, 1, NH), v(i + 1, 1, NH), v(i, -1, NH), v(i + 1, 1, NH), v(i + 1, -1, NH), v(i, -1, NH));
  }
  for (const i of [0, NS]) for (let j = 0; j < NH; j++) { // end caps (stern transom / break face)
    const a = v(i, 1, j), b = v(i, 1, j + 1), c = v(i, -1, j), d = v(i, -1, j + 1);
    i === 0 ? idx.push(a, c, b, b, c, d) : idx.push(a, b, c, b, d, c);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
  g.setIndex([...idx, ...deckIdx]); g.addGroup(0, idx.length, 0); g.addGroup(idx.length, deckIdx.length, 1);
  g.computeVertexNormals(); return g;
}

/** Hull paint and portholes, drawn on a canvas: red below the waterline, black above, a gilt line, rows of lit portholes. */
function hullTextures() {
  const W = 4096, H = 512, c = document.createElement("canvas"), e = document.createElement("canvas");
  c.width = e.width = W; c.height = e.height = H; const g = c.getContext("2d"), ge = e.getContext("2d");
  const yOf = (metresAboveKeel) => H - (metresAboveKeel / 23) * H;
  g.fillStyle = "#0b0c0e"; g.fillRect(0, 0, W, H);
  g.fillStyle = "#5b1712"; g.fillRect(0, yOf(10.5), W, H);             // antifouling red below the waterline
  g.fillStyle = "#1a1a1a"; g.fillRect(0, yOf(10.9), W, 6);              // boot-topping
  g.fillStyle = "#b08a3c"; g.fillRect(0, yOf(19.4), W, 3);              // gilt band under the shelter deck
  for (let k = 0; k < 2600; k++) { g.fillStyle = `rgba(255,255,255,${rand() * 0.025})`; g.fillRect(rand() * W, rand() * H, 2 + rand() * 30, 1); } // plating sheen
  for (let x = 0; x < W; x += 22) { g.fillStyle = "rgba(255,255,255,.035)"; g.fillRect(x, 0, 1, yOf(10.5)); } // plate seams
  ge.fillStyle = "#000"; ge.fillRect(0, 0, W, H);
  const rows = [[12.2, 0.45], [14.6, 0.62], [17.0, 0.72], [19.0, 0.6]];
  for (const [m, lit] of rows) for (let x = 0; x < W; x += 13 + (m > 18 ? 4 : 0)) {
    const u = x / W; if (u < 0.05 || u > 0.93) continue;
    const y = yOf(m), on = rand() < lit;
    g.fillStyle = on ? "#f5d08a" : "#2a2a26"; g.beginPath(); g.arc(x, y, 2.2, 0, 7); g.fill();
    if (on) { ge.fillStyle = "#ffcf86"; ge.beginPath(); ge.arc(x, y, 2.4, 0, 7); ge.fill(); }
  }
  const map = new THREE.CanvasTexture(c), emissive = new THREE.CanvasTexture(e);
  map.colorSpace = THREE.SRGBColorSpace; emissive.colorSpace = THREE.SRGBColorSpace; map.anisotropy = emissive.anisotropy = 8;
  return { map, emissive };
}

/** White superstructure sides with rows of lit windows. */
function windowTexture(rows, lit, aspect = 8) {
  const W = 1024, H = Math.round(W / aspect), c = document.createElement("canvas"), e = document.createElement("canvas");
  c.width = e.width = W; c.height = e.height = H; const g = c.getContext("2d"), ge = e.getContext("2d");
  g.fillStyle = "#e9e5d9"; g.fillRect(0, 0, W, H); ge.fillStyle = "#000"; ge.fillRect(0, 0, W, H);
  for (let r = 0; r < rows; r++) { const y = ((r + 0.5) / rows) * H;
    g.fillStyle = "#cfc9b8"; g.fillRect(0, y + H / rows * 0.32, W, 1);
    for (let x = 6; x < W - 6; x += 11) { const on = rand() < lit; g.fillStyle = on ? "#f2cf8c" : "#3c3a34"; g.fillRect(x, y - 3, 6, 6); if (on) { ge.fillStyle = "#ffd28a"; ge.fillRect(x, y - 3, 6, 6); } } }
  const map = new THREE.CanvasTexture(c), emissive = new THREE.CanvasTexture(e); map.colorSpace = emissive.colorSpace = THREE.SRGBColorSpace;
  return { map, emissive };
}

/** Tileable ripple normals for a flat-calm sea, made from sums of whole-number sine waves. */
function waterNormals() {
  const N = 256, c = document.createElement("canvas"); c.width = c.height = N; const g = c.getContext("2d"), img = g.createImageData(N, N);
  const waves = Array.from({ length: 14 }, () => [1 + Math.floor(rand() * 9), 1 + Math.floor(rand() * 9), rand() * 6.28, 0.3 + rand()]);
  const h = (x, y) => waves.reduce((s, [a, b, p, amp]) => s + amp * Math.sin(((a * x + b * y) / N) * 6.283 + p) / Math.hypot(a, b), 0);
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const dx = h(x + 1, y) - h(x - 1, y), dy = h(x, y + 1) - h(x, y - 1), n = [-dx * 3, -dy * 3, 1], l = Math.hypot(...n), i = (y * N + x) * 4;
    img.data[i] = (n[0] / l * 0.5 + 0.5) * 255; img.data[i + 1] = (n[1] / l * 0.5 + 0.5) * 255; img.data[i + 2] = (n[2] / l * 0.5 + 0.5) * 255; img.data[i + 3] = 255;
  }
  g.putImageData(img, 0, 0); const t = new THREE.CanvasTexture(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; return t;
}

const glowSprite = (() => { let tex; return (color, size, opacity = 1) => {
  if (!tex) { const c = document.createElement("canvas"); c.width = c.height = 64; const g = c.getContext("2d"), r = g.createRadialGradient(32, 32, 0, 32, 32, 32);
    r.addColorStop(0, "rgba(255,255,255,1)"); r.addColorStop(0.25, "rgba(255,255,255,.5)"); r.addColorStop(1, "rgba(255,255,255,0)"); g.fillStyle = r; g.fillRect(0, 0, 64, 64); tex = new THREE.CanvasTexture(c); }
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, color, transparent: true, opacity, blending: THREE.AdditiveBlending, depthWrite: false })); s.scale.setScalar(size); return s; }; })();

/* ------------------------------------------------------------------ */
export function createShip(canvas, { reduce = false, onVR = () => {} } = {}) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2)); renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 1.15;
  renderer.xr.enabled = true;
  const scene = new THREE.Scene(); scene.background = new THREE.Color(0x01030a); scene.fog = new THREE.FogExp2(0x02050d, 0.0045);
  const camera = new THREE.PerspectiveCamera(42, 1, 0.05, 2000);

  /* sky: a moonless night, clear, thick with stars */
  const starGeo = new THREE.BufferGeometry(), SN = 6000, sp = new Float32Array(SN * 3), sc = new Float32Array(SN * 3);
  for (let i = 0; i < SN; i++) {
    const th = rand() * Math.PI * 2, band = rand() < 0.35, ph = band ? Math.PI / 2 - 0.9 + (rand() - 0.5) * 0.35 + Math.sin(th * 2) * 0.25 : Math.acos(rand() * 0.98), r = 900;
    sp.set([r * Math.sin(ph) * Math.cos(th), r * Math.cos(ph) - 20, r * Math.sin(ph) * Math.sin(th)], i * 3);
    const b = 0.5 + rand() * 0.5, warm = rand(); sc.set([b, b * (0.92 + warm * 0.08), b * (1.05 - warm * 0.15)], i * 3);
  }
  starGeo.setAttribute("position", new THREE.BufferAttribute(sp, 3)); starGeo.setAttribute("color", new THREE.BufferAttribute(sc, 3));
  const dot = (() => { const c = document.createElement("canvas"); c.width = c.height = 16; const g = c.getContext("2d"), r = g.createRadialGradient(8, 8, 0, 8, 8, 8); r.addColorStop(0, "#fff"); r.addColorStop(0.4, "rgba(255,255,255,.6)"); r.addColorStop(1, "rgba(255,255,255,0)"); g.fillStyle = r; g.fillRect(0, 0, 16, 16); return new THREE.CanvasTexture(c); })();
  scene.add(new THREE.Points(starGeo, new THREE.PointsMaterial({ size: 2.2, map: dot, sizeAttenuation: false, vertexColors: true, fog: false, transparent: true, opacity: 0.9, depthWrite: false })));
  scene.add(new THREE.HemisphereLight(0x3a4f78, 0x02040a, 1.1)); // starlight: enough to see her black against the stars once the lights fail
  const starlight = new THREE.DirectionalLight(0x9fb4d8, 0.55); starlight.position.set(-30, 60, 20); scene.add(starlight);

  /* the sea: flat calm, reflecting the stars and the ship's lights */
  const water = new Water(new THREE.PlaneGeometry(4000, 4000), { textureWidth: 1024, textureHeight: 1024, waterNormals: waterNormals(),
    sunDirection: new THREE.Vector3(0.2, -1, 0.1).normalize(), sunColor: 0x000000, waterColor: 0x01060c, distortionScale: 0.35, fog: true, alpha: 1 });
  water.material.fragmentShader = water.material.fragmentShader.replace("vec3( 0.1 ) + reflectionSample * 0.9", "vec3( 0.002 ) + reflectionSample * 0.9"); // no grey floor: a moonless sea is black
  water.rotation.x = -Math.PI / 2; water.material.uniforms.size.value = 6; scene.add(water);

  /* the ship */
  const ship = new THREE.Group(); scene.add(ship);
  const bowPivot = new THREE.Group(), sternPivot = new THREE.Group(); bowPivot.position.x = sternPivot.position.x = X(BREAK_S);
  const bow = new THREE.Group(), stern = new THREE.Group(); bow.position.x = stern.position.x = -X(BREAK_S);
  bowPivot.add(bow); sternPivot.add(stern); ship.add(bowPivot, sternPivot);
  const part = (s) => (s >= BREAK_S ? bow : stern);

  const ht = hullTextures();
  const hullMat = new THREE.MeshStandardMaterial({ map: ht.map, emissiveMap: ht.emissive, emissive: 0xffffff, emissiveIntensity: 1.6, roughness: 0.55, metalness: 0.25 });
  const deckMat = new THREE.MeshStandardMaterial({ color: 0x8a6c49, roughness: 0.85 });
  bow.add(new THREE.Mesh(hullGeometry(BREAK_S, 1), [hullMat, deckMat])); stern.add(new THREE.Mesh(hullGeometry(0, BREAK_S), [hullMat, deckMat]));

  const glowing = [hullMat];
  const white = (rows, lit, aspect) => { const t = windowTexture(rows, lit, aspect); const m = new THREE.MeshStandardMaterial({ map: t.map, emissiveMap: t.emissive, emissive: 0xffffff, emissiveIntensity: 1.5, roughness: 0.6 }); glowing.push(m); return m; };
  const plain = new THREE.MeshStandardMaterial({ color: 0xe6e1d4, roughness: 0.6 });
  const box = (s0, s1, y0, h, w, mat, parent) => {
    const m = new THREE.Mesh(new THREE.BoxGeometry((s1 - s0) * L, h, w), [mat, mat, plain, deckMat, mat, mat]);
    m.position.set(X((s0 + s1) / 2), y0 + h / 2 - DRAFT, 0); (parent ?? part((s0 + s1) / 2)).add(m); return m;
  };
  // A and B decks (white, two rows of windows), split at the break
  const sideMat = white(2, 0.7, 14);
  const D = 2.0, SUP = 0.52, BOATDECK = D + SUP;
  box(0.2, BREAK_S, D, SUP, HB * 1.9, sideMat); box(BREAK_S, 0.795, D, SUP, HB * 1.9, sideMat);
  // forecastle and poop deck rails / houses
  box(0.86, 0.97, deckH(0.92) - 0.02, 0.06, HB * 1.2, plain); box(0.03, 0.13, deckH(0.08) - 0.02, 0.18, HB * 1.3, white(1, 0.5, 10));
  // boat-deck houses, the bridge and wheelhouse
  const houseMat = white(1, 0.55, 10);
  box(0.73, 0.79, BOATDECK, 0.24, HB * 1.1, houseMat); box(0.2, 0.3, BOATDECK, 0.2, HB * 0.9, houseMat); box(0.43, 0.5, BOATDECK, 0.18, HB * 0.7, houseMat);
  box(0.788, 0.798, BOATDECK, 0.22, HB * 2.15, white(1, 0.8, 30));     // bridge with wings
  // four funnels: buff with black tops, raked aft; the fourth was a ventilator
  const buff = new THREE.MeshStandardMaterial({ color: 0xc28a3e, roughness: 0.7 }), black = new THREE.MeshStandardMaterial({ color: 0x0c0c0c, roughness: 0.6 });
  const funnels = FUNNELS.map((s) => {
    const f = new THREE.Group(), body = new THREE.Mesh(new THREE.CylinderGeometry(0.36, 0.38, 1.55, 40), buff), top = new THREE.Mesh(new THREE.CylinderGeometry(0.365, 0.36, 0.4, 40), black);
    body.position.y = 0.775; top.position.y = 1.75; f.add(body, top); f.scale.set(1, 1, 0.78);
    for (let k = 0; k < 3; k++) { const band = new THREE.Mesh(new THREE.TorusGeometry(0.37, 0.012, 6, 40), black); band.rotation.x = Math.PI / 2; band.position.y = 0.3 + k * 0.5; f.add(band); }
    f.position.set(X(s), BOATDECK + 0.05 - DRAFT, 0); f.rotation.z = 0.07; part(s).add(f); return f;
  });
  // masts, crow's nest and the Marconi wireless aerial strung between them
  const mastMat = new THREE.MeshStandardMaterial({ color: 0x8b6a45, roughness: 0.8 });
  const mast = (s, h) => { const m = new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.05, h, 10), mastMat); m.position.set(X(s), deckH(s) - DRAFT + h / 2, 0); m.rotation.z = 0.045; part(s).add(m); return m; };
  const fore = mast(0.86, 5.6), main = mast(0.155, 5.4);
  const nest = new THREE.Mesh(new THREE.CylinderGeometry(0.12, 0.12, 0.14, 12), black); nest.position.set(X(0.86) - 0.05, deckH(0.86) - DRAFT + 2.9, 0); bow.add(nest);
  const wire = (a, b, parent) => { const g = new THREE.BufferGeometry().setFromPoints([a, b]); const l = new THREE.Line(g, new THREE.LineBasicMaterial({ color: 0x2a2a2a })); parent.add(l); return l; };
  const top = (s, h) => new THREE.Vector3(X(s) - 0.12, deckH(s) - DRAFT + h, 0);
  wire(top(0.86, 5.5), new THREE.Vector3(X(BREAK_S), 4.6, 0), bow); wire(new THREE.Vector3(X(BREAK_S), 4.6, 0), top(0.155, 5.3), stern);
  wire(top(0.86, 5.4), new THREE.Vector3(X(0.995), deckH(0.99) - DRAFT, 0), bow); wire(top(0.155, 5.2), new THREE.Vector3(X(0.01), deckH(0.01) - DRAFT, 0), stern);
  // masthead and stern lights, deck lamps
  const lamps = [];
  const lamp = (x, y, z, parent, color = 0xffe2a8, size = 0.5) => { const s = glowSprite(color, size, 0.9); s.position.set(x, y, z); parent.add(s); lamps.push(s); return s; };
  lamp(X(0.86) - 0.1, deckH(0.86) - DRAFT + 3.6, 0, bow, 0xffffff, 0.8); lamp(X(0.02), deckH(0.02) - DRAFT + 0.3, 0, stern, 0xffffff, 0.6);
  lamp(X(0.792), BOATDECK - DRAFT + 0.18, HB * 1.07, bow, 0x3cff6a, 0.5); lamp(X(0.792), BOATDECK - DRAFT + 0.18, -HB * 1.07, bow, 0xff3030, 0.5); // starboard green, port red
  for (let s = 0.22; s < 0.79; s += 0.045) for (const z of [1, -1]) lamp(X(s), BOATDECK - DRAFT + 0.12, z * HB * 0.92, part(s), 0xffd9a0, 0.16);
  const deckGlow = new THREE.PointLight(0xffd39a, 1.2, 10, 2); deckGlow.position.set(0, BOATDECK, 0); ship.add(deckGlow);

  /* lifeboats: eight forward and eight aft, on davits along the boat deck */
  const boatGeo = new THREE.CapsuleGeometry(0.045, 0.26, 4, 10); boatGeo.rotateZ(Math.PI / 2); boatGeo.scale(1, 0.55, 1);
  const boatMat = new THREE.MeshStandardMaterial({ color: 0xece8dc, roughness: 0.6 }), davitMat = new THREE.MeshStandardMaterial({ color: 0x222222 });
  const boatSlots = [];
  for (const [s0, s1] of [[0.66, 0.77], [0.27, 0.38]]) for (const side of [1, -1]) for (let k = 0; k < 4; k++) boatSlots.push({ s: s0 + ((s1 - s0) * (k + 0.5)) / 4, side });
  boatSlots.sort((a, b) => b.s - a.s); // forward boats left first, as on the night
  const boats = boatSlots.map((slot, k) => {
    const g = new THREE.Group(), hull = new THREE.Mesh(boatGeo, boatMat); g.add(hull);
    const lantern = glowSprite(0xffcf86, 0.14, 0); lantern.position.set(0.1, 0.08, 0); g.add(lantern);
    const d = new THREE.Mesh(new THREE.BoxGeometry(0.02, 0.22, 0.02), davitMat); d.position.set(X(slot.s), BOATDECK - DRAFT + 0.11, slot.side * HB * 0.98); part(slot.s).add(d);
    scene.add(g); return { g, lantern, slot, k: boatSlots.length - 1 - k, heading: (rand() - 0.5) * 0.8 };
  }).map((b, i) => ({ ...b, k: i }));

  /* people: small figures in dark coats; on deck by the boats, and seated in the boats once lowered. Nobody is shown in the water. */
  const personGeo = new THREE.CapsuleGeometry(0.018, 0.05, 3, 6); personGeo.translate(0, 0.043, 0);
  const coats = [0x1b1b1f, 0x2b2622, 0x30303a, 0x4a3b30, 0x6b6157, 0x1f2a3a];
  const crowdN = 420, crowd = new THREE.InstancedMesh(personGeo, new THREE.MeshStandardMaterial({ roughness: 0.9 }), crowdN);
  const crowdHome = [];
  for (let i = 0; i < crowdN; i++) {
    const slot = boatSlots[i % boatSlots.length], s = slot.s + (rand() - 0.5) * 0.06, z = slot.side * (HB * (0.45 + rand() * 0.4));
    crowdHome.push({ s, z, boat: i % boatSlots.length, aftS: 0.04 + rand() * 0.3, aftZ: (rand() - 0.5) * HB * 1.6, j: rand() });
    crowd.setColorAt(i, new THREE.Color(coats[i % coats.length]));
  }
  ship.add(crowd);
  const seated = new THREE.InstancedMesh(personGeo, new THREE.MeshStandardMaterial({ roughness: 0.9 }), BOATS * 12);
  for (let i = 0; i < BOATS * 12; i++) seated.setColorAt(i, new THREE.Color(coats[(i * 7) % coats.length]));
  scene.add(seated);

  /* the iceberg, passing down the starboard side at 11:40 pm */
  const bergGeo = new THREE.IcosahedronGeometry(1, 4), bp = bergGeo.attributes.position;
  for (let i = 0; i < bp.count; i++) { const v = new THREE.Vector3().fromBufferAttribute(bp, i); const n = 0.75 + 0.35 * Math.sin(v.x * 3.1 + v.y * 2.3) * Math.cos(v.z * 2.7) + rand() * 0.12; v.multiplyScalar(n); v.y *= v.y > 0 ? 1.4 : 1; bp.setXYZ(i, v.x, v.y, v.z); }
  bergGeo.computeVertexNormals();
  const berg = new THREE.Mesh(bergGeo, new THREE.MeshStandardMaterial({ color: 0xaebccb, roughness: 0.95, emissive: 0x101a26, flatShading: true })); berg.scale.set(2.2, 2.2, 1.8); scene.add(berg);

  /* steam, distress rockets, the Carpathia */
  const steam = [];
  for (let i = 0; i < 90; i++) { const s = glowSprite(0xd8dde6, 1, 0); s.userData = { f: i % 3, t: rand() }; scene.add(s); steam.push(s); }
  const rockets = ROCKETS.map(() => { const s = glowSprite(0xffffff, 0.6, 0), stars = Array.from({ length: 14 }, () => glowSprite(0xffffff, 0.45, 0)); scene.add(s, ...stars); return { s, stars, fired: -1 }; });
  // RMS Carpathia: a smaller Cunard liner (159 m) with one funnel, coming up from the south-east with every light burning
  const carp = new THREE.Group();
  const cHull = new THREE.Mesh(new THREE.BoxGeometry(15.9, 1.2, 1.8), new THREE.MeshStandardMaterial({ color: 0x0b0c0e, roughness: 0.6 })); cHull.position.y = 0.3; carp.add(cHull);
  const cHouse = new THREE.Mesh(new THREE.BoxGeometry(6, 0.6, 1.4), new THREE.MeshStandardMaterial({ color: 0xd9d4c6, roughness: 0.7 })); cHouse.position.set(0.5, 1.2, 0); carp.add(cHouse);
  const cFunnel = new THREE.Mesh(new THREE.CylinderGeometry(0.4, 0.42, 2.2, 20), new THREE.MeshStandardMaterial({ color: 0xa8461e })); cFunnel.position.set(0.8, 2.6, 0); carp.add(cFunnel);
  for (let i = 0; i < 26; i++) { const s = glowSprite(0xffd9a0, 0.22, 0.95); s.position.set(-7 + i * 0.55, 0.55 + (i % 2) * 0.28, 0.92); carp.add(s); }
  const cMast = glowSprite(0xffffff, 0.6, 1); cMast.position.set(5.5, 4.5, 0); carp.add(cMast);
  scene.add(carp);

  /* post-processing glow (skipped in VR, where it isn't supported) */
  const composer = new EffectComposer(renderer); composer.addPass(new RenderPass(scene, camera));
  const bloom = new UnrealBloomPass(new THREE.Vector2(512, 512), 0.5, 0.35, 0.7); composer.addPass(bloom); composer.addPass(new OutputPass());

  /* camera: a scripted film, or free orbit */
  const cam = { mode: "film", yaw: 0.9, pitch: 0.12, dist: 38, target: new THREE.Vector3(0, 1.2, 0) };
  const SHOTS = [ // [minute, position, look-at]
    [0, [26, 3.2, 14], [8, 1.5, 3]], [9, [30, 9, 30], [0, 1.6, 0]], [40, [-14, 14, 26], [0, 1.6, 0]],
    [70, [6, 3.1, 4.3], [-3, 3.5, 0]], [100, [-9, 2.6, 6.5], [4, 2.8, 0]], [128, [22, 1.1, 22], [0, 1.8, 0]],
    [150, [19, 1.0, 17], [0, 1.0, 0]], [157.4, [17, 1.0, 15], [-2, 1.6, 0]], [159.5, [18, 1.0, 16], [-5, 3.2, 0]], [162, [20, 1.1, 18], [-4, 0.6, 0]],
    [200, [14, 1.0, 26], [0, 0.4, 0]], [226, [-30, 1.2, 30], [-80, 1, -30]], [270, [-40, 1.4, 24], [-70, 1.2, -12]],
  ];
  const shotAt = (m) => {
    let i = SHOTS.findIndex((s) => s[0] > m); if (i < 0) i = SHOTS.length; if (i === 0) i = 1;
    const a = SHOTS[i - 1], b = SHOTS[Math.min(i, SHOTS.length - 1)], t = a === b ? 0 : (m - a[0]) / (b[0] - a[0]), e = t * t * (3 - 2 * t);
    return [a[1].map((v, k) => v + (b[1][k] - v) * e), a[2].map((v, k) => v + (b[2][k] - v) * e)];
  };
  /* touch and mouse: drag to look around, pinch / wheel / +- to zoom, two fingers to move, double-tap to zoom to a spot */
  let idle = 0, lastLook = new THREE.Vector3(0, 1.2, 0), lastTap = 0;
  const MIN_D = 0.8, MAX_D = 120, goal = new THREE.Vector3(0, 1.2, 0), pts = new Map();
  let pinch = null;
  const free = () => { if (cam.mode === "film") setMode("free"); idle = 0; };
  function zoom(f) { free(); cam.dist = Math.min(MAX_D, Math.max(MIN_D, cam.dist * f)); }
  function pan(dx, dy) { // move the point we orbit around, in screen directions
    const right = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 0), up = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 1);
    const k = cam.dist * 0.0016; goal.addScaledVector(right, -dx * k).addScaledVector(up, dy * k); goal.y = Math.max(-1, Math.min(12, goal.y));
  }
  const ray = new THREE.Raycaster();
  function focusAt(x, y) {
    const r = canvas.getBoundingClientRect(); ray.setFromCamera(new THREE.Vector2(((x - r.left) / r.width) * 2 - 1, -((y - r.top) / r.height) * 2 + 1), camera);
    const hit = ray.intersectObject(ship, true)[0];
    free(); if (hit) { goal.copy(hit.point); cam.dist = Math.max(MIN_D, Math.min(cam.dist * 0.4, hit.distance * 0.5)); } else zoom(0.6);
  }
  canvas.addEventListener("pointerdown", (e) => {
    canvas.setPointerCapture(e.pointerId); pts.set(e.pointerId, [e.clientX, e.clientY]);
    if (pts.size === 2) { const [a, b] = [...pts.values()]; pinch = { d: Math.hypot(a[0] - b[0], a[1] - b[1]), mid: [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2] }; }
    if (pts.size === 1) { const now = performance.now(); if (now - lastTap < 320) focusAt(e.clientX, e.clientY); lastTap = now; }
  });
  canvas.addEventListener("pointermove", (e) => {
    const prev = pts.get(e.pointerId); if (!prev) return; pts.set(e.pointerId, [e.clientX, e.clientY]);
    if (pts.size >= 2 && pinch) {
      const [a, b] = [...pts.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]), mid = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
      free(); cam.dist = Math.min(MAX_D, Math.max(MIN_D, cam.dist * (pinch.d / Math.max(d, 1)))); pan(mid[0] - pinch.mid[0], mid[1] - pinch.mid[1]); pinch = { d, mid };
    } else if (pts.size === 1) {
      const dx = e.clientX - prev[0], dy = e.clientY - prev[1]; if (Math.abs(dx) + Math.abs(dy) < 1) return; free();
      if (e.shiftKey || e.buttons === 2) pan(dx, dy);
      else { cam.yaw -= dx * 0.005; cam.pitch = Math.min(1.35, Math.max(0.01, cam.pitch + dy * 0.004)); }
    }
  });
  const up = (e) => { pts.delete(e.pointerId); if (pts.size < 2) pinch = null; };
  canvas.addEventListener("pointerup", up); canvas.addEventListener("pointercancel", up);
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  canvas.addEventListener("wheel", (e) => { e.preventDefault(); zoom(1 + Math.max(-0.5, Math.min(0.5, e.deltaY * 0.0015))); }, { passive: false });
  canvas.addEventListener("dblclick", (e) => { if (e.pointerType !== "touch") focusAt(e.clientX, e.clientY); });
  let onMode = () => {};
  function setMode(m) {
    if (m === "free" && cam.mode === "film") { cam.target.copy(lastLook); goal.copy(lastLook); const p = camera.position.clone().sub(cam.target); cam.dist = p.length(); cam.yaw = Math.atan2(p.x, p.z); cam.pitch = Math.asin(p.y / cam.dist); }
    cam.mode = m; onMode(m);
  }

  /* VR: you sit in lifeboat No. 7, the first away, low on the water */
  const rig = new THREE.Group(); scene.add(rig);
  const vrButton = VRButton.createButton(renderer); vrButton.id = "vr-button";
  renderer.xr.addEventListener("sessionstart", () => { rig.add(camera); onVR(true); });
  renderer.xr.addEventListener("sessionend", () => { scene.add(camera); rig.position.set(0, 0, 0); onVR(false); });

  const resize = () => { const w = canvas.clientWidth, h = canvas.clientHeight; renderer.setSize(w, h, false); composer.setSize(w, h); camera.aspect = w / h; camera.fov = w < h ? 50 : 40; camera.updateProjectionMatrix(); };
  addEventListener("resize", resize); resize();

  /* apply the night at minute m */
  let m = 0, lastM = 0;
  const tmpM = new THREE.Matrix4(), q = new THREE.Quaternion(), v3 = new THREE.Vector3(), one = new THREE.Vector3(1, 1, 1), zero = new THREE.Vector3(0, 0, 0);
  function pose(dtReal, t) {
    const p = shipPose(m), lit = lights(m);
    ship.rotation.z = p.trim; ship.position.y = -p.sink;
    bowPivot.rotation.z = p.bowTilt; bowPivot.position.y = -p.bowDrop;
    sternPivot.rotation.z = p.sternTilt; sternPivot.position.y = -p.sternDrop;
    ship.updateMatrixWorld(true);
    const f = funnelFall(m); funnels[0].rotation.z = 0.07 - f * 1.45; funnels[0].position.y = BOATDECK + 0.05 - DRAFT - f * 0.9; funnels[0].visible = f < 0.999;
    glowing.forEach((g) => (g.emissiveIntensity = (g === hullMat ? 1.6 : 1.5) * lit));
    lamps.forEach((l) => (l.material.opacity = 0.9 * lit)); deckGlow.intensity = 1.2 * lit;
    ship.visible = !p.sunk || p.sternDrop < 13.9;

    // people on deck: gathered by their boat, thinning as boats leave, drifting aft late in the night; unseen once the lights fail
    for (let i = 0; i < crowdN; i++) {
      const c = crowdHome[i], b = boat(c.boat, m), aboard = b.lowered > 0.05 && c.j < 0.55; // just over half of each group gets into its boat
      const aft = Math.min(1, Math.max(0, (m - 135) / 18)) * (c.j > 0.55 ? 1 : 0);
      const s = c.s + (c.aftS - c.s) * aft, z = c.z + (c.aftZ - c.z) * aft, show = m > 3 && !aboard && lit > 0.2;
      v3.set(X(s), deckH(s) + SUP - DRAFT + 0.02, z);
      if (s < BREAK_S) v3.x -= 0; // stays on its part of the ship (both parts share coordinates before the break)
      tmpM.compose(v3, q.identity(), show ? one : zero); crowd.setMatrixAt(i, tmpM);
    }
    crowd.instanceMatrix.needsUpdate = true;

    // lifeboats: lowered down the side, then rowed away
    const world = new THREE.Vector3();
    boats.forEach((b, i) => {
      const st = boat(i, m), slot = b.slot;
      if (st.onDavits) { part(slot.s).updateMatrixWorld(); world.set(X(slot.s), BOATDECK - DRAFT + 0.12, slot.side * HB * 0.98); part(slot.s).localToWorld(world); b.g.position.copy(world); b.g.rotation.set(0, 0, p.trim); }
      else {
        const x0 = X(slot.s) * Math.cos(shipPose(st.launch).trim), z0 = slot.side * (HB + 0.25), y = (1 - st.lowered) * (BOATDECK - DRAFT) + st.lowered * 0.03;
        b.g.position.set(x0 + Math.sin(b.heading) * st.away * slot.side, y, z0 + slot.side * st.away * Math.cos(b.heading));
        b.g.rotation.set(0, b.heading * slot.side + Math.sin(t * 0.6 + i) * 0.02, Math.sin(t * 0.9 + i) * 0.015);
      }
      b.lantern.material.opacity = st.onDavits ? 0 : 0.9;
      for (let k = 0; k < 12; k++) {
        const show = !st.onDavits && k < 7 + (i % 6), idx = i * 12 + k;
        v3.set(-0.13 + (k % 6) * 0.05, 0.0, (k < 6 ? -0.02 : 0.02)); v3.applyEuler(b.g.rotation).add(b.g.position);
        tmpM.compose(v3, q.identity(), show ? new THREE.Vector3(1, 0.7, 1) : zero); seated.setMatrixAt(idx, tmpM);
      }
    });
    seated.instanceMatrix.needsUpdate = true;

    // the iceberg slides past the starboard side, then is left behind in the dark
    berg.position.set(14 - m * 3.2, 0.2, 3.6 + Math.max(0, m - 2) * 0.3); berg.visible = m < 30; berg.rotation.y = 0.4;

    // steam roaring from funnels 1–3 after the engines stopped
    const vent = venting(m);
    steam.forEach((s) => { const d = s.userData; d.t = (d.t + dtReal * 0.35) % 1; const f = funnels[d.f];
      f.updateMatrixWorld(); v3.set(0, 2, 0); f.localToWorld(v3); s.position.set(v3.x + d.t * 0.8, v3.y + d.t * 2.5, v3.z + Math.sin(d.t * 9 + d.f) * 0.2);
      s.scale.setScalar(0.4 + d.t * 1.6); s.material.opacity = vent * (1 - d.t) * 0.22 * (f.visible ? 1 : 0); });

    // distress rockets, fired from the bridge
    rockets.forEach((r, i) => {
      if (lastM < ROCKETS[i] && m >= ROCKETS[i] && m - lastM < 2) r.fired = t;
      const age = r.fired < 0 ? 99 : t - r.fired;
      const origin = new THREE.Vector3(X(0.79), BOATDECK - DRAFT + 0.3, HB); bow.localToWorld(origin);
      r.s.material.opacity = age < 1.2 ? 1 : 0; r.s.position.copy(origin).add(new THREE.Vector3(0, age * 9, 0));
      r.stars.forEach((s, k) => { const a = (k / r.stars.length) * Math.PI * 2, burst = age - 1.2; s.material.opacity = burst > 0 && burst < 2.5 ? 1 - burst / 2.5 : 0;
        s.position.copy(origin).add(new THREE.Vector3(Math.cos(a) * burst * 1.8, 10.8 + Math.sin(a) * burst * 1.4 - burst * burst * 0.6, Math.sin(a * 1.7) * burst * 0.8)); });
    });
    const c = carpathia(m); carp.visible = c.visible; carp.position.set(-150 + c.near * 70, 0, -80 + c.near * 45); carp.rotation.y = -0.45;

    // VR seat: lifeboat No. 7
    if (renderer.xr.isPresenting) { const b = boats[0]; rig.position.set(b.g.position.x, b.g.position.y + 0.02, b.g.position.z); rig.rotation.y = -Math.PI / 2 * b.slot.side; rig.scale.setScalar(0.1); }
    lastM = m;
  }

  const clock = new THREE.Clock(); let running = true, tickFn = () => {};
  document.addEventListener("visibilitychange", () => { running = !document.hidden; clock.getDelta(); });
  renderer.setAnimationLoop(() => {
    if (!running) return;
    const dt = Math.min(clock.getDelta(), 0.05), t = clock.elapsedTime; idle += dt;
    tickFn(dt);
    water.material.uniforms.time.value = t * 0.25;
    pose(dt, t);
    if (!renderer.xr.isPresenting) {
      if (cam.mode === "film") { const [p, l] = shotAt(m); lastLook.set(...l); camera.position.set(...p); camera.position.y += Math.sin(t * 0.4) * 0.05; camera.lookAt(...l); }
      else { cam.target.lerp(goal, 0.15); camera.position.set(cam.target.x + cam.dist * Math.cos(cam.pitch) * Math.sin(cam.yaw), cam.target.y + cam.dist * Math.sin(cam.pitch), cam.target.z + cam.dist * Math.cos(cam.pitch) * Math.cos(cam.yaw)); camera.lookAt(cam.target); if (!reduce && idle > 12) cam.yaw += dt * 0.015; }
      composer.render();
    } else renderer.render(scene, camera);
  });

  return {
    setMinute(x) { m = x; },
    onTick(fn) { tickFn = fn; },
    setMode, onMode(fn) { onMode = fn; }, zoom, resetView() { goal.set(0, 1.2, 0); cam.dist = 30; cam.pitch = 0.15; }, get mode() { return cam.mode; },
    vrButton,
  };
}
