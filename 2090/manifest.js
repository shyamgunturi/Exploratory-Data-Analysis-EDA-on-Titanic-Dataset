// Titanic 2090: every passenger as a light, grouped in 3D and replayed through the night (the fourth dimension).
// The model is the same tested browser model as the classic page (web/model.js).
import { baselineContributions, explain, predict } from "../web/model.js";
import { boardingTimes, clock, displayName, END, eventAt, groupBy, layout, LENSES, NIGHT, similar, stateAt } from "./manifest-logic.js";
import { BREAK_AT } from "./ship-pose.js";

const THREE_URL = "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js";
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
const CLASS = ["", "1st", "2nd", "3rd"];

const [model, people] = await Promise.all([fetch("../web/model.json").then((r) => r.json()), fetch("../web/passengers.json").then((r) => r.json())]);
const boarding = boardingTimes(people), baseline = baselineContributions(model, people.map(toInput));
let lens = "class", minute = 0, playing = false, sea = null, ship = null, sound = null, view = "film", focusId = null;

function toInput(r) { return { Pclass: r.pclass, Sex: r.sex, Title: r.title, Embarked: r.embarked, Age: r.age, Fare: r.fare, SibSp: r.sibsp, Parch: r.parch, Cabin: r.cabin }; }

/* ---------- lens panel ---------- */
$("lens").innerHTML = Object.entries(LENSES).map(([k, v]) => `<button data-lens="${k}" aria-pressed="${k === lens}">${v.label}</button>`).join("");
$("lens").addEventListener("click", (e) => { const b = e.target.closest("[data-lens]"); if (b) setLens(b.dataset.lens); });
function setLens(l) {
  lens = l; document.querySelectorAll("[data-lens]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.lens === l)));
  $("groups").innerHTML = groupBy(people, l).map((g) => `<div class="g"><span>${g.label}</span><em>${Math.round(g.rate * 100)}%</em><div class="b"><i style="width:${g.rate * 100}%"></i></div></div>`).join("");
  sea?.setLayout(layout(people, l)); placeProfile();
}

/* ---------- the night ---------- */
$("time").max = END;
$("marks").innerHTML = NIGHT.map((e, i) => `<span data-m="${e.m}" class="${[[0, 6, 9].includes(i) ? "key" : "", ["first", "tickonly", "", "before", "tickonly", "tickonly", "after", "tickonly", "tickonly", "last"][i]].join(" ")}" title="${e.time} · ${e.text}" style="left:${(e.m / END) * 100}%">${e.time}</span>`).join("");
$("marks").addEventListener("click", (e) => { const s = e.target.closest("[data-m]"); if (s) { minute = Number(s.dataset.m); setPlaying(false); tick(); } });
$("time").addEventListener("input", (e) => { minute = Number(e.target.value); setPlaying(false); tick(); });
$("play").addEventListener("click", () => { if (!playing && minute >= END) minute = 0; setPlaying(!playing); });
// the film's pace (minutes of the night per second): unhurried at the start, slow through the break, then quiet until the Carpathia
const RATE = [[60, 4], [145, 3], [155, 0.8], [163, 0.2], [225, 6], [END, 2]];
const rate = (m) => RATE.find(([until]) => m < until)?.[1] ?? 2;
function setPlaying(p) { playing = p; $("play").textContent = p ? "❚❚" : "▶"; $("play").setAttribute("aria-label", p ? "Pause" : "Play the night"); }
setPlaying(playing);
let lastShown = -1;
function tick() {
  $("time").value = minute; sea?.setMinute(minute); ship?.setMinute(minute); sound?.update(minute);
  const m = Math.floor(minute); if (m === lastShown) return; lastShown = m;
  $("clock").textContent = clock(m); $("event").textContent = eventAt(m).text;
  let boats = 0, lost = 0;
  for (const p of people) { const s = stateAt(p, m, boarding); if (s.lifted >= 1) boats++; if (s.lost >= 1) lost++; }
  $("c-boats").textContent = boats; $("c-lost").textContent = lost; $("c-board").textContent = people.length - boats - lost;
}

/* ---------- the model ---------- */
const form = $("profile");
function readProfile() {
  const d = new FormData(form), fam = Number(d.get("Fam")), age = Number(d.get("Age")), sex = d.get("Sex");
  return { Pclass: Number(d.get("Pclass")), Sex: sex, Age: age, SibSp: Math.min(fam, 1), Parch: Math.max(0, fam - 1), Fare: Number(d.get("Fare")), Embarked: d.get("Embarked"),
    Title: sex === "male" ? (age < 13 ? "Master" : "Mr") : age < 18 ? "Miss" : "Mrs", Cabin: null };
}
let profile = null;
function renderModel() {
  profile = readProfile();
  $("o-age").textContent = profile.Age; $("o-fam").textContent = profile.SibSp + profile.Parch; $("o-fare").textContent = `£${profile.Fare}`;
  const { probability, parts } = predict(model, profile);
  $("prob").textContent = `${Math.round(probability * 100)}%`;
  $("ring").style.strokeDashoffset = 314.16 * (1 - probability);
  const f = explain(parts, baseline), max = Math.max(1.2, ...f.map((x) => Math.abs(x.contribution)));
  $("factors").innerHTML = f.map((x) => `<div class="f"><span>${x.label}</span><div class="t"><i class="${x.contribution >= 0 ? "pos" : "neg"}" style="width:${(Math.abs(x.contribution) / max) * 50}%"></i></div><em>${x.contribution >= 0 ? "+" : "−"}${Math.abs(x.contribution).toFixed(2)}</em></div>`).join("");
  const near = similar(people, profile, 5);
  $("similar").innerHTML = near.map((p) => `<li><button data-id="${p.id}"><i class="${p.survived ? "s" : "d"}"></i><b>${esc(displayName(p.name))}</b><small>${CLASS[p.pclass]} class · ${p.age ?? "age unknown"} · ${p.survived ? "survived" : "did not survive"}</small></button></li>`).join("");
  placeProfile(near);
}
let nearIds = [];
function placeProfile(near) { if (near) nearIds = near.slice(0, 3).map((p) => p.id); sea?.setProfile(nearIds); }
form.addEventListener("input", renderModel);
$("similar").addEventListener("click", (e) => { const b = e.target.closest("[data-id]"); if (b) { focusId = Number(b.dataset.id); sea?.focus(focusId); } });

/* ---------- 3D ---------- */
async function createSea(canvas) {
  const THREE = await import(/* @vite-ignore */ THREE_URL);
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true }); renderer.setPixelRatio(Math.min(devicePixelRatio, 2)); renderer.setClearColor(0x03060d, 1);
  const scene = new THREE.Scene(); scene.fog = new THREE.FogExp2(0x03060d, 0.04);
  const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 200);

  // the sea: a dark plane with slow moving glints
  const water = new THREE.Mesh(new THREE.PlaneGeometry(120, 120, 1, 1), new THREE.ShaderMaterial({
    uniforms: { t: { value: 0 } }, transparent: true, depthWrite: false,
    vertexShader: "varying vec2 u; void main(){ u=position.xy; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.); }",
    fragmentShader: `uniform float t; varying vec2 u;
      float n(vec2 p){ return sin(p.x*1.7+t*.4)*sin(p.y*2.3-t*.3)+sin(p.x*.6-p.y*.9+t*.2); }
      void main(){ float g=smoothstep(1.55,1.95,n(u*.9)); float d=length(u)/40.; vec3 c=vec3(.02,.06,.1)+vec3(.55,.62,.75)*g*.22;
        gl_FragColor=vec4(c,(1.-smoothstep(.3,1.,d))*.95); }`,
  }));
  water.rotation.x = -Math.PI / 2; water.position.y = -3.2; scene.add(water);
  // stars, as they were that moonless night
  const sg = new THREE.BufferGeometry(), sp = new Float32Array(1800 * 3);
  for (let i = 0; i < 1800; i++) { const th = Math.random() * Math.PI * 2, ph = Math.random() * Math.PI * 0.45, r = 70; sp.set([r * Math.sin(ph) * Math.cos(th), r * Math.cos(ph) - 6, r * Math.sin(ph) * Math.sin(th)], i * 3); }
  sg.setAttribute("position", new THREE.BufferAttribute(sp, 3));
  scene.add(new THREE.Points(sg, new THREE.PointsMaterial({ size: 0.12, color: 0xc9d6ee, transparent: true, opacity: 0.7, fog: false })));

  // passengers (+1 for the profile)
  const N = people.length + 1, pos = new Float32Array(N * 3), col = new Float32Array(N * 3), alpha = new Float32Array(N), size = new Float32Array(N);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(pos, 3)); geo.setAttribute("color", new THREE.BufferAttribute(col, 3));
  geo.setAttribute("alpha", new THREE.BufferAttribute(alpha, 1)); geo.setAttribute("size", new THREE.BufferAttribute(size, 1));
  const lights = new THREE.Points(geo, new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, uniforms: { px: { value: renderer.getPixelRatio() } },
    vertexShader: "attribute float alpha; attribute float size; varying float a; varying vec3 c; uniform float px; void main(){ a=alpha; c=color; vec4 mv=modelViewMatrix*vec4(position,1.); gl_PointSize=size*px*(70./-mv.z); gl_Position=projectionMatrix*mv; }",
    fragmentShader: "varying float a; varying vec3 c; void main(){ float d=length(gl_PointCoord-.5); float g=smoothstep(.5,0.,d); gl_FragColor=vec4(c*(g*1.2+smoothstep(.12,0.,d)),g*a); }",
    vertexColors: true,
  }));
  scene.add(lights);

  const WARM = [1, 0.85, 0.6], COLD = [0.44, 0.56, 0.72], ON_BOARD = [0.95, 0.9, 0.8], YOU = [1, 0.62, 0.25];
  let target = layout(people, lens).pos, cur = new Map([...target].map(([k, v]) => [k, [...v]])), m = minute, you = null, youCur = null, focus = null;
  const index = new Map(people.map((p, i) => [p.id, i]));

  // camera
  let yaw = -0.18, pitch = 0.2, dist = 12, distT = 12, drag = null, moved = 0, vy = 0, idle = 0;
  let dotScale = 1;
  const resize = () => { const w = canvas.clientWidth, h = canvas.clientHeight; renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); distT = w < 820 ? 17 : 12; dotScale = w < 820 ? 0.55 : 1; };
  addEventListener("resize", resize); resize(); dist = distT;
  const ray = new THREE.Raycaster(); ray.params.Points.threshold = 0.09; const ptr = new THREE.Vector2(9, 9); let hover = -1;
  canvas.addEventListener("pointerdown", (e) => { drag = [e.clientX, e.clientY]; moved = 0; canvas.setPointerCapture(e.pointerId); canvas.classList.add("grab"); idle = 0; });
  canvas.addEventListener("pointermove", (e) => {
    const r = canvas.getBoundingClientRect(); ptr.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    $("tip").style.left = e.clientX + "px"; $("tip").style.top = e.clientY + "px";
    if (!drag) return; const dx = e.clientX - drag[0], dy = e.clientY - drag[1]; drag = [e.clientX, e.clientY]; moved += Math.abs(dx) + Math.abs(dy);
    vy = dx * 0.004; yaw = Math.max(-1.2, Math.min(1.2, yaw + vy)); pitch = Math.max(-0.1, Math.min(0.9, pitch + dy * 0.003)); idle = 0;
  });
  const up = () => { if (!drag) return; drag = null; canvas.classList.remove("grab"); };
  canvas.addEventListener("pointerup", up); canvas.addEventListener("pointercancel", up); canvas.addEventListener("pointerleave", () => ptr.set(9, 9));
  canvas.addEventListener("wheel", (e) => { e.preventDefault(); distT = Math.max(5, Math.min(26, distT * (1 + e.deltaY * 0.001))); }, { passive: false });

  let labels = []; const labelEls = [];
  const setLabels = (ls) => {
    labels = ls; $("labels").innerHTML = ls.map((l) => `<div class="glabel"><b>${esc(l.text)}</b><span>${esc(l.sub)}</span></div>`).join("") + '<div class="glabel you"><b>Profile</b><span>the model\'s view of you</span></div>';
    labelEls.length = 0; labelEls.push(...$("labels").children);
  };
  setLabels(layout(people, lens).labels);

  const clockT = new THREE.Clock(), v = new THREE.Vector3(); let running = true;
  document.addEventListener("visibilitychange", () => { running = !document.hidden; clockT.getDelta(); });
  (function frame() {
    requestAnimationFrame(frame); if (!running) return;
    const dt = Math.min(clockT.getDelta(), 0.05), t = clockT.elapsedTime; idle += dt;
    water.material.uniforms.t.value = t;
    if (!drag) { vy *= 0.92; if (!reduce && idle > 5) yaw = Math.sin(t * 0.05) * 0.35; }
    dist += (distT - dist) * 0.06;
    camera.position.set(dist * Math.cos(pitch) * Math.sin(yaw), dist * Math.sin(pitch) + 0.6, dist * Math.cos(pitch) * Math.cos(yaw)); camera.lookAt(0, 0.3, 0);

    const ease = reduce ? 1 : 0.07;
    people.forEach((p, i) => {
      const s = stateAt(p, m, boarding), tg = target.get(p.id), c = cur.get(p.id);
      // rescued lights lift forward out of their group; lost lights settle and dim
      const want = [tg[0], tg[1] + s.lifted * 0.55 - s.lost * 0.2, tg[2] + s.lifted * 1.1];
      for (let k = 0; k < 3; k++) c[k] += (want[k] - c[k]) * ease;
      pos.set(c, i * 3);
      const base = s.lifted > 0 ? WARM.map((w, k) => ON_BOARD[k] + (w - ON_BOARD[k]) * s.lifted) : ON_BOARD.map((w, k) => w + (COLD[k] - w) * s.lost);
      const hot = p.id === focus || i === hover;
      col.set(hot ? YOU : base, i * 3);
      alpha[i] = hot ? 1 : 0.62 - s.lost * 0.48 + Math.sin(t * 1.5 + p.id) * 0.04;
      size[i] = (hot ? 7 : 2.6 + s.lifted * 0.5) * dotScale;
    });
    // profile light
    const yi = N - 1;
    if (you) { youCur = youCur ?? [...you]; for (let k = 0; k < 3; k++) youCur[k] += (you[k] - youCur[k]) * ease; pos.set(youCur, yi * 3); col.set(YOU, yi * 3); alpha[yi] = 0.8 + Math.sin(t * 3) * 0.2; size[yi] = 9; }
    else alpha[yi] = 0;
    for (const a of ["position", "color", "alpha", "size"]) geo.attributes[a].needsUpdate = true;

    // labels follow the groups
    const r = canvas.getBoundingClientRect();
    labels.forEach((l, k) => { v.set(l.x, l.y - 0.1, 0).project(camera); labelEls[k].style.left = r.left + (v.x + 1) / 2 * r.width + "px"; labelEls[k].style.top = r.top + (1 - v.y) / 2 * r.height + "px"; });
    const ye = labelEls[labels.length];
    if (ye) { if (youCur) { v.set(youCur[0], youCur[1] + 0.25, youCur[2]).project(camera); ye.style.left = r.left + (v.x + 1) / 2 * r.width + "px"; ye.style.top = r.top + (1 - v.y) / 2 * r.height + "px"; ye.style.opacity = 1; } else ye.style.opacity = 0; }

    // hover
    ray.setFromCamera(ptr, camera); const hit = ray.intersectObject(lights).find((h) => h.index < N - 1 && alpha[h.index] > 0.1);
    const h = hit ? hit.index : -1;
    if (h !== hover) {
      hover = h; $("tip").hidden = h < 0;
      if (h >= 0) { const p = people[h], s = stateAt(p, m, boarding);
        $("tip").innerHTML = `<b>${esc(displayName(p.name))}</b><small>${CLASS[p.pclass]} class · ${p.age ?? "age not recorded"} · from ${({ S: "Southampton", C: "Cherbourg", Q: "Queenstown" })[p.embarked] ?? "unknown port"}</small><br>${m < 145 && s.lifted < 1 && s.lost < 1 ? "On board" : p.survived ? "<em>Survived</em>" : "Did not survive"} · model estimate ${Math.round(p.p * 100)}%`; }
    }
    renderer.render(scene, camera);
  })();

  return {
    setLayout(l) { target = l.pos; setLabels(l.labels); },
    setMinute(x) { m = x; },
    setProfile(ids) { const ps = ids.map((id) => target.get(id)).filter(Boolean); if (!ps.length) { you = null; return; } you = [0, 1, 2].map((k) => ps.reduce((s, q) => s + q[k], 0) / ps.length); you[2] += 0.5; you[1] += 0.15; },
    focus(id) { focus = id; setTimeout(() => { if (focus === id) focus = null; }, 3500); },
  };
}

/* ---------- views ---------- */
function setView(v) {
  view = v === "film" || v === "free" || v === "manifest" ? v : view;
  document.querySelectorAll("[data-view]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.view === view)));
  $("ship").hidden = view === "manifest"; $("sea").hidden = view !== "manifest";
  document.body.classList.toggle("film", view === "film");
  if (view === "manifest") { document.body.classList.add("data"); $("data-toggle").setAttribute("aria-pressed", "true"); startManifest(); }
  if (ship && view !== "manifest" && ship.mode !== view) ship.setMode(view);
  dispatchEvent(new Event("resize"));
}
document.querySelector(".views").addEventListener("click", (e) => { const b = e.target.closest("[data-view]"); if (b) setView(b.dataset.view); });
$("data-toggle").addEventListener("click", (e) => { const on = !document.body.classList.contains("data"); document.body.classList.toggle("data", on); e.currentTarget.setAttribute("aria-pressed", String(on)); });
$("sound").addEventListener("click", (e) => { if (!sound) return; const on = sound.toggle(); e.currentTarget.textContent = on ? "🔊" : "🔈"; e.currentTarget.setAttribute("aria-pressed", String(on)); });

let manifestStarted = false;
async function startManifest() {
  if (manifestStarted) return; manifestStarted = true;
  try { sea = await createSea($("sea")); sea.setLayout(layout(people, lens)); sea.setMinute(minute); placeProfile(); }
  catch (e) { $("groups").insertAdjacentHTML("afterend", `<p class="fine">The 3D view can't run here (${esc(e.message)}); the groups, timeline and model still work.</p>`); }
}

/* ---------- start ---------- */
setLens(lens); renderModel(); tick();
let driverLast = performance.now();
(function drive(now) { // one clock drives the film, the manifest and the sound
  const dt = Math.min((now - driverLast) / 1000, 0.05); driverLast = now;
  if (playing) { minute = Math.min(END, minute + dt * rate(minute)); if (minute >= END) setPlaying(false); tick(); }
  requestAnimationFrame(drive);
})(performance.now());

async function begin() {
  $("intro").classList.add("gone");
  try { const { createSound } = await import("./sound.js"); sound = createSound(); await sound.resume(); } catch { /* no audio: the film still plays */ }
  try {
    const probe = document.createElement("canvas");
    if (!(probe.getContext("webgl2") || probe.getContext("webgl"))) throw new Error("WebGL is not available");
    const { createShip } = await import("./ship.js");
    ship = createShip($("ship"), { reduce, onVR: (on) => document.body.classList.toggle("in-vr", on) });
    ship.onMode((m) => { if (view !== "manifest") { view = m; document.querySelectorAll("[data-view]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.view === m))); document.body.classList.toggle("film", m === "film"); } });
    ship.setMinute(minute);
    const hint = $("hint"); hint.classList.remove("gone"); setTimeout(() => hint.classList.add("gone"), 8000);
    navigator.xr?.isSessionSupported?.("immersive-vr").then((ok) => { if (ok) $("vr-slot").append(ship.vrButton); }).catch(() => {});
  } catch (e) {
    console.warn("Ship view unavailable:", e?.message); setView("manifest");
  }
  if (reduce) { minute = BREAK_AT + 4; tick(); } else setPlaying(true);
}
$("begin").addEventListener("click", begin, { once: true });

/* zoom buttons and a one-time hint */
document.getElementById("zoombar").addEventListener("click", (e) => {
  const b = e.target.closest("[data-zoom]"); if (!b || !ship) return;
  if (b.dataset.zoom === "in") ship.zoom(0.7); else if (b.dataset.zoom === "out") ship.zoom(1.4); else { ship.resetView(); ship.zoom(1); }
});

