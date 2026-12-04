import { baselineContributions, explain, predict } from "./model.js";

const $ = (id) => document.getElementById(id);
const pct = (p) => `${Math.round(p * 100)}%`;
const form = $("form");

const FAMOUS = [
  { id: 195, note: "“The Unsinkable Molly Brown”, who helped row Lifeboat 6." },
  { id: 790, note: "Mining heir, said to have dressed in his finest to go down “like a gentleman”." },
  { id: 807, note: "The ship's designer, last seen helping passengers to the lifeboats." },
  { id: 789, note: "Aged 1, among the youngest passengers, travelling 3rd class with his family." },
];

let model, passengers, baseline = {};
const toInput = (r) => ({ Pclass: r.pclass, Sex: r.sex, Title: r.title, Embarked: r.embarked, Age: r.age, Fare: r.fare, SibSp: r.sibsp, Parch: r.parch, Cabin: r.cabin });

function readForm() {
  const d = new FormData(form);
  const deck = d.get("Deck");
  return {
    Pclass: Number(d.get("Pclass")), Sex: d.get("Sex"), Title: d.get("Title"), Embarked: d.get("Embarked"),
    Age: Number(d.get("Age")), Fare: Number(d.get("Fare")), SibSp: Number(d.get("SibSp")), Parch: Number(d.get("Parch")),
    Cabin: deck ? `${deck}1` : null,
  };
}

function setForm(p) {
  form.Pclass.value = String(p.Pclass);
  form.Sex.value = p.Sex;
  form.Title.value = p.Title;
  form.Embarked.value = p.Embarked || "S";
  form.Age.value = p.Age ?? 29;
  form.Fare.value = Math.min(Math.round(p.Fare), 250);
  form.SibSp.value = p.SibSp;
  form.Parch.value = p.Parch;
  form.Deck.value = p.Cabin ? p.Cabin[0] === "T" ? "" : p.Cabin[0] : "";
  render();
  $("predict").scrollIntoView({ behavior: "smooth" });
}

// Keep title consistent with sex and age, like the real passenger records.
function syncTitle(changed) {
  const sex = form.Sex.value, age = Number(form.Age.value), title = form.Title.value;
  if (changed === "Sex" || changed === "Age") {
    if (sex === "male" && ["Mrs", "Miss"].includes(title)) form.Title.value = age < 13 ? "Master" : "Mr";
    if (sex === "female" && ["Mr", "Master"].includes(title)) form.Title.value = age < 18 ? "Miss" : "Mrs";
    if (sex === "male" && changed === "Age") form.Title.value = title === "Rare" ? "Rare" : age < 13 ? "Master" : "Mr";
  }
}

function render() {
  const p = readForm();
  $("age-out").textContent = p.Age;
  $("fare-out").textContent = `£${p.Fare}`;
  $("sib-out").textContent = p.SibSp;
  $("par-out").textContent = p.Parch;

  const { probability, parts } = predict(model, p);
  $("prob").textContent = pct(probability);
  const meter = $("meter");
  meter.style.strokeDashoffset = String(326.7 * (1 - probability));
  meter.style.stroke = probability >= 0.5 ? "var(--ok)" : probability >= 0.3 ? "var(--gold)" : "var(--red)";
  meter.style.color = meter.style.stroke;
  $("verdict").textContent = probability >= 0.7 ? "Very likely to have reached a lifeboat."
    : probability >= 0.5 ? "More likely than not to have survived."
    : probability >= 0.3 ? "The odds were against you, but not hopeless."
    : "Sadly, very unlikely to have survived.";

  const factors = explain(parts, baseline);
  const max = Math.max(1.5, ...factors.map((f) => Math.abs(f.contribution)));
  $("factors").innerHTML = factors.map((f) => {
    const w = (Math.abs(f.contribution) / max) * 50;
    const cls = f.contribution >= 0 ? "pos" : "neg";
    return `<div class="factor"><span>${f.label}</span><div class="track2"><div class="bar ${cls}" style="width:${w}%"></div></div><em>${f.contribution >= 0 ? "+" : "−"}${Math.abs(f.contribution).toFixed(2)}</em></div>`;
  }).join("");
}

form.addEventListener("input", (e) => { syncTitle(e.target.name); render(); });

/* ---------- Real passengers ---------- */
function renderPeople() {
  $("people").innerHTML = "";
  FAMOUS.forEach(({ id, note }) => {
    const r = passengers.find((x) => x.id === id);
    if (!r) return;
    const b = document.createElement("button");
    b.className = "card person";
    b.innerHTML = `
      <span class="badge ${r.survived ? "s" : "d"}">${r.survived ? "SURVIVED" : "DID NOT SURVIVE"}</span>
      <div class="who">${r.name}</div>
      <div class="meta">${["", "1st", "2nd", "3rd"][r.pclass]} class · age ${r.age ?? "?"} · £${r.fare}</div>
      <p class="meta">${note}</p>
      <div class="pred">Model estimate: <b>${pct(r.p)}</b> · Load profile →</div>`;
    b.addEventListener("click", () => setForm(toInput(r)));
    $("people").append(b);
  });
}

/* ---------- Insights ---------- */
const rate = (list) => (list.length ? list.filter((p) => p.survived).length / list.length : 0);
function renderInsights() {
  const heat = ['<div class="h"></div>', ...[1, 2, 3].map((c) => `<div class="h">${["", "1st", "2nd", "3rd"][c]} class</div>`)];
  for (const sex of ["female", "male"]) {
    heat.push(`<div class="h">${sex === "female" ? "Women" : "Men"}</div>`);
    for (const c of [1, 2, 3]) {
      const r = rate(passengers.filter((p) => p.sex === sex && p.pclass === c));
      heat.push(`<div style="background: rgba(79,209,161,${0.08 + r * 0.6}); color: ${r > 0.55 ? "#06140f" : "var(--text)"}">${pct(r)}</div>`);
    }
  }
  $("heat").innerHTML = heat.join("");

  const bands = [["0–12", 0, 12], ["13–18", 13, 18], ["19–35", 19, 35], ["36–60", 36, 60], ["61+", 61, 200]];
  vbars("age-bars", bands.map(([l, lo, hi]) => [l, passengers.filter((p) => p.age != null && p.age >= lo && p.age <= hi)]));
  const fams = [["Alone", 0, 0], ["2", 1, 1], ["3", 2, 2], ["4", 3, 3], ["5–6", 4, 5], ["7+", 6, 20]];
  vbars("fam-bars", fams.map(([l, lo, hi]) => [l, passengers.filter((p) => p.family >= lo && p.family <= hi)]));

  $("s-total").textContent = passengers.length;
  $("s-rate").textContent = pct(rate(passengers));
  $("s-women").textContent = pct(rate(passengers.filter((p) => p.sex === "female")));
  $("s-men").textContent = pct(rate(passengers.filter((p) => p.sex === "male")));
}
function vbars(id, groups) {
  $(id).innerHTML = groups.map(([label, list]) => `
    <div class="vbar" title="${list.length} passengers"><b>${pct(rate(list))}</b><div class="col" data-h="${rate(list) * 100}"></div><span>${label}</span><small>n=${list.length}</small></div>`).join("");
  requestAnimationFrame(() => $(id).querySelectorAll(".col").forEach((c) => (c.style.height = `${Math.max(c.dataset.h, 2)}%`)));
}

/* ---------- Explorer ---------- */
const view = { page: 0, size: 15, sort: "id", dir: 1 };
function filtered() {
  const q = $("q").value.trim().toLowerCase(), c = $("f-class").value, s = $("f-sex").value, o = $("f-out").value;
  return passengers.filter((p) =>
    (!q || p.name.toLowerCase().includes(q)) && (!c || p.pclass === Number(c)) && (!s || p.sex === s) &&
    (!o || (o === "wrong" ? (p.p >= 0.5 ? 1 : 0) !== p.survived : p.survived === Number(o))))
    .sort((a, b) => ((a[view.sort] ?? -1) > (b[view.sort] ?? -1) ? 1 : (a[view.sort] ?? -1) < (b[view.sort] ?? -1) ? -1 : 0) * view.dir);
}
function renderTable() {
  const list = filtered();
  const pages = Math.max(1, Math.ceil(list.length / view.size));
  view.page = Math.min(view.page, pages - 1);
  const rows = list.slice(view.page * view.size, (view.page + 1) * view.size);
  $("rows").innerHTML = rows.map((p) => {
    const wrong = (p.p >= 0.5 ? 1 : 0) !== p.survived;
    return `<tr class="${wrong ? "wrong" : ""}" title="${wrong ? "The model got this passenger wrong" : ""}">
      <td>${p.name}</td><td>${p.pclass}</td><td>${p.age ?? "–"}</td><td>£${p.fare}</td>
      <td><span class="pbar"><i style="width:${p.p * 100}%"></i></span>${pct(p.p)}</td>
      <td><span class="badge ${p.survived ? "s" : "d"}">${p.survived ? "Survived" : "Died"}</span></td></tr>`;
  }).join("") || `<tr><td colspan="6">No passengers match.</td></tr>`;
  $("page").textContent = `${list.length} passengers · page ${view.page + 1} of ${pages}`;
  $("prev").disabled = view.page === 0;
  $("next").disabled = view.page >= pages - 1;
}
["q", "f-class", "f-sex", "f-out"].forEach((id) => $(id).addEventListener("input", () => { view.page = 0; renderTable(); }));
$("prev").addEventListener("click", () => { view.page--; renderTable(); });
$("next").addEventListener("click", () => { view.page++; renderTable(); });
document.querySelectorAll("th[data-sort]").forEach((th) => th.addEventListener("click", () => {
  view.dir = view.sort === th.dataset.sort ? -view.dir : 1;
  view.sort = th.dataset.sort;
  renderTable();
}));

/* ---------- Model card ---------- */
function renderModel() {
  const correct = passengers.filter((p) => (p.p >= 0.5 ? 1 : 0) === p.survived).length;
  $("kpis").innerHTML = `
    <div><strong>${pct(model.test.accuracy)}</strong><span>accuracy on ${model.test.passengers} unseen test passengers</span></div>
    <div><strong>${model.test.roc_auc.toFixed(2)}</strong><span>ROC-AUC on the test set</span></div>
    <div><strong>62%</strong><span>baseline: always guessing “did not survive”</span></div>
    <div><strong>${correct}/${passengers.length}</strong><span>passengers classified correctly overall</span></div>`;
}

Promise.all([fetch("web/model.json").then((r) => r.json()), fetch("web/passengers.json").then((r) => r.json())])
  .then(([m, p]) => {
    model = m; passengers = p;
    baseline = baselineContributions(model, passengers.map(toInput));
    render(); renderPeople(); renderInsights(); renderTable(); renderModel();
  })
  .catch(() => { $("verdict").textContent = "Could not load the model. Please refresh."; });
