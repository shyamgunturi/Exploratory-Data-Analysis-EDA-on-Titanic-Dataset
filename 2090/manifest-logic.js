// Pure helpers for Titanic 2090 (tested in tests/test_manifest.mjs).

export const LENSES = {
  class: { label: "Ticket class", groups: [["1st class", (p) => p.pclass === 1], ["2nd class", (p) => p.pclass === 2], ["3rd class", (p) => p.pclass === 3]] },
  sex: { label: "Sex", groups: [["Women", (p) => p.sex === "female"], ["Men", (p) => p.sex === "male"]] },
  age: { label: "Age", groups: [["Children (0–12)", (p) => p.age != null && p.age <= 12], ["13–35", (p) => p.age != null && p.age > 12 && p.age <= 35],
    ["36–60", (p) => p.age != null && p.age > 35 && p.age <= 60], ["Over 60", (p) => p.age != null && p.age > 60], ["Age not recorded", (p) => p.age == null]] },
  // `family` in passengers.json is the number of relatives on board (SibSp + Parch)
  family: { label: "Family on board", groups: [["Travelling alone", (p) => p.family === 0], ["With 1–3 relatives", (p) => p.family >= 1 && p.family <= 3], ["With 4 or more", (p) => p.family >= 4]] },
};

/** Split passengers into a lens's groups, with survival counts. Every passenger lands in exactly one group. */
export function groupBy(passengers, lens) {
  return LENSES[lens].groups.map(([label, test]) => {
    const people = passengers.filter(test), survived = people.filter((p) => p.survived).length;
    return { label, people, survived, total: people.length, rate: people.length ? survived / people.length : 0 };
  });
}

/**
 * Target positions for every passenger under a lens. Each group is a block of lights laid out in rows,
 * survivors first, so the bright share of each block is its survival rate.
 * Returns { pos: Map(id -> [x, y, z]), labels: [{ text, x, y }] }.
 */
export function layout(passengers, lens, { width = 7.2, gap = 0.8, spacing = 0.19 } = {}) {
  const groups = groupBy(passengers, lens), pos = new Map(), labels = [];
  const cols = groups.map((g) => Math.max(6, Math.ceil(Math.sqrt(g.total * 1.6))));
  const total = cols.reduce((s, c) => s + c * spacing, 0) + gap * (groups.length - 1);
  const scale = Math.min(1, width / total);
  let x = -Math.min(total, width / scale) / 2;
  groups.forEach((g, gi) => {
    const c = cols[gi], ordered = [...g.people].sort((a, b) => b.survived - a.survived || a.id - b.id);
    const rows = Math.ceil(g.total / c);
    ordered.forEach((p, k) => {
      const col = k % c, row = Math.floor(k / c);
      pos.set(p.id, [(x + col * spacing) * scale, (rows / 2 - row) * spacing * scale, 0]);
    });
    labels.push({ text: g.label, sub: `${Math.round(g.rate * 100)}% survived · ${g.survived} of ${g.total}`, x: (x + (c * spacing) / 2) * scale, y: -(rows / 2 + 1.6) * spacing * scale });
    x += c * spacing + gap;
  });
  return { pos, labels, groups };
}

/** The k real passengers most like a profile (class and sex weigh most, then age, family and fare). */
export function similar(passengers, q, k = 6) {
  const age = q.Age ?? 29, fam = (q.SibSp ?? 0) + (q.Parch ?? 0), fare = Math.log1p(q.Fare ?? 14);
  return passengers.map((p) => {
    const d = (p.pclass !== q.Pclass ? 3 : 0) + (p.sex !== q.Sex ? 4 : 0)
      + Math.abs((p.age ?? 29) - age) / 8 + (p.age == null ? 0.6 : 0)
      + Math.abs(p.family - fam) / 2 + Math.abs(Math.log1p(p.fare) - fare) / 1.5;
    return { p, d };
  }).sort((a, b) => a.d - b.d || a.p.id - b.p.id).slice(0, k).map((x) => x.p);
}

/** "Braund, Mr. Owen Harris" -> "Owen Harris Braund" (keeps the title out; married names keep the bracketed own name). */
export function displayName(name) {
  const [surname, rest = ""] = name.split(",");
  const own = rest.match(/\(([^)]+)\)/);
  if (own) return `${own[1].replace(/"/g, "")} ${surname}`.trim();
  const given = rest.replace(/^[^.]*\.\s*/, "").replace(/"[^"]*"/g, "").trim();
  return `${given} ${surname}`.trim();
}

/* ---------- the fourth dimension: the night of 14–15 April 1912 (ship's time) ---------- */
// Minutes after the collision at 23:40. Times are the commonly cited ones from the British and US inquiries.
export const NIGHT = [
  { m: 0, time: "11:40 pm", text: "Titanic strikes an iceberg" },
  { m: 25, time: "12:05 am", text: "Order given to uncover the lifeboats" },
  { m: 65, time: "12:45 am", text: "First lifeboat lowered" },
  { m: 145, time: "2:05 am", text: "Last lifeboat lowered" },
  { m: 155, time: "2:15 am", text: "The forward funnel collapses as the bow goes under" },
  { m: 157, time: "2:17 am", text: "The lights fail; the hull breaks between the third and fourth funnels" },
  { m: 160, time: "2:20 am", text: "The stern rises, then Titanic sinks" },
  { m: 163, time: "2:23 am", text: "The lifeboats wait in the dark, two degrees below freezing" },
  { m: 225, time: "3:25 am", text: "Carpathia's rockets are seen to the south-east" },
  { m: 270, time: "4:10 am", text: "Carpathia arrives and takes survivors aboard" },
];
export const END = 270, FIRST_BOAT = 65, LAST_BOAT = 145, SINKS = 160;

/** Clock label for minutes after 23:40. */
export function clock(m) {
  const t = (23 * 60 + 40 + Math.round(m)) % (24 * 60), h = Math.floor(t / 60), mm = String(t % 60).padStart(2, "0");
  return `${h % 12 || 12}:${mm} ${h < 12 ? "am" : "pm"}`;
}

/** The latest event at or before minute m. */
export const eventAt = (m) => NIGHT.filter((e) => e.m <= m).at(-1) ?? NIGHT[0];

/**
 * Illustrative minute each survivor reached a lifeboat. The dataset doesn't record who left when,
 * so survivors are spread evenly between the first and last boat in a fixed shuffled order.
 */
export function boardingTimes(passengers) {
  const hash = (n) => { let x = Math.imul(n ^ 0x9e3779b9, 0x85ebca6b); x ^= x >>> 13; x = Math.imul(x, 0xc2b2ae35); return (x ^ (x >>> 16)) >>> 0; };
  const s = passengers.filter((p) => p.survived).sort((a, b) => hash(a.id) - hash(b.id));
  return new Map(s.map((p, i) => [p.id, FIRST_BOAT + ((LAST_BOAT - FIRST_BOAT) * (i + 0.5)) / s.length]));
}

/** How far a passenger's light has moved at minute m: 0 on board, 1 in a boat or lost. */
export function stateAt(p, m, boarding) {
  if (p.survived) { const t = boarding.get(p.id); return { lifted: Math.min(1, Math.max(0, (m - t) / 6)), lost: 0 }; }
  return { lifted: 0, lost: Math.min(1, Math.max(0, (m - SINKS) / 8)) };
}
