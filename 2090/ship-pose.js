// The ship's state through the night, in minutes after the collision at 11:40 pm (ship's time).
// Follows the sequence accepted from the 1912 inquiries and the 1985+ wreck evidence:
// slow bow-down settling, lifeboats from 12:45 to 2:05 am, distress rockets from 12:45, the first funnel
// falling at about 2:15, lights failing at about 2:17, the hull breaking between the 3rd and 4th funnels,
// and the stern rising and sinking at 2:20. Pure functions, tested in tests/test_manifest.mjs.

export const BREAK_AT = 157.5, SUNK_AT = 161, FUNNEL_FALLS = 155, LIGHTS_FAIL = 157;
export const BOATS = 16, FIRST_BOAT = 65, LAST_BOAT = 145;
export const ROCKETS = [65, 72, 79, 86, 93, 100, 107, 114];
const DEG = Math.PI / 180;
const lerp = (a, b, t) => a + (b - a) * Math.min(1, Math.max(0, t));
const ease = (t) => { t = Math.min(1, Math.max(0, t)); return t * t * (3 - 2 * t); };

/** Piecewise-linear lookup through [minute, value] keys. */
export function track(keys, m) {
  if (m <= keys[0][0]) return keys[0][1];
  for (let i = 1; i < keys.length; i++) if (m <= keys[i][0]) { const [m0, v0] = keys[i - 1], [m1, v1] = keys[i]; return lerp(v0, v1, (m - m0) / (m1 - m0)); }
  return keys.at(-1)[1];
}

/**
 * Whole-ship trim (radians, bow down is negative) and how far she has settled (scene units, 1 = 10 m),
 * plus the extra motion of the two halves after the break.
 */
export function shipPose(m) {
  const trim = -DEG * track([[0, 0], [65, 0.6], [145, 4.5], [155, 10], [BREAK_AT, 15]], m) || 0; // avoid -0 when level
  const sink = track([[0, 0], [65, 0.05], [145, 0.45], [155, 0.9], [BREAK_AT, 1.3]], m);
  const after = m - BREAK_AT;
  // the bow section tips further and goes down; the stern first falls back, then swings up and sinks
  const bowTilt = after <= 0 ? 0 : -DEG * 30 * ease(after / 2);
  const bowDrop = after <= 0 ? 0 : 9 * ease(after / 2.2);
  const sternTilt = after <= 0 ? 0 : after < 0.7 ? DEG * 11 * ease(after / 0.7) : DEG * (11 - 86 * ease((after - 0.7) / 1.5));
  const sternDrop = after <= 0 ? 0 : track([[0, 0], [0.7, 0.3], [2.1, 0.6], [SUNK_AT - BREAK_AT, 14]], after);
  return { trim, sink, broken: after > 0, bowTilt, bowDrop, sternTilt, sternDrop, sunk: m >= SUNK_AT };
}

/** Brightness of the ship's electric lights: full until they flicker and fail at about 2:17 am. */
export function lights(m) {
  if (m < LIGHTS_FAIL) return 1;
  if (m >= BREAK_AT) return 0;
  return 0.35 + 0.35 * Math.sin((m - LIGHTS_FAIL) * 90); // flicker
}

/** The first funnel's fall: 0 standing, 1 down in the water. */
export const funnelFall = (m) => ease((m - FUNNEL_FALLS) / 0.6);

/**
 * Lifeboat k (0..15): launch minute, and at minute m its progress down the side (0..1)
 * and distance rowed away from the ship (scene units).
 */
export function boat(k, m) {
  const launch = FIRST_BOAT + ((LAST_BOAT - FIRST_BOAT) * (k + 0.5)) / BOATS;
  const lowered = ease((m - launch) / 3);
  const away = m < launch + 3 ? 0 : Math.min(7, (m - launch - 3) * 0.09) + (m > BREAK_AT ? Math.min(3, (m - BREAK_AT) * 0.05) : 0);
  return { launch, lowered, away, onDavits: m < launch };
}

/** Steam venting from the boilers through funnels 1–3 in the first hour (0..1). */
export const venting = (m) => (m < 4 ? 0 : m < 50 ? 1 : Math.max(0, 1 - (m - 50) / 15));

/** Carpathia's lights on the horizon: first seen around 3:30 am, alongside at 4:10. */
export const carpathia = (m) => ({ visible: m >= 225, near: ease((m - 225) / 45) });
