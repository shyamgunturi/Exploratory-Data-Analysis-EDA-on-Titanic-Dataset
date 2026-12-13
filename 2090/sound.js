// Sound for Titanic 2090, synthesised with the Web Audio API (no recordings): a calm sea, the engines,
// steam venting after they stopped, distress rockets, the break, and the quiet afterwards.
import { BREAK_AT, ROCKETS, venting } from "./ship-pose.js";

export function createSound() {
  const ctx = new (window.AudioContext || window.webkitAudioContext)();
  const master = ctx.createGain(); master.gain.value = 0.8; master.connect(ctx.destination);
  const noise = (seconds = 4, brown = false) => {
    const b = ctx.createBuffer(1, ctx.sampleRate * seconds, ctx.sampleRate), d = b.getChannelData(0); let last = 0;
    for (let i = 0; i < d.length; i++) { const w = Math.random() * 2 - 1; d[i] = brown ? (last = (last + 0.02 * w) / 1.02) * 3.5 : w; }
    const s = ctx.createBufferSource(); s.buffer = b; s.loop = true; return s;
  };
  // the sea: brown noise, low-passed, slowly breathing
  const sea = noise(6, true), seaF = ctx.createBiquadFilter(), seaG = ctx.createGain(), lfo = ctx.createOscillator(), lfoG = ctx.createGain();
  seaF.type = "lowpass"; seaF.frequency.value = 520; seaG.gain.value = 0.32; lfo.frequency.value = 0.09; lfoG.gain.value = 0.12;
  lfo.connect(lfoG).connect(seaG.gain); sea.connect(seaF).connect(seaG).connect(master); sea.start(); lfo.start();
  // engines: a low throb that stops soon after the collision
  const eng = ctx.createGain(); eng.gain.value = 0; eng.connect(master);
  for (const f of [38, 76, 114]) { const o = ctx.createOscillator(); o.frequency.value = f; const g = ctx.createGain(); g.gain.value = 0.12 / (f / 38); o.connect(g).connect(eng); o.start(); }
  // steam: a roar from the funnels
  const steam = noise(3), steamF = ctx.createBiquadFilter(), steamG = ctx.createGain(); steamF.type = "bandpass"; steamF.frequency.value = 1100; steamF.Q.value = 0.6; steamG.gain.value = 0;
  steam.connect(steamF).connect(steamG).connect(master); steam.start();
  const burst = (dur, freq, gain, type = "lowpass", sweep = 0) => {
    const s = noise(dur + 0.2), f = ctx.createBiquadFilter(), g = ctx.createGain(), t = ctx.currentTime;
    f.type = type; f.frequency.setValueAtTime(freq, t); if (sweep) f.frequency.exponentialRampToValueAtTime(freq * sweep, t + dur);
    g.gain.setValueAtTime(0.0001, t); g.gain.exponentialRampToValueAtTime(gain, t + 0.02); g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
    s.connect(f).connect(g).connect(master); s.start(t); s.stop(t + dur + 0.1);
  };
  let last = -1, muted = false;
  return {
    update(m) {
      const t = ctx.currentTime;
      eng.gain.setTargetAtTime(m < 1.5 ? 0.9 : 0, t, 0.4);
      steamG.gain.setTargetAtTime(venting(m) * 0.16, t, 0.3);
      for (const r of ROCKETS) if (last < r && m >= r && m - last < 2) { burst(1.1, 600, 0.25, "bandpass", 4); setTimeout(() => burst(0.5, 180, 0.6), 1200); }
      if (last < BREAK_AT && m >= BREAK_AT && m - last < 2) burst(3.5, 90, 0.9);
      if (last < 160.5 && m >= 160.5 && m - last < 2) burst(4, 140, 0.35, "lowpass", 0.5);
      last = m;
    },
    resume() { return ctx.resume(); },
    toggle() { muted = !muted; master.gain.setTargetAtTime(muted ? 0 : 0.8, ctx.currentTime, 0.1); return !muted; },
  };
}
