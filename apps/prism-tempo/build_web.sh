#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
APP="$ROOT/apps/prism-tempo"
TENON="${TENON_BIN:-$ROOT/target/release/tenon}"

mkdir -p "$APP/dist"
"$TENON" build --target wasm32 --emit-mjs "$APP/dist/prism_tempo.mjs" -o "$APP/dist/prism_tempo.wasm" "$APP/web/wasm_entry.tn"

echo "[prism-tempo] Built Wasm32 bundle:"
ls -lh "$APP/dist/prism_tempo.wasm" "$APP/dist/prism_tempo.mjs"

if command -v node >/dev/null 2>&1; then
  node --input-type=module -e "
    import fs from 'node:fs';
    import { loadTenonWasm } from 'file://$APP/dist/prism_tempo.mjs';
    const wasmBytes = fs.readFileSync('$APP/dist/prism_tempo.wasm');
    const api = await loadTenonWasm(wasmBytes);
    let raw = api.wasm_init(202604, 1);
    let nl = raw.indexOf('\n');
    let state = raw.slice(0, nl);
    let snap = JSON.parse(raw.slice(nl + 1));
    if (snap.arena !== 1 || snap.aliveEnemies !== 3) {
      throw new Error('Unexpected init snapshot: ' + JSON.stringify(snap));
    }
    // Fire straight ahead to shatter glass + run 180 Chrono-Assassin bot frames
    raw = api.wasm_step(state, 16, 0, 0, 0, 0, 1, 0);
    nl = raw.indexOf('\n'); state = raw.slice(0, nl); snap = JSON.parse(raw.slice(nl + 1));
    let maxKills = 0, maxShatter = 0, maxScore = 0, boxCount = 0;
    const t0 = performance.now();
    for (let f = 0; f < 180; f++) {
      raw = api.wasm_step(state, 33, 0, 0, 0, 0, 0, 1);
      nl = raw.indexOf('\n');
      state = raw.slice(0, nl);
      snap = JSON.parse(raw.slice(nl + 1));
      if (snap.kills > maxKills) maxKills = snap.kills;
      if (snap.shattered > maxShatter) maxShatter = snap.shattered;
      if (snap.score > maxScore) maxScore = snap.score;
      boxCount = snap.boxes.length / 12;
    }
    const ms = (performance.now() - t0).toFixed(2);
    const live = api.liveObjects();
    console.log('[prism-tempo-wasm] 180 bot frames OK in ' + ms + 'ms:', {
      arena: snap.arena, arenaName: snap.arenaName,
      kills: maxKills, shattered: maxShatter, score: maxScore,
      boxes: boxCount, liveObjects: live
    });
    if (maxShatter < 1) throw new Error('Expected glass shatter in Wasm32 run');
    if (maxKills < 1) throw new Error('Expected enemy kill in Wasm32 bot run');
    if (live !== 0) throw new Error('Expected zero Wasm32 Perceus leaks, got liveObjects=' + live);
  "
fi
