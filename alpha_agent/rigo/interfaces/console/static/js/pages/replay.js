import { Fragment } from '../../vendor/preact.js';
import { useEffect, useMemo, useState } from '../../vendor/preact-hooks.js';
import { html, api, compact, query, statusName, EMPTY } from '../api.js';
import { Panel, Empty } from '../components/panel.js';
import { Pill } from '../components/pill.js';
import { CameraGrid } from '../components/camera-grid.js';
import { Curves } from '../components/curves.js';
import { EventList } from '../components/event-list.js';
import { Receipt } from '../components/receipt.js';
import { comparisonReason } from './runs.js';
import { OperatorReview } from '../components/review.js';

// Keep video media seconds separate from the simulation clock used by events and plots.
function timeline(data) {
  if (!data) return null;
  const fps = data.video_index.fps || 1;
  const frames = Object.values(data.video_index.cameras ?? {})[0] ?? [];
  const timestamp = (frame) => frame.sim_time_s ?? frame.frame / fps;
  const starts = new Map();
  for (const frame of frames) {
    if (frame.request_id && !starts.has(frame.request_id)) starts.set(frame.request_id, timestamp(frame));
  }
  for (const event of data.events) {
    if (event.request_id && event.sim_time_s != null && !starts.has(event.request_id)) {
      starts.set(event.request_id, event.sim_time_s);
    }
  }
  const turns = data.turns.map((turn) => starts.get(turn.call?.request_id ?? turn.call?.id));
  const duration = frames.length ? timestamp(frames.at(-1)) : 0;
  const mediaTime = (time) => {
    if (!frames.length) return 0;
    let left = 0, right = frames.length - 1;
    while (left < right) {
      const mid = Math.ceil((left + right) / 2);
      if (timestamp(frames[mid]) <= time) left = mid;
      else right = mid - 1;
    }
    return frames[left].frame / fps;
  };
  const turnAt = (time) => turns.reduce((best, start, index) =>
    start != null && start <= time && start >= (turns[best] ?? 0) ? index : best, 0);
  return { duration, turns, mediaTime, turnAt, timed: turns.some((start) => start != null) };
}

export function Replay({ selection, setSelection, reportError }) {
  const [data, setData] = useState(null);
  const [turn, setTurn] = useState(0);
  const [clock, setClock] = useState(null);
  const [evaluator, setEvaluator] = useState(false);
  const [paired, setPaired] = useState(null);
  const primary = useMemo(() => timeline(data), [data]);
  const peer = useMemo(() => timeline(paired), [paired]);
  const run = selection?.run;
  const episode = selection?.episode;
  const compareRun = selection?.compare?.run;
  const compareEpisode = selection?.compare?.episode;
  useEffect(() => {
    setData(null); setTurn(0); setClock(null);
  }, [run, episode]);
  useEffect(() => {
    let active = true, timer;
    if (!run || !episode) return;
    const refresh = async () => {
      try {
        const value = await api(query('/api/episode', { run, episode, evaluator: evaluator ? 1 : 0 }));
        if (!active) return;
        setData(value);
        if (value.manifest.complete === false && !value.manifest.ended) timer = setTimeout(refresh, 1800);
      } catch (error) { if (active) reportError(error); }
    };
    refresh();
    return () => { active = false; clearTimeout(timer); };
  }, [run, episode, evaluator]);
  useEffect(() => {
    let active = true;
    setPaired(null);
    if (compareRun && compareEpisode) api(query('/api/episode', { run: compareRun, episode: compareEpisode }))
      .then((value) => { if (active) setPaired(value); }).catch((error) => { if (active) reportError(error); });
    return () => { active = false; };
  }, [compareRun, compareEpisode]);
  if (!selection) return html`<${Empty}>Open an episode from Runs to review its evidence.<//>`;
  if (!data) return html`<${Empty}>Loading ${run}…<//>`;
  const current = data.turns[turn];
  const max = Math.max(0, data.turns.length - 1);
  const videoTime = clock ?? primary.turns[turn] ?? 0;
  const { duration } = primary;
  const synced = primary.timed && peer?.timed;
  const peerTurn = paired ? (synced ? peer.turnAt(videoTime) : Math.min(turn, paired.turns.length - 1)) : 0;
  const status = data.result.status ?? (data.manifest.complete === false ? 'recording or incomplete' : 'missing episode evidence');
  const unscored = data.result.score?.scored === false;
  const instruction = data.manifest.instruction ?? current?.observation?.instruction;
  const heading = unscored || data.manifest.instruction ? 'Open Tabletop' : data.result.case_id ?? run;
  const privateTurn = evaluator && data.evaluator?.turns?.find((item) => item.request_id === current?.call?.request_id);
  const syncClock = (value) => {
    setClock(value);
    if (primary.timed) setTurn(primary.turnAt(value));
  };
  const selectTurn = (value) => { setTurn(value); setClock(null); };
  return html`<${Fragment}>
    <div class="page-title"><div><button class="subtle" onClick=${() => setSelection(null)}>Back to runs</button>
      <h1>${heading}</h1><p>${run} / ${episode}</p></div>
      <div class="tool-row"><${Pill} tone=${data.result.status}>${statusName(status)}<//>
      <label class="toggle"><input type="checkbox" checked=${evaluator} onChange=${(event) => setEvaluator(event.currentTarget.checked)}/> Evaluator view</label></div></div>
    ${paired && html`<div class="comparison-note" role="status">
      <${Pill} tone=${selection.compare.comparable ? 'ok' : 'ask'}>${selection.compare.comparable ? 'Verified pair' : 'Unverified pair'}<//>
      ${!selection.compare.comparable && comparisonReason(selection.compare)}
      <span>${synced ? 'Synchronized by simulation time' : 'Aligned by turn only. Shared timing unavailable.'}</span></div>
      <div class="comparison-grid">${[[run, data, primary, turn], [compareRun, paired, peer, peerTurn]].map(([name, recorded, time, index]) => html`
      <${Panel} title=${name}><${CameraGrid} images=${recorded.turns[index]?.frames ?? EMPTY}
        videos=${recorded.videos} videoTime=${time.mediaTime(synced || recorded === data ? videoTime : time.turns[index] ?? 0)}/>
         <p class="muted">${index >= 0 && recorded.turns.length ? `Turn ${index + 1}` : 'No turn'}${time.duration && time.duration < videoTime ? ' · End of recording' : ''}</p><p class="muted">${recorded.result.score?.scored === false ? 'Unscored' :
          recorded.result.score?.success == null ? 'Native score unavailable' :
          recorded.result.score.success ? 'Native success' : 'Native failure'} · ${recorded.result.controls ?? '—'} controls</p><//>`)}</div>`}
    <div class="workspace replay-workspace">
      <div class="column"><${Panel} title=${paired ? "Playback" : "Cameras"}>
        ${!paired && html`<${CameraGrid} images=${current?.frames ?? EMPTY} videos=${data.videos} videoTime=${primary.mediaTime(videoTime)}/>`}
        ${paired && !duration && html`<p class="muted">Select a turn to update both recordings.</p>`}
        ${duration > 0 ? html`<div class="scrubber"><label for="time-scrubber">Simulation time</label>
          <input id="time-scrubber" aria-label="Simulation time" type="range" min="0" max=${duration} step="0.01" value=${videoTime}
            onInput=${(event) => syncClock(Number(event.currentTarget.value))}/><code>${videoTime.toFixed(2)} s</code></div>` : null}
      <//><${Curves} source=${query('/api/state', { run, episode })} videoTime=${videoTime}/></div>
      <div class="column"><${Panel} title="Turns">
        ${data.turns.length ? html`<div class="scrubber"><label for="turn-scrubber">Turn</label>
          <input id="turn-scrubber" aria-label="Turn" type="range" min="0" max=${max} value=${turn}
            onInput=${(event) => selectTurn(Number(event.currentTarget.value))}/><code>${turn + 1} / ${data.turns.length}</code></div>
          <ol class="turns">${data.turns.map((item, index) => html`<li><button class=${index === turn ? 'selected' : ''} onClick=${() => selectTurn(index)}>
            <small>${index + 1}</small><span>${item.call?.tool ?? item.decision ?? 'session turn'}</span>
            <${Pill} tone=${item.receipt?.status}>${statusName(item.receipt?.status)}<//></button></li>`)}</ol>` : html`<${Empty}>No simulator turns were saved.<//>`}
      <//><${Panel} title="Receipt"><${Receipt} receipt=${current?.receipt} call=${current?.call}/><//>
      ${privateTurn && html`<${Panel} title="Evaluator truth"><pre>${compact(privateTurn)}</pre><//>`}</div>
      <div class="column"><${Panel} title="Evidence"><dl class="facts grid"><div><dt>${unscored ? 'Outcome' : 'Native success'}</dt><dd>${unscored ? 'Unscored' : data.result.score?.success == null ? '—' : data.result.score.success ? 'Yes' : 'No'}</dd></div>
        <div><dt>Controls</dt><dd>${data.result.controls ?? '—'}</dd></div><div><dt>Belief revision</dt><dd>${current?.belief_revision ?? '—'}</dd></div>
        <div><dt>Decision</dt><dd>${statusName(current?.decision ?? '') || '—'}</dd></div></dl>
        ${instruction && html`<p class="instruction">${instruction}</p>`}
        ${current?.agent && html`<details><summary>Model sample</summary><pre>${compact(current.agent)}</pre></details>`}
      <//>
      ${unscored && data.manifest.complete === true && html`<${OperatorReview} key=${JSON.stringify([run, episode])}
        run=${run} episode=${episode} reportError=${reportError}/>`}
      <${Panel} title="Agent and operator log"><${EventList} events=${evaluator ? data.events : data.events.filter((item) => item.channel !== 'evaluator')} legacy=${data.legacy_messages}/><//></div>
    </div>
  <//>`;
}
