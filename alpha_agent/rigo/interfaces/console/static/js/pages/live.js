import { Fragment } from '../../vendor/preact.js';
import { useLayoutEffect, useState } from '../../vendor/preact-hooks.js';
import { html, EMPTY, api, compact, query, statusName } from '../api.js';
import { useLiveFeed } from '../live-feed.js';
import { Panel, Empty } from '../components/panel.js';
import { Pill } from '../components/pill.js';
import { CameraGrid, projectedPaths } from '../components/camera-grid.js';
import { EventList } from '../components/event-list.js';
import { Receipt } from '../components/receipt.js';
import { Approval } from '../components/approval.js';
import { FaultControl } from '../components/fault-control.js';
import { Manual, toolProperties } from './manual.js';

export function Live({ live, setLive, initial, openEpisode, reportError }) {
  const [evaluator, setEvaluator] = useState(false);
  const [tool, setTool] = useState('');
  const [args, setArgs] = useState({});
  const [preview, setPreview] = useState(null);
  const [target, setTarget] = useState(null);
  const id = initial?.id;
  const { connection, log } = useLiveFeed(id, evaluator, setLive, reportError);
  const observation = live?.context?.observation?.id;
  const pickedFrame = target && live?.frames[target.camera];
  const stalePick = !!target && (pickedFrame?.version !== target.version || pickedFrame?.observation_id !== observation);
  // Invalidate the previous observation before the next frame can accept a new pick.
  useLayoutEffect(() => {
    setArgs({}); setTarget(null); setPreview(null);
  }, [id, observation]);
  useLayoutEffect(() => {
    if (stalePick) { setArgs({}); setTarget(null); setPreview(null); }
  }, [stalePick]);
  if (!id) return html`<${Empty}>Start a simulator episode from Launch.<//>`;
  const value = live?.id === id ? live : initial;
  const driverLabel = { remote_model: 'SSH Model', model: 'Local Model', codex: 'Codex', claude: 'Claude Code' }[value.driver]
    ?? statusName(value.driver);
  const context = value.context ?? EMPTY;
  const running = value.status === 'starting' || value.status === 'running';
  const stage = value.stage ?? value.status;
  const disconnected = ['reconnecting', 'unavailable'].includes(connection);
  const controlling = running && stage !== 'stopping' && !disconnected;
  const command = (body) => {
    if (body.kind === 'dispatch' && target) {
      if (stalePick) return reportError(new Error('The frame changed. Select your target again.'));
      body = { ...body, frame: { camera: target.camera, version: target.version } };
    }
    return api(`/api/live/${encodeURIComponent(id)}/command`, body).catch(reportError);
  };
  const displayedTool = context.tools?.find((item) => item.name === tool) ?? context.tools?.[0];
  const images = Object.fromEntries(Object.entries(value.frames).map(([name, frame]) =>
    [name, query(`/api/live/${id}/frame/${encodeURIComponent(name)}`, { version: frame.version })]));
  const displayedFields = toolProperties(displayedTool, args);
  const picksPixel = displayedFields.pixel || (displayedFields.target && !displayedFields.target.enum)
    || (displayedFields.camera && !displayedFields.camera.const);
  const onPick = controlling && picksPixel && value.driver === 'manual' && !value.approval ? (picked) => {
    if (!observation || value.frames[picked.camera]?.observation_id !== observation || picked.source !== images[picked.camera]) {
      reportError(new Error('Wait for the next verified observation before selecting a target.'));
      return;
    }
    const newArgs = { ...args };
    if ('camera' in displayedFields) newArgs.camera = picked.camera;
    if ('pixel' in displayedFields) { newArgs.pixel = JSON.stringify(picked.pixel); delete newArgs.mask_id; }
    if ('target' in displayedFields) newArgs.target = JSON.stringify({ camera: picked.camera, pixel: picked.pixel });
    setArgs(newArgs); setTarget({ ...picked, version: value.frames[picked.camera].version }); setPreview(null);
  } : null;
  const maskCamera = context.last_call?.args?.camera;
  const masks = context.last_receipt?.claims?.filter((item) => item.kind === 'mask')
    .map((item) => ({ ...item.value, camera: maskCamera, size: context.camera_sizes?.[maskCamera] })) ?? [];
  const paths = projectedPaths(context.camera_geometry, value.approval?.plan ?? context.last_receipt?.proposal?.plan);
  return html`<${Fragment}>
    <div class="page-title"><div><h1>${value.driver === 'manual' ? 'Manual session' : 'Live session'}</h1>
      <p>${driverLabel} · ${value.run}</p></div><div class="tool-row">
      <span role="status"><${Pill} tone=${stage}>${statusName(stage)}<//></span>
      ${context.mode && html`<${Pill}>${statusName(context.mode)}<//>`}
      <label class="toggle"><input type="checkbox" checked=${evaluator} onChange=${(event) => {
        const enabled = event.currentTarget.checked; setEvaluator(enabled);
        if (running) command({ kind: 'evaluator_view', enabled });
      }}/> Evaluator view</label></div></div>
    ${disconnected && html`<div role="alert" class="error-banner">${connection === 'unavailable'
      ? 'Session unavailable. Check Runs for recorded evidence.'
      : 'Live connection lost. Reconnecting… The last snapshot is shown. Only Stop is available.'}</div>`}
    ${connection === 'polling' && html`<p role="status" class="launch-notice">Using snapshots while reconnecting to live updates.</p>`}
    ${value.error && html`<div class="error-banner" role="alert">${value.error}</div>`}
    ${(value.model || (value.driver === 'remote_model' && value.status === 'starting')) && html`
      <div class="model-status live-model" role="status">
        <strong>${value.model?.label ?? 'SSH Model'}</strong>
        ${value.model?.stage && html`<small>${value.model.stage.toUpperCase()}</small>`}
        <${Pill} tone=${value.model?.status === 'ready' ? 'ok' : 'starting'}>
          ${value.model?.status === 'ready' ? 'Ready' : statusName(value.model?.status ?? 'connecting')}<//>
      </div>`}
    <div class="workspace live-workspace">
      <div class="column"><${Panel} title="Cameras"><${CameraGrid} images=${images} onPick=${onPick} target=${stalePick ? null : target} masks=${masks} paths=${paths}/>
        ${onPick && html`<p role="status" class="camera-hint">${target
          ? `${target.camera} · pixel ${target.pixel.join(', ')}`
          : 'Click a target or focus a camera and use arrow keys. Hold Shift to move 10 pixels.'}</p>`}
        ${context.observation?.instruction && html`<p class="instruction">${context.observation.instruction}</p>`}<//></div>
      <div class="column"><${Panel} title="Verifier">
        ${value.approval && html`<${Approval} key=${value.approval.call.request_id} disabled=${!controlling} value=${value.approval} command=${command} evaluator=${evaluator} reportError=${reportError}/>`}
        ${value.approval && context.last_receipt && html`<h3>Previous call</h3>`}
        <${Receipt} receipt=${context.last_receipt} call=${context.last_call}/><//>
        ${value.driver === 'manual' && controlling && !value.approval && !stalePick ? html`<${Panel} title="Manual tool"><${Manual} context=${context} selection=${tool} setSelection=${(next) => { setTool(next); setTarget(null); }} clearTarget=${() => setTarget(null)}
          args=${args} setArgs=${setArgs} preview=${preview} setPreview=${setPreview} command=${command} reportError=${reportError}/><//>` : null}
      </div>
      <div class="column"><${Panel} title="Session state"><dl class="facts grid"><div><dt>Robot</dt><dd>${statusName(context.state)}</dd></div>
        <div><dt>Managed ceiling</dt><dd>${statusName(context.managed_ceiling)}</dd></div><div><dt>Calls left</dt><dd>${context.budgets?.calls ?? '—'}</dd></div>
        <div><dt>Controls left</dt><dd>${context.budgets?.controls ?? '—'}</dd></div><div><dt>Wall time left</dt><dd>${context.budgets?.wall_s?.toFixed(0) ?? '—'} s</dd></div>
        <div><dt>Risk left</dt><dd>${context.budgets?.risk?.toFixed(2) ?? '—'}</dd></div></dl>
        ${context.belief && html`<details><summary>Belief</summary><pre>${compact(context.belief)}</pre></details>`}
        ${context.tools?.length && html`<details><summary>Tool availability</summary><ul class="checks">${context.tools.map((item) => html`<li>${item.name}<${Pill}>${statusName(item.tool_state)}<//></li>`)}</ul></details>`}
        ${context.observation?.robot && html`<details><summary>Robot state</summary><pre>${compact(context.observation.robot)}</pre></details>`}
      <//><${Panel} title="Agent and operator log"><${EventList} events=${log}/><//></div>
    </div>
    <div class="session-controls">${running ? html`<${Fragment}>
      ${controlling && value.driver !== 'manual' && html`<${Fragment}><button class="secondary" onClick=${() => command({ kind: value.paused ? 'resume' : 'pause' })}>
        ${value.paused ? 'Resume' : 'Pause after call'}</button><button class="secondary" onClick=${() => command({ kind: 'step' })}>Step</button>
        <button class="secondary" onClick=${() => command({ kind: 'takeover' })}>Take over</button><//>`}
      ${controlling && value.driver === 'manual' && !value.approval && html`<button class="secondary" onClick=${() => command({ kind: 'finish' })}>Finish episode</button>`}
      ${controlling && stage !== 'starting' && value.faults_allowed && html`<${FaultControl} command=${command}/>`}
      <button class="danger" disabled=${stage === 'stopping'} onClick=${() => command({ kind: 'stop' })}>Stop now</button>
    <//>` : html`<button class="primary" onClick=${() => openEpisode({ run: value.run, episode: value.episode })}>Open replay</button>`}</div>
  <//>`;
}
