import { useState } from '../../vendor/preact-hooks.js';
import { html, api, statusName } from '../api.js';
import { Panel, Empty } from '../components/panel.js';
import { Pill } from '../components/pill.js';
import { Launch } from './launch.js';

export function ExperimentStatus({ jobs, sessions, attach, openEpisode, refresh, reportError }) {
  const [stopping, setStopping] = useState('');
  const stop = async (job) => {
    setStopping(job.id);
    try {
      await api('/api/experiments/' + encodeURIComponent(job.id) + '/stop', {});
      refresh();
    } catch (error) { reportError(error); }
    finally { setStopping(''); }
  };
  return html`<${Panel} title="Experiment progress">
    ${!jobs.length ? html`<p class="muted">No experiments in this server session.</p>` : html`
      <ul class="activity">${jobs.map((job) => html`<li key=${job.id}>
        <div class="activity-line"><strong>${job.id}</strong>
          <${Pill} tone=${job.status}>${statusName(job.status)}<//></div>
        <div class="activity-line"><progress aria-label="Completed episodes" value=${job.completed} max=${job.count}></progress>
          <span>${job.completed} / ${job.count}</span></div>
        ${job.status === 'running' && html`<button class="secondary" disabled=${!!stopping} onClick=${() => stop(job)}>
          ${stopping === job.id ? 'Stopping…' : 'Stop experiment'}</button>`}
        ${job.errors.map((error) => html`<p class="error-banner" role="alert">${error}</p>`)}
        <div class="tool-row">${job.session_ids.map((id, index) => {
          const session = sessions.find((value) => value.id === id) ?? job.recordings?.[index];
          if (!session) return null;
          const done = ['finished', 'failed'].includes(session.status);
          return html`<button class="subtle" onClick=${() => done ? openEpisode(session) : attach(id)}>
            ${done ? 'Replay' : 'Watch'} episode ${index + 1}</button>`;
        })}</div>
      </li>`)}</ul>`}
  <//>`;
}

function QueueItem({ item, number, preview }) {
  const budgets = Object.entries(item.budgets ?? {}).map(([key, value]) => statusName(key) + ' ' + value);
  return html`<div class="queue-item">
    <strong>${number}. ${item.task} · ${item.method}</strong>
    <p>${item.case_id || item.instruction || item.preset}${item.profile ? ' · ' + item.profile : ''}</p>
    ${item.mode && html`<small>${statusName(item.mode)}</small>`}
    ${preview && item.digest && html`<small>Extension digest · <code>${item.digest}</code></small>`}
    ${Object.entries(item.settings ?? {}).map(([key, value]) => html`<small>${statusName(key)} · ${String(value)}</small>`)}
    ${(preview || budgets.length > 0) && html`<small>${budgets.join(' · ') || 'Profile budgets'}</small>`}
  </div>`;
}

export function Experiments({ queue, setQueue, reportError, refresh, ...status }) {
  const [editing, setEditing] = useState(null);
  const [pending, setPending] = useState(false);
  const [preview, setPreview] = useState(null);
  const [submitted, setSubmitted] = useState(null);
  const update = (selections) => {
    setQueue(selections);
    setPreview(null);
    setSubmitted(null);
    setEditing(null);
  };
  const add = (payload) => update(editing == null ? [...queue, payload] : queue.map((item, index) => index === editing ? payload : item));
  const run = async (action) => {
    if (pending || !queue.length || editing != null) return;
    setPending(true);
    try {
      const payload = { selections: queue };
      if (action === 'start' && preview?.revision) payload.revision = preview.revision;
      const result = await api('/api/experiments/' + action, payload);
      if (action === 'preview') setPreview(result);
      else {
        update([]);
        setSubmitted(result.id);
        refresh();
      }
    } catch (error) { setPreview(null); reportError(error); }
    finally { setPending(false); }
  };
  const locked = editing != null || pending;
  const full = queue.length >= 64;
  return html`<div class="experiments-page">
    <div class="page-title"><div><h1>Experiments</h1>
      <p>Queue automatic episodes in order. Duplicate a selection to compare methods on the same case.</p></div></div>
    ${submitted && html`<p role="status" class="launch-notice">Started experiment ${submitted}</p>`}
    <div class="dashboard-grid">
      <${Launch} key=${editing ?? 'new'} editing=${queue[editing]} add=${add}
        pending=${pending || (full && editing == null)} cancel=${() => setEditing(null)} reportError=${reportError}/>
      <div class="column">
        <${Panel} title=${'Episode queue · ' + queue.length}>
          ${full && html`<p class="launch-notice" role="status">Queue limit reached. Each experiment supports 64 selections.</p>`}
          ${queue.length === 0 ? html`<${Empty}>Add a selection to preview an experiment.<//>` : html`
            <ol class="activity">${queue.map((item, index) => html`<li>
              <${QueueItem} item=${item} number=${index + 1}/>
              <div class="tool-row">
                <button class="subtle" disabled=${locked} onClick=${() => setEditing(index)}>Edit</button>
                <button class="subtle" disabled=${locked || full} onClick=${() => update([...queue, item])}>Duplicate</button>
                <button class="subtle" disabled=${locked} onClick=${() => update(queue.filter((_, i) => i !== index))}>Remove</button>
              </div>
            </li>`)}</ol>
            ${preview && html`<div class="launch-notice" role="status">
              <strong>Resolved episodes · ${preview.count}</strong>
              ${preview.totals && html`<p class="queue-totals">Maximum totals · ${preview.totals.max_calls} calls · ${preview.totals.max_controls} controls · ${preview.totals.max_wall_s} s · ${preview.totals.risk_budget} risk</p>`}
              ${preview.episodes.map((item, index) => html`<${QueueItem} item=${item} number=${index + 1} preview/>`)}
            </div>`}
            <div class="form-actions">
              <button class="secondary" disabled=${locked} onClick=${() => run('preview')}>Preview experiment</button>
              <button class="primary" disabled=${locked || !preview} onClick=${() => run('start')}>Start experiment</button>
            </div>`}
        <//>
        <${ExperimentStatus} ...${status} reportError=${reportError} refresh=${refresh}/>
      </div>
    </div>
  </div>`;
}
