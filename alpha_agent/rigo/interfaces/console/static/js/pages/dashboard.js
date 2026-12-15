import { useEffect, useState } from '../../vendor/preact-hooks.js';
import { html, api, statusName } from '../api.js';
import { Panel } from '../components/panel.js';
import { Pill } from '../components/pill.js';
import { terminal } from '../live-feed.js';
import { ExperimentStatus } from './experiments.js';
import { Launch } from './launch.js';

export function useActivity(watching, reportError) {
  const [revision, setRevision] = useState(0);
  const [sessions, setSessions] = useState([]);
  const [jobs, setJobs] = useState([]);
  useEffect(() => {
    if (!watching) return;
    let active = true, timer;
    async function load(path, update) {
      try {
        const value = await api(path);
        if (active && Array.isArray(value)) update(value);
      } catch (error) { if (active) reportError(error); }
    }
    async function refresh() {
      await Promise.all([load('/api/live', setSessions), load('/api/experiments', setJobs)]);
      if (active) timer = setTimeout(refresh, 3500);
    }
    refresh();
    return () => { active = false; clearTimeout(timer); };
  }, [revision, watching]);
  return { sessions, jobs, refresh: () => setRevision((value) => value + 1) };
}

export function Sessions({ sessions, attach, openEpisode, refresh }) {
  const active = sessions.filter((row) => !terminal(row));
  const recent = sessions.filter(terminal).slice(0, 3);
  return html`<${Panel} title="Live sessions" action=${html`
    <button type="button" class="subtle" onClick=${refresh}>Refresh</button>`}>
    ${active.length === 0 && html`<p class="muted">No sessions running.</p>`}
    <ul class="activity">${active.map((row) => html`<li key=${row.id}>
      <div class="activity-line"><strong>${row.case_id ?? row.run}</strong>
        <${Pill} tone=${row.stage}>${statusName(row.stage)}<//></div>
      <div class="activity-line"><span>${statusName(row.driver)} · ${row.run}</span>
        <button class="secondary" onClick=${() => attach(row.id)}>Reattach</button></div>
    </li>`)}</ul>
    ${recent.length > 0 && html`<h3>Recently finished</h3><ul class="activity">${recent.map((row) => html`<li>
      <div class="activity-line"><span>${row.case_id ?? row.run} · ${statusName(row.driver)}</span>
        <button class="subtle" onClick=${() => openEpisode(row)}>Replay</button></div>
      ${row.error && html`<p class="muted">${row.error}</p>`}
    </li>`)}</ul>`}
  <//>`;
}

export function Dashboard({ onLaunch, reportError, openRun, ...activity }) {
  const [runs, setRuns] = useState(null);
  useEffect(() => {
    let active = true;
    api('/api/runs').then((rows) => { if (active) setRuns(rows); }).catch((error) => { if (active) reportError(error); });
    return () => { active = false; };
  }, []);
  return html`<div class="dashboard">
    <div class="page-title"><div><h1>Launch episode</h1><p>Set up a simulator run or resume an active session.</p></div></div>
    <div class="dashboard-grid">
      <${Launch} onLaunch=${onLaunch} reportError=${reportError}/>
      <div class="column">
        <${Sessions} ...${activity}/>
        ${activity.jobs.length > 0 && html`<${ExperimentStatus} ...${activity} reportError=${reportError}/>`}
        <${Panel} title="Recent runs">
          ${!runs || !runs.length ? html`<p class="muted">${!runs ? 'Reading recordings…' : 'No recordings yet.'}</p>` : html`
            <ul class="activity">${runs.slice(0, 5).map((row) => html`<li class="activity-line" key=${row.run}>
              <button class="subtle recent-run" onClick=${() => openRun(row.run)}>${row.run}</button>
              <small>${row.episodes} ${row.episodes === 1 ? 'episode' : 'episodes'}</small>
            </li>`)}</ul>`}
        <//>
      </div>
    </div>
  </div>`;
}
