import { useEffect, useState } from '../../vendor/preact-hooks.js';
import { api, html } from '../api.js';

const seconds = (v) => v == null ? '—' : v.toFixed(1) + ' s';

export function Deployment({ openEpisode, reportError }) {
  const [state, set] = useState(null);
  const [pending, busy] = useState(false);
  const [choice, choose] = useState('A');
  const refresh = () => api('/api/deployment').then(set).catch(reportError);
  useEffect(() => { refresh(); }, []);
  useEffect(() => {
    if (state?.running) {
      const timer = setTimeout(refresh, 2500);
      return () => clearTimeout(timer);
    }
  }, [state]);
  if (!state) return html`<p role="status">Reading deployment evidence…</p>`;
  const groups = state.groups;
  const row = groups.find(g => g.id === choice);
  const run = async (groups) => {
    busy(true);
    try { await api('/api/deployment/matrix', { groups }); await refresh(); }
    catch (error) { reportError(error); } finally { busy(false); }
  };
  const locked = pending || state.running;
  return html`<section class="deployment-page">
    <div class="deploy-line"><h1>Deployment</h1><button class="secondary" onClick=${refresh}>Refresh evidence</button></div>
    <section class="panel">
      <h2>Franka · Block transfer</h2>
      <p>Two paired development cases per configuration. Select a row to check the component versions.
        Each run makes model requests and records native scores. RSI is frozen.</p>
      ${state.error && html`<p role="alert">${state.error}</p>`}
      ${groups.length > 0 && html`<div class="deploy-table"><table><thead><tr>
        <th>Group</th><th>Harness</th><th>Model profile</th><th>Tools</th><th>Profile</th><th>Latest batch</th>
      </tr></thead><tbody>${groups.map(g => html`<tr key=${g.id}>
        <td><label><input type="radio" name="group" checked=${choice === g.id} onChange=${() => choose(g.id)}/> ${g.id}</label></td>
        <td>${g.harness}</td><td>${g.model}</td><td>${g.tools}</td>
        <td>${g.blocker || 'Configured'}</td><td>
          ${state.latest?.[g.id]?.reason ? html`<details><summary>Blocked</summary>${state.latest[g.id].reason}</details>`
          : state.latest?.[g.id]?.state || '—'}</td></tr>`)}
      </tbody></table></div>
      <details><summary>Group ${choice} · Frozen identities</summary><pre>${JSON.stringify(row?.digests, null, 2)}</pre></details>
      <div class="deploy-line"><button class="primary" disabled=${locked || !!row?.blocker}
        onClick=${() => run(choice)}>Run group ${choice} · 2 episodes</button>
      <button class="secondary" disabled=${locked || groups.some(g => g.blocker)}
        onClick=${() => run('ABCD')}>Run all 8 episodes</button>
      ${state.current && html`<span role="status">${state.running ? 'Running' : 'Last batch'} · ${state.current}</span>`}</div>`}
    </section>
    <section class="panel"><h2>Station evidence</h2>
      <p>Archived read-only checks. No live connection or motion approval is available here.</p>
      ${!state.sessions.length && html`<p>No station reports in the runs directory.</p>`}
      ${state.sessions.map(r => html`<details key=${r.run}><summary>
        ${r.station_kind || 'Unknown'} · ${r.run} · ${r.status} · Command delta ${r.command_rpc_delta ?? 'unknown'}
        · ${new Date(r.ended_s * 1000).toLocaleString()}</summary>
        <p>${r.blocker || r.episodes.length + ' observations recorded'}</p>
        <div class="deploy-table"><table><thead><tr><th>Check</th><th>Expected</th><th>Actual</th><th>Evidence</th></tr></thead>
          <tbody>${r.checks.map(c => html`<tr><td>${c.name}</td><td>${JSON.stringify(c.expected)}</td>
          <td>${JSON.stringify(c.actual)}</td><td>${c.passed ? 'Pass' : c.reason} · ${new Date(c.timestamp_s * 1000).toLocaleTimeString()}</td></tr>`)}</tbody>
        </table></div></details>`)}
    </section>
    ${state.reports.map(r => html`<section class="panel" key=${r.run}><h2>${r.run}</h2>
      <div class="deploy-table"><table><thead><tr><th>Group</th><th>Case</th><th>First decision</th>
      <th>Tokens in / out</th><th>USD</th><th>Controls</th><th>Stop</th><th>Task</th><th>Evidence</th></tr></thead>
      <tbody>${Object.entries(r.groups).flatMap(([key, rows]) => rows.map(t => html`<tr>
        <td>${key}</td><td>${t.case}</td><td>${seconds(t.first_decision_s)}</td>
        <td>${t.input_tokens ?? '—'} / ${t.output_tokens ?? '—'}</td><td>${t.cost_usd ?? '—'}</td>
        <td>${t.controls}</td><td>${t.termination}</td><td>${t.native_score?.success == null ? 'Unscored' : t.native_score.success ? 'Met' : 'Unmet'}</td>
        <td><button class="subtle" onClick=${() => openEpisode({ run: r.run + '/' + key, episode: t.path.split('/').pop() })}>Replay</button>
        <details><summary>Receipts · ${t.tool_calls.length}</summary><pre>${JSON.stringify(t.tool_calls, null, 2)}</pre></details></td></tr>`))}</tbody></table></div>
    </section>`)}
  </section>`;
}
