import { useEffect, useState } from '../../vendor/preact-hooks.js';
import { html, compact } from '../api.js';
import { Pill } from '../components/pill.js';
import { Verdicts } from '../components/verdicts.js';

export function Approval({ value, command, evaluator, reportError, disabled }) {
  const [editing, setEditing] = useState(false);
  const [args, setArgs] = useState('');
  const request = value?.call?.request_id;
  const [now, setNow] = useState(Date.now);
  useEffect(() => {
    if (!value?.deadline_ms) return;
    const timer = setInterval(() => setNow(Date.now()), 250);
    return () => clearInterval(timer);
  }, [value?.deadline_ms]);
  useEffect(() => { setEditing(false); setArgs(value?.call ? compact(value.call.args) : ''); }, [request]);
  if (!value) return null;
  const remaining = Math.max(0, Math.ceil((value.deadline_ms - now) / 1000));
  const locked = disabled || remaining === 0;
  const send = (kind) => {
    try { command({ kind, request_id: request, evaluator_view: evaluator, ...(kind === 'edit' ? { args: JSON.parse(args) } : {}) }); }
    catch (error) { reportError(error); }
  };
  return html`<div class="approval"><div class="receipt-title" role="status"><strong>${value.call.tool}</strong><${Pill} tone="ask">Awaiting approval<//></div>
    <small>Request <code>${request}</code></small>
    ${value.deadline_ms && html`<span role="timer">${remaining > 0 ? `${remaining} s until automatic denial` : 'Approval expired'}</span>`}
    <div><strong>Proposed arguments</strong><pre>${compact(value.call.args)}</pre></div>
    <${Verdicts} verdicts=${value.verdicts}/>
    ${Object.keys(value.plan ?? {}).length ? html`<details><summary>Plan</summary><pre>${compact(value.plan)}</pre></details>` : null}
    ${editing ? html`<label>Edited arguments<textarea value=${args} rows="6" onInput=${(event) => setArgs(event.currentTarget.value)}></textarea></label>` : null}
    <div class="form-actions"><button disabled=${locked} class="primary" onClick=${() => send(editing ? 'edit' : 'approve')}>${editing ? 'Submit edit' : 'Approve'}</button>
      <button disabled=${locked} class="secondary" onClick=${() => setEditing(!editing)}>${editing ? 'Cancel edit' : 'Edit'}</button>
      <button disabled=${locked} class="danger" onClick=${() => send('deny')}>Deny</button></div></div>`;
}
