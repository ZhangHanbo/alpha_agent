import { html, EMPTY, compact, statusName } from '../api.js';
import { Empty } from '../components/panel.js';
import { Pill } from '../components/pill.js';
import { Verdicts } from '../components/verdicts.js';

export function Receipt({ receipt, call }) {
  if (!receipt) return html`<${Empty}>Select a completed turn.<//>`;
  const execution = receipt.execution ?? EMPTY;
  const verification = receipt.verification ?? EMPTY;
  const controls = execution.controls ?? receipt.controls;
  return html`<div class="receipt">
    <div class="receipt-title"><strong>${call?.tool ?? 'Receipt'}</strong><${Pill} tone=${receipt.status}>${statusName(receipt.status)}<//></div>
    ${receipt.reason && html`<p class="muted">${statusName(receipt.reason)}</p>`}
    ${call?.args && html`<details><summary>Arguments</summary><pre>${compact(call.args)}</pre></details>`}
    <${Verdicts} verdicts=${receipt.verdicts}/>
    <dl class="facts"><div><dt>Controls used</dt><dd>${controls ?? '—'}</dd></div>
      <div><dt>Stop reason</dt><dd>${execution.stop ? statusName(execution.stop) : '—'}</dd></div>
      <div><dt>Verification</dt><dd>${statusName(verification.verdict)}</dd></div></dl>
    ${receipt.proposal && html`<details open><summary>Planned motion</summary><pre>${compact(receipt.proposal.plan)}</pre></details>`}
    ${verification.checks?.length ? html`<ul class="checks">${verification.checks.map((check) => html`<li>
      ${check.predicate}<${Pill} tone=${check.result}>${statusName(check.result)}<//></li>`)}</ul>` : null}
    ${verification.hypotheses?.length ? html`<p class="muted">Hypotheses · ${verification.hypotheses.join(', ')}</p>` : null}
    ${execution.interventions?.length ? html`<details><summary>Native supervisor</summary><pre>${compact(execution.interventions)}</pre></details>` : null}
  </div>`;
}
