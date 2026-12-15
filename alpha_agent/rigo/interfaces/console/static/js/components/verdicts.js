import { html, statusName } from '../api.js';
import { Empty } from '../components/panel.js';
import { Pill } from '../components/pill.js';

export function Verdicts({ verdicts = [] }) {
  if (!verdicts.length) return html`<${Empty}>No verifier layers recorded.<//>`;
  return html`<ol class="verdict-list">${verdicts.map((item) => html`<li>
    <span>${statusName(item.layer)}</span><small>${statusName(item.reason ?? '')}</small>
    <${Pill} tone=${item.decision}>${statusName(item.decision)}<//>
  </li>`)}</ol>`;
}
