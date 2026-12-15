import { html, compact, statusName } from '../api.js';
import { Empty } from '../components/panel.js';
import { EventKind } from '../events.js';

const families = new Set([EventKind.AGENT_MESSAGE, EventKind.FAULT_INJECTED, EventKind.INFRA_ERROR,
  EventKind.OPERATOR_NOTE, EventKind.KERNEL_INTERVENTION].map((kind) => kind.split('.')[0]));

export function EventList({ events, legacy }) {
  const lines = events.filter((event) => event.kind?.startsWith(EventKind.EXECUTION_ENDED)
    || families.has(event.kind?.split('.')[0]));
  if (!lines.length && !legacy?.length) return html`<${Empty}>No agent or operator events recorded.<//>`;
  return html`<ol class="event-list">${[...lines, ...(legacy ?? [])].map((event) => {
    const payload = event.payload ?? event;
    const message = payload.text ?? payload.message ?? payload.reason ?? payload.tool ?? payload.error;
    return html`<li><div><span>${statusName(event.kind ?? event.type)}</span>
      ${event.sim_time_s != null && html`<small>${event.sim_time_s.toFixed(2)} s</small>`}</div>
      ${message && html`<p>${typeof message === 'string' ? message : JSON.stringify(message)}</p>`}
      ${event.payload && !message && html`<details><summary>Payload</summary><pre>${compact(payload)}</pre></details>`}</li>`;
  })}</ol>`;
}
