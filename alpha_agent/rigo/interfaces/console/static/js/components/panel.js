import { html } from '../api.js';

export function Panel({ title, action, children, className = '' }) {
  return html`<section class=${`panel ${className}`}>
    <div class="panel-heading"><h2>${title}</h2>${action}</div>${children}
  </section>`;
}

export function Empty({ children }) {
  return html`<div class="empty">${children}</div>`;
}
