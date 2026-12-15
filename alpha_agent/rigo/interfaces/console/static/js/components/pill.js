import { html } from '../api.js';

export function Pill({ children, tone }) {
  return html`<span class=${`pill ${tone ?? ''}`}>${children}</span>`;
}
