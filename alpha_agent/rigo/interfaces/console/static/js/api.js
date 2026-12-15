import { h } from '../vendor/preact.js';
import htm from '../vendor/htm.js';

export const html = htm.bind(h);
export const EMPTY = {};
export const statusName = (value) => (value ?? 'unknown').replaceAll('_', ' ');
export const compact = (value) => JSON.stringify(value, null, 2);
export const query = (path, values) => `${path}?${new URLSearchParams(values)}`;

export async function api(path, body, { method = 'POST' } = {}) {
  const response = await fetch(path, body === undefined ? undefined : {
    method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  });
  const value = await response.json();
  if (!response.ok) {
    const error = new Error(value.error ?? `Request failed (${response.status})`);
    error.status = response.status;
    throw error;
  }
  return value;
}
