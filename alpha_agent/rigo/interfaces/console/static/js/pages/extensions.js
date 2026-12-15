import { useEffect, useState } from '../../vendor/preact-hooks.js';
import { html, api, statusName } from '../api.js';
import { Panel, Empty } from '../components/panel.js';
import { Pill } from '../components/pill.js';

export function Extensions({ reportError }) {
  const [catalog, setCatalog] = useState(null);
  const [working, setWorking] = useState('');
  const [revision, setRevision] = useState(0);
  useEffect(() => {
    let active = true;
    setCatalog(null);
    api('/api/plugins').then((value) => { if (active) setCatalog(value); })
      .catch((error) => { if (active) reportError(error); });
    return () => { active = false; };
  }, [revision]);
  const toggle = ({ id, digest, enabled }) => {
    setWorking(id);
    api('/api/plugins/enable', { id, digest, enabled: !enabled })
      .then(setCatalog).catch(reportError).finally(() => setWorking(''));
  };
  return html`<div class="extensions-page">
    <div class="page-title"><div><h1>Extensions</h1>
      <p>Review the version, permissions and digest before enabling local code.</p></div>
      <button class="secondary" disabled=${!!working} onClick=${() => setRevision(revision + 1)}>Refresh</button>
    </div>
    ${catalog?.errors.map((error) => html`<p class="error-banner" role="alert">${error}</p>`)}
    ${!catalog ? html`<${Empty}>Loading extensions…<//>` : !catalog.plugins.length
      ? html`<${Empty}>No extensions discovered. Register a local extension and refresh.<//>`
      : html`<div class="extension-grid">${catalog.plugins.map((plugin) => html`
        <${Panel} key=${plugin.id} title=${plugin.label ?? plugin.id} action=${html`
          <${Pill} tone=${!plugin.available ? 'ask' : plugin.enabled ? 'ok' : ''}>
            ${!plugin.available ? 'Unavailable' : plugin.enabled ? 'Enabled' : 'Disabled'}<//>`}>
          <dl class="facts grid">
            <div><dt>Identifier</dt><dd>${plugin.id}</dd></div>
            <div><dt>Type</dt><dd>${statusName(plugin.kind)}</dd></div>
            <div><dt>Version</dt><dd>${plugin.version}</dd></div>
            <div><dt>Contract</dt><dd>${plugin.contract}</dd></div>
          </dl>
          <div class="permission-row"><span>Permissions</span>
            ${plugin.permissions?.length ? plugin.permissions.map((permission) => html`<${Pill}>${permission}<//>`) : 'None declared'}
          </div>
          <p class="plugin-list"><span class="muted">Backends</span> ${plugin.backends?.join(', ') || 'Not specified'}</p>
          <p class="plugin-list"><span class="muted">Tools</span> ${plugin.tools?.join(', ') || 'None declared'}</p>
          <span class="muted">Digest</span><code class="digest">${plugin.digest}</code>
          ${plugin.detail && plugin.detail !== 'Enabled' && html`<p class="launch-notice">${plugin.detail}</p>`}
          <button class=${plugin.enabled ? 'secondary' : 'primary'} disabled=${!!working || (!plugin.enabled && !plugin.available)}
            onClick=${() => toggle(plugin)}>${working === plugin.id ? 'Updating…' : plugin.enabled ? 'Disable' : 'Enable'}</button>
        <//>`)}</div>`}
  </div>`;
}
