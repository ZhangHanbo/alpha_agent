import { render } from '../vendor/preact.js';
import { useEffect, useRef, useState } from '../vendor/preact-hooks.js';
import { html, api } from './api.js';
import { Dashboard, Sessions, useActivity } from './pages/dashboard.js';
import { Deployment } from './pages/deployment.js';
import { Experiments } from './pages/experiments.js';
import { Extensions } from './pages/extensions.js';
import { Live } from './pages/live.js';
import { Runs } from './pages/runs.js';
import { Replay } from './pages/replay.js';

const pages = ['Launch', 'Live', 'Experiments', 'Runs', 'Replay', 'Deployment', 'Extensions'];
const liveId = () => /^#live\/([\w-]+)$/.exec(location.hash)?.[1];

function App() {
  const [page, setPage] = useState(liveId() ? 'Live' : 'Launch');
  const [live, setLive] = useState(null);
  const [selection, setSelection] = useState(null);
  const [initialRun, setInitialRun] = useState(null);
  const [queue, setQueue] = useState([]);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(!!liveId());
  const request = useRef(0);
  const reportError = (value) => setError(value?.message ?? String(value));
  const activity = useActivity(page === 'Launch' || page === 'Experiments' || (page === 'Live' && !live), reportError);
  const navigate = (target, id = live?.id) => {
    request.current++;
    setLoading(false);
    setError('');
    setPage(target);
    history.replaceState(null, '', target === 'Live' && id ? '#live/' + id : location.pathname);
  };
  const openRun = (run) => { setInitialRun(run); navigate('Runs'); };
  const openEpisode = (value) => { setSelection(value); navigate('Replay'); };
  const showLive = (value) => { setLive(value); navigate('Live', value.id); };
  const attach = async (id) => {
    const index = ++request.current;
    setLoading(true);
    try {
      const value = await api('/api/live/' + encodeURIComponent(id));
      if (index === request.current) showLive(value);
    } catch (error) {
      if (index === request.current) { setLoading(false); reportError(error); }
    }
  };
  useEffect(() => { if (liveId()) attach(liveId()); }, []);
  const controls = { ...activity, attach, openEpisode };
  return html`<header class="topbar"><a class="wordmark" href="/" aria-label="Rigo Console home"
      onClick=${(event) => { event.preventDefault(); navigate('Launch'); }}>
      <span class="wordmark-dot"></span>Rigo<span>Console</span></a>
    <nav aria-label="Console pages">${pages.map((name) => html`<button key=${name}
      aria-current=${page === name ? 'page' : undefined} class=${page === name ? 'active' : ''}
      onClick=${() => name === 'Runs' ? openRun(null) : navigate(name)}>${name}</button>`)}</nav>
    <span class="local"><i></i> Local simulator</span></header><main>
    ${error && html`<div class="error-banner" role="alert"><span>${error}</span><button class="subtle" onClick=${() => setError('')}>Dismiss</button></div>`}
    ${page === 'Launch' && html`<${Dashboard} ...${controls} onLaunch=${showLive} openRun=${openRun} reportError=${reportError}/>`}
    ${page === 'Live' && (live ? html`<${Live} key=${live.id} initial=${live} live=${live} setLive=${setLive}
      openEpisode=${openEpisode} reportError=${reportError}/>` : loading ? html`<p role="status">Reattaching…</p>` : html`<${Sessions} ...${controls}/>`)}
    ${page === 'Experiments' && html`<${Experiments} ...${controls} queue=${queue} setQueue=${setQueue} reportError=${reportError}/>`}
    ${page === 'Deployment' && html`<${Deployment} openEpisode=${openEpisode} reportError=${reportError}/>`}
    ${page === 'Extensions' && html`<${Extensions} reportError=${reportError}/>`}
    ${page === 'Runs' && html`<${Runs} initialRun=${initialRun} openEpisode=${openEpisode} reportError=${reportError}/>`}
    ${page === 'Replay' && html`<${Replay} selection=${selection} setSelection=${() => openRun(selection?.run)} reportError=${reportError}/>`}
  </main>`;
}

render(html`<${App}/>`, document.getElementById('app'));
