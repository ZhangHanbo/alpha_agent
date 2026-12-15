import { useEffect, useState } from '../../vendor/preact-hooks.js';
import { html, api, compact, query, statusName } from '../api.js';
import { Panel, Empty } from '../components/panel.js';
import { Pill } from '../components/pill.js';

export function comparisonReason(pair) {
  return [
    pair.differences?.length && 'Different ' + pair.differences.join(', '),
    pair.missing?.length && 'Missing ' + pair.missing.join(', '),
  ].filter(Boolean).join(' · ') || 'No matching provenance';
}

export function Runs({ openEpisode, reportError, initialRun }) {
  const [runs, setRuns] = useState([]);
  const [run, setRun] = useState(initialRun ?? '');
  const [details, setDetails] = useState(null);
  const [filter, setFilter] = useState('');
  const [filterKind, setFilterKind] = useState('all');
  const [other, setOther] = useState('');
  const [revision, setRevision] = useState(0);
  const reload = () => setRevision((value) => value + 1);
  const choose = (name) => { if (name === other) setOther(''); setRun(name); };
  useEffect(() => {
    let active = true;
    api('/api/runs').then((rows) => {
      if (!active) return;
      setRuns(rows);
      const exists = (name) => rows.some((item) => item.run === name);
      setRun((current) => exists(current) ? current : rows[0]?.run ?? '');
      setOther((current) => exists(current) ? current : '');
    }).catch((error) => { if (active) reportError(error); });
    return () => { active = false; };
  }, [revision]);
  const source = run && query('/api/run', { run, ...(other && other !== run ? { compare: other } : {}) });
  useEffect(() => {
    let active = true;
    setDetails(null);
    if (source) api(source).then((value) => { if (active) setDetails({ source, value }); })
      .catch((error) => { if (active) reportError(error); });
    return () => { active = false; };
  }, [source, revision]);
  const current = details?.source === source ? details.value : null;
  const filters = current?.episodes?.filter((row) => {
    const match = !filter || `${row.case_id} ${row.status} ${row.reason ?? ''} ${row.faults?.join(' ') ?? ''} ${row.verdicts?.join(' ') ?? ''}`.toLowerCase().includes(filter.toLowerCase());
    const unscored = row.score?.scored === false;
    return match && (filterKind === 'all' || (filterKind === 'unscored' && unscored)
      || (filterKind === 'success' && !unscored && row.success === true)
      || (filterKind === 'incomplete' && !row.complete) || (filterKind === 'failed' && !unscored && row.success === false));
  }) ?? [];
  const native = current?.summary?.native_success;
  return html`<div class="runs-page">
    <div class="page-title"><div><h1>Runs</h1><p>Open a recording or compare outcomes for matching cases.</p></div>
      <button class="secondary" onClick=${reload}>Refresh</button></div>
    <${Panel} title="Recorded runs">
      ${runs.length ? html`<div class="filter-row"><label>Run <select aria-label="Run" value=${run} onChange=${(event) => choose(event.currentTarget.value)}>
        ${runs.map((row) => html`<option value=${row.run}>${row.run}</option>`)}</select></label>
        <label>Compare with <select value=${other} onChange=${(event) => setOther(event.currentTarget.value)}><option value="">No comparison</option>
          ${runs.filter((row) => row.run !== run).map((row) => html`<option value=${row.run}>${row.run}</option>`)}</select></label>
        <label>Filter <input placeholder="Case, fault, or verdict" value=${filter} onInput=${(event) => setFilter(event.currentTarget.value)}/></label>
        <label>Status <select aria-label="Status" value=${filterKind} onChange=${(event) => setFilterKind(event.currentTarget.value)}>
          <option value="all">All</option><option value="success">Success</option><option value="failed">Failed</option>
          <option value="unscored">Unscored</option><option value="incomplete">Incomplete</option></select></label></div>` : html`<${Empty}>No recordings found in the configured runs directory.<//>`}
      ${native && html`<div class="summary-strip"><span>${native.count} scored</span><span>Native success ${native.rate == null ? '—' : `${(100 * native.rate).toFixed(1)}%`}</span></div>`}
      ${filters.length ? html`<div class="table-scroll"><table><thead><tr><th>Case</th><th>Status</th><th>Native success</th>${other && html`<th>Comparison</th>`}<th></th></tr></thead><tbody>
        ${filters.map((row) => {
          const matched = row.comparison;
          return html`<tr><th scope="row">${row.case_id ?? row.episode}</th><td data-label="Status"><${Pill} tone=${row.status}>${statusName(row.status)}<//></td>
            <td data-label="Native success">${row.score?.scored === false ? 'Unscored' : row.success == null ? '—' : row.success ? 'Yes' : 'No'}</td>
            ${other && html`<td data-label="Comparison">${matched ? html`
              <${Pill} tone=${matched.comparable ? 'ok' : 'ask'}>${matched.comparable ? 'Verified pair' : 'Unverified pair'}<//>
              ${!matched.comparable && html`<details><summary>Why unverified?</summary><div class="muted">${comparisonReason(matched)}</div></details>`}
              <button class="subtle" onClick=${() => openEpisode({ run: other, episode: matched.episode })}>
                ${matched.comparable ? matched.score?.scored === false ? 'Unscored' : matched.success == null ? statusName(matched.status) : matched.success ? 'Success' : 'Failed' : 'Open other'} ↗</button>`
              : row.comparison_error ?? 'No match'}</td>`}
            <td><button class="secondary" onClick=${() => openEpisode({ run, episode: row.episode,
              ...(matched ? { compare: { run: other, ...matched } } : {}) })}>${matched ? matched.comparable ? 'Compare replay' : 'View side by side' : 'Open replay'}</button></td></tr>`;
        })}</tbody></table></div>` : current && !current.missing_cases.length ? html`<${Empty}>No episodes match this view.<//>` : null}
      ${current?.missing_cases?.length ? html`<ul class="missing-cases">${current.missing_cases.map((row) => html`<li>
        <span>${row.case_id}</span><${Pill} tone="failed">Missing episode evidence<//>
        ${row.run_suffix && html`<button class="secondary" onClick=${() => choose(`${run}/${row.run_suffix}`)}>Inspect case</button>`}</li>`)}</ul>` : null}
      ${Object.keys(current?.summary ?? {}).length ? html`<details><summary>Run metrics</summary><pre>${compact(current.summary)}</pre></details>` : null}
    <//>
  </div>`;
}
