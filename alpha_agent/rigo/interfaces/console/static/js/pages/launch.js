import { Fragment } from '../../vendor/preact.js';
import { useEffect, useState } from '../../vendor/preact-hooks.js';
import { html, api, compact, query } from '../api.js';
import { Panel } from '../components/panel.js';
import { Pill } from '../components/pill.js';

const LEGACY_LABELS = {
  oracle: 'Oracle teacher', manual: 'Manual', scripted: 'Scripted',
  model: 'Local Model', remote_model: 'SSH Model', codex: 'Codex', claude: 'Claude Code',
};
const MODES = { bounded_auto: 'Bounded auto', supervised: 'Supervised', shadow: 'Shadow', observe: 'Observe' };
const MODEL_STATE = {
  unchecked: 'Connection unchecked', ready: 'Ready', offline: 'Offline', busy: 'Busy',
  identity_mismatch: 'Identity mismatch', unavailable: 'Unavailable',
};
const BUDGETS = [['max_calls', 'Calls'], ['max_controls', 'Controls'], ['max_controls_per_call', 'Controls per call'],
  ['max_wall_s', 'Wall time (s)'], ['risk_budget', 'Risk']];
const splitLabel = (value) => value.replaceAll('_', ' ').replace(/^./, (letter) => letter.toUpperCase());

function preferredTask(tasks, preferred) {
  const ready = tasks.filter((task) => task.status === 'ready');
  return ready.find((task) => task.id === preferred) ?? ready[0] ?? tasks[0];
}

function initialSelection(task) {
  return {
    environment: task?.environment ?? '', task: task?.id ?? '',
    split: task?.splits?.includes('development') ? 'development' : task?.splits?.[0] ?? '',
    method: task?.default_method, profile: task?.default_profile,
    mode: task?.modes?.at(-1), step_mode: task?.step_mode ?? task?.input === 'instruction',
  };
}

function BudgetFields({ budgets, setBudgets }) {
  return html`<details><summary>Episode budgets</summary><div class="form-grid budgets-form">${BUDGETS.map(([name, label]) => html`
    <label>${label}<input type="number" min=${name === 'risk_budget' ? 0 : 1}
      step=${name === 'max_wall_s' || name === 'risk_budget' ? 'any' : 1} placeholder="Use profile default"
      value=${budgets[name] ?? ''} onInput=${(event) => setBudgets({ ...budgets, [name]: event.currentTarget.value })}/></label>`)}
  </div></details>`;
}

function ModelPicker({ model, profiles, choose, check, checking }) {
  return html`<div class="model-choice">
    <label>Model profile<select aria-label="Model profile" value=${model?.id ?? ''} onChange=${(event) => choose(event.currentTarget.value)}>
      ${profiles.map((row) => html`<option value=${row.id}>${row.label}${row.stage ? ` · ${row.stage.toUpperCase()}` : ''}</option>`)}
    </select></label>
    ${model && html`<div class="model-status" role="status">
      <${Pill} tone=${model.status === 'ready' ? 'ok' : model.status}>${checking ? 'Checking connection…' : MODEL_STATE[model.status]}<//>
      ${model.method === 'remote_model' && html`<button type="button" class="secondary" disabled=${checking}
        onClick=${check}>Check connection</button>`}
      ${model.detail && html`<small>${model.detail}</small>`}
    </div>`}
  </div>`;
}

function MethodFields({ fields, values, change }) {
  return html`<div class="form-grid">${Object.entries(fields).map(([name, field]) => {
    const value = values[name] ?? field.default;
    const label = field.label || splitLabel(name);
    if (field.type === 'boolean') return html`<label key=${name} class="toggle">
      <input type="checkbox" checked=${!!value} onChange=${(event) => change(name, event.currentTarget.checked)}/>${label}</label>`;
    const numeric = field.type === 'integer' || field.type === 'number';
    return html`<label key=${name}>${label}<input type=${numeric ? 'number' : 'text'} value=${value ?? ''}
      step=${field.type === 'integer' ? '1' : 'any'} min=${field.minimum} max=${field.maximum}
      onInput=${(event) => change(name, event.currentTarget.value)}/></label>`;
  })}</div>`;
}

export function Launch({ onLaunch, reportError, editing, add, cancel, pending }) {
  const [catalog, setCatalog] = useState(null);
  const [selection, setSelection] = useState(editing ?? {});
  const [cases, setCases] = useState({ key: '', rows: [] });
  const [instruction, setInstruction] = useState(editing?.instruction ?? '');
  const [budgets, setBudgets] = useState(editing?.budgets ?? {});
  const [settings, setSettings] = useState(editing?.settings ?? {});
  const [working, setWorking] = useState(false);
  const [checking, setChecking] = useState(false);
  const [copied, setCopied] = useState(false);
  useEffect(() => {
    let active = true;
    api('/api/launch/catalog').then((data) => {
      if (!active) return;
      setCatalog(data);
      if (!editing) {
        const task = preferredTask(data.environments.flatMap((item) => item.tasks), 'alphagym_relay_v2');
        setSelection(initialSelection(task));
        setSettings(task?.default_settings ?? {});
      }
    }).catch((error) => { if (active) reportError(error); });
    return () => { active = false; };
  }, []);

  const environment = catalog?.environments.find((row) => row.id === selection.environment);
  const task = environment?.tasks.find((row) => row.id === selection.task);
  const opening = task?.input === 'instruction';
  const preset = selection.preset ?? task?.presets?.[0]?.id;
  const caseKey = `${task?.id}/${selection.split}`;
  useEffect(() => {
    if (!task || opening || task.status !== 'ready' || !selection.split) return;
    let active = true;
    const path = query(`/api/launch/tasks/${encodeURIComponent(task.id)}/cases`, { split: selection.split });
    api(path).then((rows) => { if (active) setCases({ key: caseKey, rows }); })
      .catch((error) => { if (active) { setCases({ key: caseKey, rows: [] }); reportError(error); } });
    return () => { active = false; };
  }, [caseKey, opening, task?.status]);

  const rows = cases.key === caseKey ? cases.rows : [];
  const selectedCase = rows.find((row) => row.id === selection.case_id) ?? rows[0];
  const methods = selectedCase?.methods ?? task?.methods ?? [];
  const preferred = [selection.method, task?.default_method, 'oracle', 'manual'].find((key) => methods.includes(key));
  const method = preferred ?? methods[0];
  const metadata = (id) => catalog?.methods?.find((row) => row.id === id);
  const descriptor = metadata(method);
  const fields = descriptor?.settings ?? {};
  const options = Object.fromEntries(Object.entries(fields).flatMap(([key, field]) => {
    const value = settings[key] ?? field.default;
    if (value == null || (value === '' && field.type !== 'string')) return [];
    return [[key, ['integer', 'number'].includes(field.type) ? Number(value) : value]];
  }));
  const mode = task?.modes?.includes(selection.mode) ? selection.mode : task?.modes?.at(-1);
  const usesModel = method === 'model' || method === 'remote_model' || !!descriptor?.profiles?.length;
  const profiles = descriptor?.profiles?.length ? descriptor.profiles.map((row) => ({ method, status: 'ready', ...row }))
    : (catalog?.models ?? []).filter((row) => row.method === method);
  if (method === 'model' && task?.task_model) profiles.unshift({ id: '', label: 'Task model', method, status: 'ready' });
  const model = profiles.find((row) => row.id === selection.profile) ?? profiles[0];
  const instructionLength = Array.from(instruction.trim()).length;
  const canCopy = task?.status === 'ready' && methods.includes(method) && (!usesModel || model)
    && (opening ? preset && instructionLength > 0 && instructionLength <= 4000 : selectedCase);
  const modelReady = !usesModel || model?.status === 'ready' || model?.status === 'unchecked';
  const update = (key, value) => {
    const next = { ...selection, [key]: value };
    if (key === 'method') { delete next.profile; setSettings({}); }
    if (key === 'split') delete next.case_id;
    setSelection(next); setCopied(false);
  };
  const disabledReason = ['manual', 'external'].includes(descriptor?.kind) || ['manual', 'codex', 'claude'].includes(method)
    ? 'Choose an automatic method for an experiment.'
    : selection.step_mode || mode === 'supervised' ? 'Choose a mode without supervision and turn off step approvals.' : '';
  const canSubmit = canCopy && modelReady && !working && !checking && !pending && (!add || !disabledReason);

  const payload = () => ({
    environment: task.environment, task: task.id, method, mode, step_mode: selection.step_mode,
    ...(task.task_digest ? { task_digest: task.task_digest } : {}),
    ...(descriptor?.digest ? { digest: descriptor.digest } : {}),
    ...(Object.keys(options).length ? { settings: options } : {}),
    ...(opening ? { preset, instruction } : { case_id: selectedCase.id, split: selection.split }),
    ...(usesModel && model?.id ? { profile: model.id } : {}),
    budgets: Object.fromEntries(Object.entries(budgets).filter(([, value]) => value !== '').map(([name, value]) => [name, Number(value)])),
  });
  const start = (event) => {
    event.preventDefault();
    if (!canSubmit) return;
    if (add) return add(payload());
    setWorking(true);
    api('/api/live', payload()).then(onLaunch).catch(reportError).finally(() => setWorking(false));
  };
  const copy = () => api('/api/config/resolve', payload()).then((value) => navigator.clipboard.writeText(compact(value)))
    .then(() => { setCopied(true); }).catch(reportError);
  const check = () => {
    setChecking(true);
    api(query('/api/launch/catalog', { check_model: model.id })).then(setCatalog).catch(reportError)
      .finally(() => setChecking(false));
  };
  const chooseTask = (task) => { setSelection(initialSelection(task)); setBudgets({}); setSettings(task?.default_settings ?? {}); setInstruction(''); setCopied(false); };

  return html`<div class="launch-page">
    <${Panel} title=${editing ? "Edit selection" : "Episode configuration"}>
      <form onSubmit=${start} class="launch-form">
        <div class="form-grid">
          <label>Environment<select aria-label="Environment" value=${environment?.id ?? ''} disabled=${working}
            onChange=${(event) => chooseTask(preferredTask(catalog.environments.find((row) => row.id === event.currentTarget.value).tasks, 'alphagym_relay_v2'))}>
            ${catalog?.environments.map((row) => html`<option value=${row.id}>${row.label}</option>`)}
          </select></label>
          <label>Task<select aria-label="Task" value=${task?.id ?? ''} disabled=${working}
            onChange=${(event) => chooseTask(environment.tasks.find((row) => row.id === event.currentTarget.value))}>
            ${environment?.tasks.map((row) => html`<option value=${row.id}>${row.label}${row.status !== 'ready' ? ' · unavailable' : ''}</option>`)}
          </select></label>
          ${task?.status === 'ready' && (opening ? html`<label>Scene preset<select aria-label="Scene preset" value=${preset}
            onChange=${(event) => update('preset', event.currentTarget.value)}>
            ${task.presets.map((row) => html`<option value=${row.id}>${row.label}</option>`)}
          </select></label>` : html`<${Fragment}>
            <label>Split<select aria-label="Split" value=${selection.split} onChange=${(event) => update('split', event.currentTarget.value)}>
              ${task.splits.map((split) => html`<option value=${split}>${splitLabel(split)}</option>`)}
            </select></label>
            <label>Case<select aria-label="Case" value=${selectedCase?.id ?? ''} onChange=${(event) => update('case_id', event.currentTarget.value)}>
              ${rows.length ? rows.map((row) => html`<option value=${row.id}>${row.label}</option>`)
                : html`<option value="">${cases.key === caseKey ? 'No matching cases' : 'Loading cases…'}</option>`}
            </select></label>
          <//>`)}
          ${task?.status === 'ready' && html`<${Fragment}>
            <label>Method<select aria-label="Method" value=${method} onChange=${(event) => update('method', event.currentTarget.value)}>
              ${methods.map((key) => html`<option value=${key}>${metadata(key)?.label ?? LEGACY_LABELS[key] ?? splitLabel(key)}</option>`)}
            </select></label>
            <label>Autonomy<select aria-label="Autonomy" value=${mode} onChange=${(event) => update('mode', event.currentTarget.value)}>
              ${Object.entries(MODES).filter(([key]) => task.modes.includes(key)).map(([key, label]) => html`<option value=${key}>${label}</option>`)}
            </select></label>
          <//>`}
        </div>
        ${task?.detail && html`<p class="launch-notice" role="status">${task.detail}</p>`}
        ${opening && task?.status === 'ready' && html`<label>Instruction
          <textarea aria-label="Instruction" class="task-instruction" rows="4" required value=${instruction}
            placeholder="Move the front-left blue block into the left target zone."
            onInput=${(event) => { setInstruction(event.currentTarget.value); setCopied(false); }}/>
          ${instructionLength > 4000 && html`<span role="alert">Use 4,000 characters or fewer.</span>`}
        </label>`}
        ${Object.keys(fields).length > 0 && html`<${MethodFields} key=${method} fields=${fields} values=${settings}
          change=${(field, value) => { setSettings({ ...settings, [field]: value }); setCopied(false); }}/>`}
        ${usesModel && html`<${ModelPicker} model=${model} profiles=${profiles} choose=${(id) => update('profile', id)}
          check=${check} checking=${checking}/>`}
        ${task?.status === 'ready' && html`<${Fragment}>
          <label class="toggle"><input type="checkbox" checked=${selection.step_mode}
            onChange=${(event) => update('step_mode', event.currentTarget.checked)}/> Approve commits one at a time</label>
          ${task.faults && html`<p class="muted">The selected case defines which faults are scheduled.</p>`}
          <${BudgetFields} budgets=${budgets} setBudgets=${(values) => { setBudgets(values); setCopied(false); }}/><//>`}
        ${add && disabledReason && html`<p class="launch-notice" role="status">${disabledReason}</p>`}
        <div class="form-actions">
          <button type="submit" class="primary" disabled=${!canSubmit}>${add ? editing ? 'Save selection' : 'Add to queue' : working ? 'Starting…' : 'Start episode'}</button>
          ${editing && html`<button type="button" class="subtle" onClick=${cancel}>Cancel edit</button>`}
          <button type="button" class="secondary" disabled=${!canCopy || working} onClick=${copy}>${copied ? 'Copied' : 'Copy launch config'}</button>
        </div>
      </form>
    <//>
  </div>`;
}
