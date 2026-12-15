import { useState } from '../../vendor/preact-hooks.js';
import { html, EMPTY, statusName } from '../api.js';
import { Empty } from '../components/panel.js';

function argumentValue(value, schema) {
  if (schema.type === 'number' || schema.type === 'integer') {
    const number = Number(value);
    if (!Number.isFinite(number) || (schema.type === 'integer' && !Number.isInteger(number))) throw new Error('Enter a valid number.');
    return number;
  }
  if (schema.type === 'boolean') return value === 'true';
  if (schema.type === 'array' || schema.type === 'object' || /^[\[{]/.test(value)) return JSON.parse(value);
  return value;
}

export function toolProperties(tool, args) {
  const parameters = tool?.parameters ?? EMPTY;
  const base = parameters.properties ?? EMPTY;
  const selected = parameters.oneOf?.find((variant) => variant.properties?.arm?.const === args.arm && args.arm);
  if (!selected) return base;
  return { ...base, ...selected.properties, arm: base.arm };
}

export function Manual({ context, selection, setSelection, clearTarget, args, setArgs, preview, setPreview, command, reportError }) {
  const [decision, setDecision] = useState('');
  const [expectation, setExpectation] = useState('');
  const [note, setNote] = useState('');
  const tool = context.tools?.find((item) => item.name === selection) ?? context.tools?.[0];
  const properties = toolProperties(tool, args);
  const compile = () => {
    const result = {};
    for (const [name, schema] of Object.entries(properties)) {
      if (schema.const !== undefined) {
        result[name] = schema.const;
        continue;
      }
      const value = args[name] ?? '';
      if (!value) {
        if (tool.parameters.required?.includes(name)) throw new Error(`Enter ${statusName(name)}.`);
        continue;
      }
      result[name] = argumentValue(value, schema);
    }
    return result;
  };
  const update = (name, value) => {
    const next = { ...args, [name]: value };
    if (['camera', 'target', 'pixel', 'mask_id'].includes(name)) clearTarget();
    if (name === 'camera') { delete next.pixel; delete next.mask_id; }
    if (name === 'arm') {
      const allowed = toolProperties(tool, next).target?.enum;
      if (allowed && !allowed.includes(next.target)) delete next.target;
    }
    setArgs(next); setPreview(null);
  };
  const submit = (phase) => {
    try {
      const call = { tool: tool.name, args: compile(), phase, observation_id: context.observation.id };
      if (decision || expectation || note) {
        call.intent = { decision: decision || (phase === 'preview' ? 'gather' : 'execute'),
          expectation: expectation ? JSON.parse(expectation) : [], ...(note ? { note } : {}) };
      }
      if (phase === 'commit' && preview?.observation === call.observation_id
          && context.last_receipt?.proposal?.proposal_id && context.last_receipt?.status === 'ok') {
        call.proposal_id = context.last_receipt.proposal.proposal_id;
      }
      command({ kind: 'dispatch', call });
      setPreview(phase === 'preview' ? { observation: call.observation_id } : null);
    } catch (error) { reportError(error); }
  };
  if (!tool) return html`<${Empty}>The session has no available tools.<//>`;
  const mask = context.last_receipt?.claims?.filter((item) => item.kind === 'mask').map((item) => item.value) ?? [];
  return html`<div class="manual-form"><label>Tool<select aria-label="Tool" value=${tool.name} onChange=${(event) => {
      setSelection(event.currentTarget.value); setArgs({}); setPreview(null);
    }}>${context.tools.map((item) => html`<option value=${item.name}>${item.name} · ${statusName(item.effect)}</option>`)}</select></label>
    <p class="muted">${tool.description}</p>
    <div class="tool-fields">${Object.entries(properties).map(([name, schema]) => {
      const required = tool.parameters.required?.includes(name);
      const choices = schema.enum ?? (schema.type === 'boolean' ? ['true', 'false'] : null);
      const title = `${statusName(name)}${required ? ' *' : ''}`;
      if (schema.const !== undefined) {
        const fixed = typeof schema.const === 'object' ? JSON.stringify(schema.const) : String(schema.const);
        return html`<label key=${name}>${title}<input aria-label=${statusName(name)} value=${fixed} readonly/></label>`;
      }
      return html`<label key=${name}>${title}${choices ? html`<select aria-label=${statusName(name)} value=${args[name] ?? ''} onChange=${(event) => update(name, event.currentTarget.value)}>
          <option value="">Select ${statusName(name)}</option>${choices.map((choice) => html`<option value=${choice}>${choice}</option>`)}</select>` : html`
          <input type=${['number', 'integer'].includes(schema.type) ? 'number' : 'text'}
            aria-label=${statusName(name)}
            step=${schema.type === 'integer' ? 1 : 'any'} min=${schema.minimum} max=${schema.maximum}
            placeholder=${schema.type === 'array' ? '[x, y, z]' : name === 'target' ? 'Target reference or camera pixel' : ''}
            value=${args[name] ?? ''} onInput=${(event) => update(name, event.currentTarget.value)}/>`}</label>`;
    })}</div>
    ${mask.length && 'mask_id' in properties ? html`<div class="tool-row">${mask.map((item) => html`
      <button class="secondary" type="button" onClick=${() => {
        const next = { ...args, camera: context.last_call?.args?.camera ?? args.camera, mask_id: item.mask_id };
        delete next.pixel; clearTarget(); setArgs(next); setPreview(null);
      }}>${item.mask_id}</button>`)}</div>` : null}
    <details><summary>Intent and expectations</summary><div class="tool-fields">
      <label>Decision<select value=${decision} onChange=${(event) => setDecision(event.currentTarget.value)}><option value="">Infer from call</option>
        ${['execute', 'gather', 'switch', 'recover', 'finish', 'escalate'].map((name) => html`<option value=${name}>${name}</option>`)}</select></label>
      <label>Expectations<textarea placeholder="[{\"predicate\": \"held\", \"args\": {…}}]" value=${expectation}
        onInput=${(event) => setExpectation(event.currentTarget.value)}></textarea></label>
      <label>Note<input value=${note} onInput=${(event) => setNote(event.currentTarget.value)}/></label></div></details>
    <div class="form-actions"><button class="secondary" onClick=${() => submit('preview')}>Preview</button>
      <button class="primary" onClick=${() => submit('commit')}>Commit</button></div>
  </div>`;
}
