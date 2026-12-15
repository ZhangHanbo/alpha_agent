import { useState } from '../../vendor/preact-hooks.js';
import { html, statusName } from '../api.js';

const faultDefaults = {
  grasp_miss: 'grasp', tool_timeout: 'grasp', gripper_width_noise: 'grasp',
  actuator_scale: 'ee_move', tracking_stall: 'ee_move', depth_holes: 'grasp',
};

export function FaultControl({ command }) {
  const [kind, setKind] = useState('grasp_miss');
  const [nth, setNth] = useState(1);
  return html`<details><summary>Inject fault</summary><div class="form-grid fault-form">
    <label>Fault<select value=${kind} onChange=${(event) => { setKind(event.currentTarget.value); setNth(1); }}>
      ${Object.keys(faultDefaults).map((name) => html`<option value=${name}>${statusName(name)}</option>`)}</select></label>
    <label>${faultDefaults[kind]} occurrence<input type="number" min="1" step="1" value=${nth} disabled=${kind === 'grasp_miss'}
      onInput=${(event) => setNth(Number(event.currentTarget.value))}/></label>
    <button class="secondary" onClick=${() => command({ kind: 'fault', fault: { kind, trigger: { tool: faultDefaults[kind], nth } } })}>Schedule fault</button>
  </div></details>`;
}
