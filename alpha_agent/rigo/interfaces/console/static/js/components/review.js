import { useEffect, useState } from '../../vendor/preact-hooks.js';
import { html, api, query } from '../api.js';
import { Panel } from './panel.js';

const VERDICTS = { met: 'Met', unmet: 'Unmet', uncertain: 'Uncertain' };

export function OperatorReview({ run, episode, reportError }) {
  const [verdict, setVerdict] = useState('');
  const [note, setNote] = useState('');
  const [saved, setSaved] = useState(false);
  const [loading, setLoading] = useState(true);
  const [working, setWorking] = useState(false);
  const path = query('/api/review', { run, episode });
  useEffect(() => {
    let active = true;
    api(path).then((review) => {
      if (active) { setVerdict(review.verdict); setNote(review.note ?? ''); setSaved(true); }
    }).catch((error) => {
      if (active && error.status !== 404) reportError(error);
    }).finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [path]);

  const save = (event) => {
    event.preventDefault();
    if (!verdict || loading || working) return;
    setWorking(true);
    api(path, { verdict, note }, { method: 'PUT' }).then((review) => {
      setNote(review.note ?? '');
      setSaved(true);
    }).catch(reportError).finally(() => setWorking(false));
  };
  return html`<${Panel} title="Operator judgment">
    <form class="review-form" onSubmit=${save}>
      <label>Verdict<select aria-label="Verdict" value=${verdict} disabled=${loading || working} required
        onChange=${(event) => { setVerdict(event.currentTarget.value); setSaved(false); }}>
        <option value="">Select verdict</option>
        ${Object.entries(VERDICTS).map(([value, label]) => html`<option value=${value}>${label}</option>`)}
      </select></label>
      <label>Note (optional)<textarea aria-label="Note (optional)" rows="3" maxLength="4000" value=${note} disabled=${loading || working}
        onInput=${(event) => { setNote(event.currentTarget.value); setSaved(false); }}/></label>
      <div class="form-actions"><button class="secondary" type="submit" disabled=${!verdict || loading || working}>
        ${working ? 'Saving…' : 'Save judgment'}</button>
        ${saved && html`<span class="muted" role="status">Saved</span>`}</div>
    </form>
  <//>`;
}
