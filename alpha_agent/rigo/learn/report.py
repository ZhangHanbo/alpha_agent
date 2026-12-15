"""Render an offline report from the training metric stream."""

from html import escape
import json
import math
from pathlib import Path


def write_training_report(run, output):
    """Render scalar history and terminal status as one self-contained HTML file."""
    run = Path(run)
    with (run / "metrics.jsonl").open(encoding="utf-8") as stream:
        events = [json.loads(line) for line in stream if line.strip()]
    if not events or any(row.get("version") != 1 for row in events):
        raise ValueError("Unsupported or empty Rigo training metrics")
    charts = {}
    for event, axis, keys in (
        ("optimizer", "step", ("loss", "gradient_norm", "max_replay_error", "elapsed_s")),
        ("group", "position", ("reward_mean", "rollout_s", "controls", "completed_members")),
    ):
        for key in keys:
            points = [
                [row[axis], row[key]]
                for row in events
                if row["event"] == event
                and type(row.get(axis)) is int
                and type(row.get(key)) in {int, float}
                and math.isfinite(row[key])
            ]
            if points:
                charts[key] = {"axis": axis, "points": points}
    terminal = next((row for row in reversed(events) if row["event"] == "finished"), {})
    stage = escape(str(events[0]["stage"]).upper())
    status = escape(str(terminal.get("status", "in progress")))
    sections = "".join(
        f"<section><h2>{escape(key.replace('_', ' ').capitalize())}</h2>"
        f'<canvas width="500" height="230" id="{key}" role="img" aria-label="{key} over {value["axis"]}"></canvas>'
        f"<p>Last value {value['points'][-1][1]:.5g}</p></section>"
        for key, value in charts.items()
    )
    description = escape(str(terminal.get("error", "")))
    empty = "<p>No optimizer or rollout metrics recorded.</p>" if not sections else ""
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Rigo {stage} training</title>
<style>body{{font:16px system-ui;margin:2rem auto;padding:0 1rem;max-width:70rem;color:#182b40}}
main{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,25rem),1fr));gap:1rem}}
section{{min-width:0;border:1px solid #ccd6e0;border-radius:.5rem;padding:1rem}}
canvas{{width:100%;height:auto}} h2{{font-size:1rem;margin:0 0 .5rem}} p{{color:#39516b}}</style>
<h1>Rigo {stage} training</h1><p>{status.replace("_", " ")}</p><p>{description}</p><main>{sections}{empty}</main>
<script id="series" type="application/json">{json.dumps(charts, allow_nan=False)}</script>
<script>
for (const [id, series] of Object.entries(JSON.parse(document.querySelector('#series').textContent))) {{
  const context = document.getElementById(id).getContext('2d');
  const points = series.points;
  const [start, end] = [points[0][0], points[points.length - 1][0]];
  const [low, high] = points.reduce(([min, max], [, value]) => [Math.min(min, value), Math.max(max, value)],
                                    [Infinity, -Infinity]);
  const x = value => 72 + (end === start ? .5 : (value - start) / (end - start)) * 408;
  const y = value => 178 - (high === low ? .5 : (value - low) / (high - low)) * 150;
  context.fillStyle = '#39516b'; context.font = '13px system-ui';
  context.fillText(high.toPrecision(4), 0, 32); context.fillText(low.toPrecision(4), 0, 183);
  context.fillText(start, 68, 199); context.fillText(end, 462, 199); context.fillText(series.axis, 256, 222);
  context.strokeStyle = '#c8d5e1'; context.beginPath(); context.moveTo(72, 21);
  context.lineTo(72, 178); context.lineTo(480, 178); context.stroke();
  context.strokeStyle = '#087e80'; context.fillStyle = '#087e80'; context.lineWidth = 2;
  context.beginPath(); points.forEach(([a, b], index) => index ? context.lineTo(x(a), y(b)) : context.moveTo(x(a), y(b)));
  context.stroke(); points.forEach(([a, b]) => {{ context.beginPath(); context.arc(x(a), y(b), 3, 0, 2 * Math.PI); context.fill(); }});
}}
</script></html>"""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")
    return output
