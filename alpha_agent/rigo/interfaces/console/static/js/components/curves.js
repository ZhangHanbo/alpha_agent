import { useEffect, useRef, useState } from '../../vendor/preact-hooks.js';
import uPlot from '../../vendor/uPlot.js';
import { html, api } from '../api.js';
import { Panel } from '../components/panel.js';

export function Curves({ source, videoTime }) {
  const container = useRef(null);
  const plot = useRef(null);
  const [series, setSeries] = useState(null);
  useEffect(() => {
    let active = true;
    setSeries(null);
    if (source) api(source).then((data) => { if (active) setSeries(data); }).catch(() => {});
    return () => { active = false; };
  }, [source]);
  useEffect(() => {
    if (!series?.time || !container.current) return;
    const entries = Object.entries(series.series ?? {}).filter(([name]) => name.includes('gripper')).slice(0, 4);
    if (!entries.length) return;
    const colors = ['#88e5c9', '#eebc8b', '#9bb7fa', '#df9dca'];
    const root = container.current;
    const chart = new uPlot({ width: root.clientWidth, height: 160, scales: { x: { time: false } },
      axes: [{ stroke: '#8c9aa6', grid: { stroke: '#28353c' } }, { stroke: '#8c9aa6', grid: { stroke: '#28353c' } }],
      series: [{ label: 'Simulation time (s)' }, ...entries.map(([name], index) => ({ label: name.replace('state/', ''), stroke: colors[index] }))],
    }, [series.time, ...entries.map(([, values]) => values)], root);
    plot.current = chart;
    const resize = new ResizeObserver(() => chart.setSize({ width: root.clientWidth, height: 160 }));
    resize.observe(root);
    return () => { resize.disconnect(); chart.destroy(); plot.current = null; };
  }, [series]);
  useEffect(() => {
    const chart = plot.current;
    if (chart && videoTime != null) chart.setCursor({ left: chart.valToPos(videoTime, 'x'), top: 0 });
  }, [videoTime, series]);
  if (!series?.time?.length || !Object.keys(series.series ?? {}).some((name) => name.includes('gripper'))) return null;
  return html`<${Panel} title="Gripper width"><div class="plot" ref=${container}></div><//>`;
}
