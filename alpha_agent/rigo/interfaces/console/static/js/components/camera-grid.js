import { useEffect, useRef, useState } from '../../vendor/preact-hooks.js';
import { html, EMPTY } from '../api.js';
import { Empty } from '../components/panel.js';

const label = (camera) => camera.replace(/_0_rgb$/, '').replaceAll('_', ' ');

function CameraImage({ source, name, target, onPick }) {
  const pick = (event) => {
    const image = event.currentTarget;
    const { naturalWidth: width, naturalHeight: height } = image;
    if (!image.complete || !width || !height || image.currentSrc !== new URL(source, location.href).href) return;
    let x, y;
    if (event.type === 'keydown') {
      const step = event.shiftKey ? 10 : 1;
      const offset = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step],
        Enter: [0, 0], ' ': [0, 0] }[event.key];
      if (!offset) return;
      event.preventDefault();
      const pixel = target?.camera === name ? target.pixel : [width / 2, height / 2];
      x = pixel[0] + offset[0]; y = pixel[1] + offset[1];
    } else {
      const bounds = image.getBoundingClientRect();
      x = (event.clientX - bounds.left) * width / bounds.width;
      y = (event.clientY - bounds.top) * height / bounds.height;
    }
    x = Math.min(width - 1, Math.max(0, Math.floor(x)));
    y = Math.min(height - 1, Math.max(0, Math.floor(y)));
    onPick({ camera: name, source, pixel: [x, y], left: 100 * x / width, top: 100 * y / height });
  };
  return html`<img src=${source} alt=${label(name)} class=${onPick ? 'pickable' : ''}
    role=${onPick ? 'button' : undefined} tabIndex=${onPick ? 0 : undefined}
    aria-label=${onPick ? `Target on ${label(name)}. Use arrows to move, Shift for ten pixels.` : undefined}
    onKeyDown=${onPick && pick} onClick=${onPick && pick}/>`;
}

export function CameraGrid({ images, videos, videoTime, onPick, target, masks = [], paths = EMPTY }) {
  const [expanded, setExpanded] = useState('');
  const videoRef = useRef({});
  useEffect(() => {
    if (!videos) return;
    for (const video of Object.values(videoRef.current)) {
      if (video && Math.abs(video.currentTime - videoTime) > 0.035) {
        video.currentTime = Number.isFinite(video.duration) ? Math.min(videoTime, video.duration) : videoTime;
      }
    }
  }, [videoTime, videos]);
  const source = videos && Object.keys(videos).length ? videos : images;
  const hasVideo = source === videos;
  const cameras = Object.keys(source ?? {});
  if (!cameras.length) return html`<${Empty}>No camera evidence is available for this view.<//>`;
  return html`<div class="cameras">${cameras.map((name) => html`<figure key=${name} class=${expanded === name ? 'expanded' : ''}>
    <figcaption><span>${label(name)}</span><button type="button" class="subtle" onClick=${() => setExpanded(expanded === name ? '' : name)}>
      ${expanded === name ? 'Shrink' : 'Expand'}</button></figcaption>
    <div class="camera-media">${hasVideo ? html`<video muted playsinline preload="metadata" aria-label=${label(name)}
      src=${source[name]} ref=${(element) => { videoRef.current[name] = element; }}
      onLoadedMetadata=${(event) => { if (videoTime) event.currentTarget.currentTime = Math.min(videoTime, event.currentTarget.duration); }}/>` : html`
      <${CameraImage} key=${source[name]} source=${source[name]} name=${name} onPick=${onPick} target=${target}/>`}
      ${target?.camera === name && html`<span class="target-marker" style=${{ left: `${target.left}%`, top: `${target.top}%` }}></span>`}
      ${(paths[name] ?? []).map((point) => html`<span class="target-marker plan-point" style=${{
        left: `${point[0]}%`, top: `${point[1]}%`,
      }}></span>`)}
      ${masks.filter((item) => item.camera === name && item.box?.length === 4 && item.size?.length === 2).map((item) => {
        const [x0, y0, x1, y1] = item.box;
        const [height, width] = item.box.every((value) => value >= 0 && value <= 1) ? [1, 1] : item.size;
        return html`<span class="mask-outline" style=${{ left: `${100 * x0 / width}%`, top: `${100 * y0 / height}%`,
          width: `${100 * (x1 - x0) / width}%`, height: `${100 * (y1 - y0) / height}%` }}></span>`;
      })}
    </div>
  </figure>`)}</div>`;
}

export function projectedPaths(geometry, plan) {
  if (!geometry || !plan) return EMPTY;
  const points = [...(plan.waypoints ?? []), plan.goal ?? plan.position]
    .map((point) => Array.isArray(point) ? point : point?.position)
    .filter((point) => point?.length === 3 && point.every(Number.isFinite));
  return Object.fromEntries(Object.entries(geometry).map(([name, { intrinsics, camera_to_world, size }]) => {
    const [height, width] = size;
    const path = points.flatMap((point) => {
      const delta = point.map((value, index) => value - camera_to_world[index][3]);
      const camera = point.map((_, index) => delta.reduce((sum, value, dim) => sum + value * camera_to_world[dim][index], 0));
      if (camera[2] <= 0) return [];
      const uv = intrinsics.slice(0, 2).map((row, index) => {
        const pixel = row.reduce((sum, value, dim) => sum + value * camera[dim], 0) / camera[2];
        return 100 * pixel / (index === 0 ? width : height);
      });
      return uv.every((coordinate) => coordinate >= 0 && coordinate <= 100) ? [uv] : [];
    });
    return [name, path];
  }));
}
