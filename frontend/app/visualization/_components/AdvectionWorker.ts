export interface AdvectMessage {
  type: 'ADVECT';
  no2A: Float32Array;
  no2B: Float32Array;
  uField: Float32Array;
  vField: Float32Array;
  width: number;
  height: number;
  /** progress from frame A (0) to frame B (1) */
  t: number;
  /** real time between the two frames, in seconds */
  frameSeconds: number;
  cellWidthMeters: number;
  cellHeightMeters: number;
}

export interface AdvectResultMessage {
  type: 'ADVECT_RESULT';
  no2: Float32Array;
}

/** Value at a fractional cell position (bilinear, clamped to the edge). */
function sample(f: Float32Array, x: number, y: number, width: number, height: number): number {
  const cx = Math.max(0, Math.min(width - 1, x));
  const cy = Math.max(0, Math.min(height - 1, y));
  const x0 = Math.floor(cx);
  const y0 = Math.floor(cy);
  const x1 = Math.min(x0 + 1, width - 1);
  const y1 = Math.min(y0 + 1, height - 1);
  const fx = cx - x0;
  const fy = cy - y0;
  return (
    (1 - fy) * ((1 - fx) * f[y0 * width + x0] + fx * f[y0 * width + x1]) +
    fy * ((1 - fx) * f[y1 * width + x0] + fx * f[y1 * width + x1])
  );
}

/**
 * Smooth motion between two half-hourly frames of the backend's plume model.
 *
 * Frame A is carried forward and frame B back along the wind to the moment shown, then both are blended. At t = 0 and
 * t = 1 the result is exactly frame A and B. Rows run from north to south, so a wind to the north (v > 0) moves the
 * plume to smaller rows.
 */
export function advect(m: Omit<AdvectMessage, 'type'>): Float32Array<ArrayBuffer> {
  const { no2A, no2B, uField, vField, width, height, frameSeconds, cellWidthMeters, cellHeightMeters } = m;
  const t = Math.max(0, Math.min(1, m.t));
  const out = new Float32Array(width * height);
  for (let j = 0; j < height; j++) {
    for (let i = 0; i < width; i++) {
      const idx = j * width + i;
      const dx = (uField[idx] * frameSeconds) / cellWidthMeters;
      const dy = (-vField[idx] * frameSeconds) / cellHeightMeters;
      const fromA = sample(no2A, i - dx * t, j - dy * t, width, height);
      const fromB = sample(no2B, i + dx * (1 - t), j + dy * (1 - t), width, height);
      out[idx] = (1 - t) * fromA + t * fromB;
    }
  }
  return out;
}

if (typeof self !== 'undefined') {
  self.onmessage = (event: MessageEvent<AdvectMessage>) => {
    if (event.data?.type !== 'ADVECT') return;
    const no2 = advect(event.data);
    (self as unknown as DedicatedWorkerGlobalScope).postMessage({ type: 'ADVECT_RESULT', no2 } as AdvectResultMessage, [
      no2.buffer,
    ]);
  };
}
