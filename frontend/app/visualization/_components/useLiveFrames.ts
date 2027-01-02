'use client';

import { useCallback, useEffect, useState } from 'react';
import type { Frame } from './useGeoTiffLoader';

const API_BASE = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

/** The station warning covers the 24 hours after the latest reading (Indian time), which can already be hours old. */
export const warningEnd = (latest: string) => Date.parse(`${latest}+05:30`) + 24 * 3600_000;

export type LiveCity = 'mumbai' | 'delhi';

/** GET /api/v1/trends/live-map: today's CPCB readings and, for NO2, the 24 h forecast. */
export interface LiveMap {
  key: string;
  latest_reading: string;
  model: string;
  /** The live feed has nothing usable: these are the last stored readings, not current ones. */
  stored_example?: boolean;
  accuracy?: { weather?: string };
  bbox: [number, number, number, number];
  stations: { name: string; lat: number; lon: number }[];
  frames: { time: string; forecast: boolean; values: number[]; stations: (number | null)[] }[];
  /** NO2 only, null once its 24 hours have passed. Simple rule: stations above the limit over the last 24 h may stay high; ``right`` and ``found`` are measured percentages. */
  may_stay_high: { limit: number; judged: number; right: number; found: number; period: string; stations: { index: number; mean: number }[] } | null;
  /** Built once here, for the animation. */
  timestamps: string[];
  grids: Map<string, Frame>;
}

export function useLiveFrames(city: LiveCity | null, pollutant: string) {
  const key = city ? `${city}/${pollutant}` : '';
  const [loaded, setLoaded] = useState<LiveMap | null>(null);
  const [failed, setFailed] = useState('');

  useEffect(() => {
    if (!city) return;
    const abort = new AbortController();
    const token = localStorage.getItem('access_token');
    fetch(`${API_BASE}/api/v1/trends/live-map?city=${city}&pollutant=${pollutant}`, {
      headers: token ? { Authorization: `Bearer ${token}` } : {},
      signal: abort.signal,
    })
      .then((res) => (res.ok ? res.json() : Promise.reject(new Error(`HTTP ${res.status}`))))
      .then((data) => {
        const calm = new Float32Array(data.width * data.height); // the stations already carry the wind's effect
        const grids = new Map<string, Frame>(
          data.frames.map((f: LiveMap['frames'][number]) => [
            f.time,
            { no2: Float32Array.from(f.values), u: calm, v: calm, width: data.width, height: data.height, bbox: data.bbox, timestamp: f.time },
          ])
        );
        setFailed('');
        setLoaded({ ...data, may_stay_high: warningEnd(data.latest_reading) > Date.now() ? data.may_stay_high : null, key, grids, timestamps: [...grids.keys()] });
      })
      .catch((err) => {
        if (abort.signal.aborted) return;
        console.warn('Live readings unavailable:', err);
        setFailed(key);
      });
    return () => abort.abort();
  }, [city, pollutant, key]);

  const live = loaded?.key === key ? loaded : null;
  const loadFrame = useCallback(async (time: string) => live?.grids.get(time) as Frame, [live]);
  return { live, loadFrame, failed: Boolean(key) && failed === key };
}
