'use client';

import { useState, useRef, useCallback } from 'react';
import { fromArrayBuffer } from 'geotiff';
import { USE_STUB_DATA, DEFAULT_BBOX, generateSyntheticFrame } from './stubs';

export type Frame = {
  no2: Float32Array;
  u: Float32Array;
  v: Float32Array;
  width: number;
  height: number;
  bbox: [number, number, number, number];
  timestamp: string;
};

export type UseGeoTiffLoaderReturn = {
  frames: Map<string, Frame>;
  loadFrame: (timestamp: string) => Promise<Frame | null>;
  isLoading: boolean;
  error: string | null;
  bbox: [number, number, number, number] | null;
};

const API_BASE = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

function getSeedFromTimestamp(ts: string): number {
  const time = new Date(ts).getTime();
  if (isNaN(time)) return 0;
  return (time - new Date('2024-01-01T00:00:00Z').getTime()) / (30 * 60 * 1000);
}

export function useGeoTiffLoader(
  timestamps: string[] = [],
  datasetId: string = 'no2_50day_2026',
  pollutant: string = 'no2'
): UseGeoTiffLoaderReturn {
  const cacheRef = useRef<Map<string, Frame>>(new Map());
  const [frames, setFrames] = useState<Map<string, Frame>>(new Map());
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [bbox, setBbox] = useState<[number, number, number, number] | null>(DEFAULT_BBOX);

  // Clear cache if datasetId or pollutant changes
  const prevParamsRef = useRef({ datasetId, pollutant });
  if (
    prevParamsRef.current.datasetId !== datasetId ||
    prevParamsRef.current.pollutant !== pollutant
  ) {
    prevParamsRef.current = { datasetId, pollutant };
    cacheRef.current.clear();
  }

  // Fetch or generate frame implementation
  // A frame that failed is asked for again after 10 s, not on every animation tick
  const failedAt = useRef(new Map<string, number>());
  const requestFrame = useCallback(async (timestamp: string): Promise<Frame | null> => {
    if (Date.now() - (failedAt.current.get(timestamp) ?? 0) < 10_000) return null;
    // 1. Check local in-memory cache first
    if (cacheRef.current.has(timestamp)) {
      return cacheRef.current.get(timestamp)!;
    }

    // 2. If stub mode is explicitly enabled, return synthetic data immediately
    if (USE_STUB_DATA) {
      const seed = getSeedFromTimestamp(timestamp);
      const synth = generateSyntheticFrame(100, 100, DEFAULT_BBOX, seed);
      const frame: Frame = {
        no2: synth.no2,
        u: synth.u,
        v: synth.v,
        width: synth.width,
        height: synth.height,
        bbox: synth.bbox,
        timestamp,
      };

      cacheRef.current.set(timestamp, frame);
      setFrames(new Map(cacheRef.current));
      setBbox(frame.bbox);
      return frame;
    }

    // 3. Attempt remote fetch from FastAPI backend
    try {
      const token = typeof window !== 'undefined' ? localStorage.getItem('access_token') : null;
      const headers: Record<string, string> = {};
      if (token) {
        headers['Authorization'] = `Bearer ${token}`;
      }

      const dateStr = timestamp.split('T')[0];
      const polKey = (pollutant || 'no2').toLowerCase();

      // Dataset-aware URL construction:
      // – no2 (both periods, and the 8 sample days, which are copies of the same files) → downscale/geotiff,
      //   where cloudy cells are filled with the model's estimate
      // – all other pollutants → their own CAMS historical dataset endpoint
      //   (e.g. o3_cams_61day_2025/o3/{date}/geotiff)
      let url: string;
      if (polKey !== 'no2') {
        // Route non-NO2 pollutants through their CAMS historical dataset endpoint.
        // This ensures Plume Flow never silently falls back to a NO2 raster.
        const camsDatasetId = `${polKey}_cams_${dateStr.startsWith('2026') ? '50day_2026' : '61day_2025'}`;
        url = `${API_BASE}/api/v1/historical/${camsDatasetId}/${polKey}/${dateStr}/geotiff`;
      } else {
        // NO2 — use the downscale endpoint (served from test_data)
        url = `${API_BASE}/api/v1/downscale/geotiff?timestamp=${encodeURIComponent(timestamp)}`;
      }

      const response = await fetch(url, { headers });

      if (!response.ok) {
        throw new Error(`Server returned HTTP ${response.status} for timestamp ${timestamp}`);
      }

      const arrayBuffer = await response.arrayBuffer();
      const tiff = await fromArrayBuffer(arrayBuffer);
      const image = await tiff.getImage();

      const rawBbox = image.getBoundingBox();
      const frameBbox: [number, number, number, number] = [
        rawBbox[0],
        rawBbox[1],
        rawBbox[2],
        rawBbox[3],
      ];

      const width = image.getWidth();
      const height = image.getHeight();
      const rasters = await image.readRasters();

      if (rasters.length === 0) {
        throw new Error('GeoTIFF contained no raster bands');
      }

      const no2 = rasters[0] as Float32Array;
      const u = rasters.length > 1 ? (rasters[1] as Float32Array) : new Float32Array(width * height).fill(3.0);
      const v = rasters.length > 2 ? (rasters[2] as Float32Array) : new Float32Array(width * height).fill(2.0);

      if (prevParamsRef.current.datasetId !== datasetId || prevParamsRef.current.pollutant !== pollutant) return null; // late answer for another map

      const frame: Frame = {
        no2,
        u,
        v,
        width,
        height,
        bbox: frameBbox,
        timestamp,
      };

      cacheRef.current.set(timestamp, frame);
      setFrames(new Map(cacheRef.current));
      setBbox(frameBbox);
      setError(null);

      return frame;
    } catch (err: unknown) {
      const errorMsg = err instanceof Error ? err.message : 'Failed to fetch GeoTIFF frame';
      console.warn(`No map for ${timestamp}: ${errorMsg}`);
      setError('The map could not be loaded. Is the backend running?');
      failedAt.current.set(timestamp, Date.now());
      return null;
    }
  }, [datasetId, pollutant]);

  // The animation asks on every tick: one request per frame at a time
  const pending = useRef(new Map<string, Promise<Frame | null>>());
  const fetchSingleFrame = useCallback((timestamp: string): Promise<Frame | null> => {
    const key = `${datasetId}|${pollutant}|${timestamp}`;
    const running = pending.current.get(key);
    if (running) return running;
    const request = requestFrame(timestamp).finally(() => pending.current.delete(key));
    pending.current.set(key, request);
    return request;
  }, [requestFrame, datasetId, pollutant]);

  const loadFrame = useCallback(
    async (timestamp: string): Promise<Frame | null> => {
      setIsLoading(true);
      try {
        const frame = await fetchSingleFrame(timestamp);

        // Opportunistic prefetch of the subsequent timestamp
        const currentIndex = timestamps.indexOf(timestamp);
        if (currentIndex >= 0 && currentIndex + 1 < timestamps.length) {
          const nextTs = timestamps[currentIndex + 1];
          if (!cacheRef.current.has(nextTs)) {
            fetchSingleFrame(nextTs).catch(() => {});
          }
        }

        return frame;
      } finally {
        setIsLoading(false);
      }
    },
    [fetchSingleFrame, timestamps]
  );

  return {
    frames,
    loadFrame,
    isLoading,
    error,
    bbox,
  };
}
