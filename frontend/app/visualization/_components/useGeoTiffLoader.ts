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

      // Every pollutant uses the same plume model: the daily maps moved by the real hourly wind
      const url =
        `${API_BASE}/api/v1/downscale/geotiff?timestamp=${encodeURIComponent(timestamp)}` +
        `&pollutant=${encodeURIComponent((pollutant || 'no2').toLowerCase())}`;

      const response = await fetch(url, { headers });

      if (!response.ok) {
        throw new Error(`No map for ${timestamp.slice(0, 10)} (server answer ${response.status})`);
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
      if (rasters.length < 3) {
        throw new Error('GeoTIFF has no wind bands');
      }
      const u = rasters[1] as Float32Array;
      const v = rasters[2] as Float32Array;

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
      // Never draw an invented field: the page shows the message instead
      console.warn(`No map for ${timestamp}: ${errorMsg}`);
      setError(err instanceof TypeError ? 'The map could not be loaded. Is the backend running?' : errorMsg);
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
