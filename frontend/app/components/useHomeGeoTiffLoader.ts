'use client';

import { useState, useRef, useCallback, useEffect } from 'react';
import { fromArrayBuffer } from 'geotiff';

export interface HomeGeoTiffData {
  /** Raw raster values (pollutant concentration or column density). */
  values: Float32Array;
  width: number;
  height: number;
  bbox: [number, number, number, number]; // [minLng, minLat, maxLng, maxLat]
  /** Which pollutant this data represents */
  pollutant: string;
}

/** @deprecated Use `data.values` instead — alias maintained for backward compatibility with NO2HeatmapOverlay */
export type LegacyHomeGeoTiffData = HomeGeoTiffData & { no2: Float32Array };

export interface UseHomeGeoTiffLoaderReturn {
  data: LegacyHomeGeoTiffData | null;
  isLoading: boolean;
  error: string | null;
  load: () => Promise<LegacyHomeGeoTiffData | null>;
}

const API_BASE = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

function authHeaders(): Record<string, string> {
  const token = typeof window !== 'undefined' ? localStorage.getItem('access_token') : null;
  return token ? { Authorization: `Bearer ${token}` } : {};
}

/**
 * Loads a pollutant GeoTIFF grid for the home map.
 *
 * - From ``/api/v1/downscale/layer``: ``raw`` (clouds empty), ``filled`` (clouds estimated) or ``fine`` (NO2, ~250 m).
 * - An empty ``date`` loads nothing (the layer is switched off).
 * - ``data`` is null on an HTTP error.
 *
 * The returned object includes both ``values`` (canonical) and ``no2`` (backward-compat alias
 * so existing ``NO2HeatmapOverlay`` calls that pass ``no2:`` continue to work).
 */
export function useHomeGeoTiffLoader(date: string, pollutant: string, kind: 'raw' | 'filled' | 'fine'): UseHomeGeoTiffLoaderReturn {
  const [data, setData] = useState<LegacyHomeGeoTiffData | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const cacheRef = useRef<Map<string, LegacyHomeGeoTiffData>>(new Map());
  const cacheKey = `${pollutant}__${date}__${kind}`;

  const wanted = useRef(cacheKey);
  useEffect(() => {
    wanted.current = cacheKey;
  }, [cacheKey]);

  const load = useCallback(async (): Promise<LegacyHomeGeoTiffData | null> => {
    const cached = cacheRef.current.get(cacheKey);
    if (cached) {
      setData(cached);
      return cached;
    }

    setIsLoading(true);
    setError(null);

    try {
      const pol = (pollutant || 'no2').toLowerCase();
      const url = `${API_BASE}/api/v1/downscale/layer?date=${date}&kind=${kind}&pollutant=${encodeURIComponent(pol)}`;

      const response = await fetch(url, { headers: authHeaders() });

      if (!response.ok) {
        throw new Error(`Server returned HTTP ${response.status}`);
      }

      const arrayBuffer = await response.arrayBuffer();
      const tiff = await fromArrayBuffer(arrayBuffer);
      const image = await tiff.getImage();

      const rawBbox = image.getBoundingBox();
      const frameBbox: [number, number, number, number] = [rawBbox[0], rawBbox[1], rawBbox[2], rawBbox[3]];

      const width = image.getWidth();
      const height = image.getHeight();
      const rasters = await image.readRasters();

      if (rasters.length === 0) {
        throw new Error('GeoTIFF contained no raster bands');
      }

      const values = rasters[0] as Float32Array;

      const loadedData: LegacyHomeGeoTiffData = {
        values,
        // Backward-compat alias so callers using `no2:` continue to work
        get no2() { return values; },
        width,
        height,
        bbox: frameBbox,
        pollutant: pol,
      };

      cacheRef.current.set(cacheKey, loadedData);
      if (wanted.current === cacheKey) setData(loadedData); // not a late answer for another date or pollutant
      return loadedData;
    } catch (err: unknown) {
      const errorMsg = err instanceof Error ? err.message : 'Failed to fetch GeoTIFF';
      console.warn(`Home GeoTIFF loader: ${errorMsg}`);
      if (wanted.current !== cacheKey) return null;
      setError(errorMsg);
      setData(null); // no layer rather than an invented one
      return null;
    } finally {
      setIsLoading(false);
    }
  }, [date, pollutant, kind, cacheKey]);

  useEffect(() => {
    if (!date) return; // switched off, or the dates are still loading
    load();
  }, [load, date, pollutant]);

  return { data, isLoading, error, load };
}
