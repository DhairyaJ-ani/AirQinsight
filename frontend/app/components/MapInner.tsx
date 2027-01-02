'use client';

import { escapeHtml } from '@/lib/escapeHtml';
import React, { useEffect, useRef, useMemo, useState, useCallback } from 'react';
import { KNOWN_POIS } from '@/lib/constants';
import type { POISource } from '@/lib/types';

import { loadGoogleMaps, mapThemeOptions } from '@/lib/googleMaps';
import { currentTheme, useTheme } from '@/lib/theme';
import { useHomeGeoTiffLoader } from './useHomeGeoTiffLoader';
import { createNO2HeatmapOverlay, INO2HeatmapOverlay } from './NO2HeatmapOverlay';

const POI_API = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

/** A traffic or rail corridor from GET /api/v1/analyze/pois. */
interface Corridor {
  id: string;
  name: string;
  kind: string;
  emissionFactor: number;
  path: [number, number][];
}

interface MapInnerProps {
  center: [number, number];
  zoom: number;
  activeLayers: {
    downscaled: boolean;
    rawCoarse: boolean;
    cloudFilled: boolean;
    windVectors: boolean;
    pois: boolean;
    drive: boolean;
  };
  selectedCoords?: [number, number] | null;
  onMapClick: (coords: [number, number]) => void;
  timeOffsetHours?: number;
  mapTypeId?: 'roadmap' | 'satellite' | 'hybrid' | 'terrain';
  /** Uploaded day to show (from /downscale/dates), as on the Plume Flow page. */
  selectedDate?: string;
  /** Active pollutant key for the heatmap layer (default: 'no2') */
  selectedPollutant?: string;
  /** Callback when user clicks an emission source marker */
  onSelectSource?: (poi: POISource) => void;
}

/** The cells of the day's coarse satellite grid, with their values. */
function coarseCells(data: { values: Float32Array; width: number; height: number; bbox: [number, number, number, number] }) {
  const [west, south, east, north] = data.bbox;
  const dLng = (east - west) / data.width;
  const dLat = (north - south) / data.height;
  return Array.from(data.values.subarray(0, data.width * data.height), (value, k) => {
    const n = north - Math.floor(k / data.width) * dLat;
    const w = west + (k % data.width) * dLng;
    return {
      bounds: { south: n - dLat, west: w, north: n, east: w + dLng },
      center: [n - dLat / 2, w + dLng / 2] as [number, number],
      value,
      index: k,
    };
  }).filter((c) => Number.isFinite(c.value));
}

/** What a CPCB station measured on the day shown, from GET /api/v1/evidence/readings. */
interface StationReading {
  station: string;
  lat: number;
  lon: number;
  value: number;
  /** Street readings that someone uploaded for this spot, with the number of hours they cover. */
  uploaded?: boolean;
  hours?: number;
}

/** A road section of our mobile unit's drive, from GET /api/v1/evidence/drive. */
interface DriveSection {
  lat: number;
  lon: number;
  value: number;
  calibrated: boolean;
  error: number | null;
  readings: number;
  trips: number;
}

/** 24-hour limits in µg/m³ of the pollutants the stations have stored days for: India, then WHO. */
const STATION_LIMITS: Record<string, [number, number]> = { no2: [80, 25], pm25: [60, 15] };

/** An ERA5 wind arrow from GET /api/v1/trends/wind (m/s, east and north). */
interface WindArrow {
  lat: number;
  lng: number;
  u: number;
  v: number;
}

export default function MapInner({
  center,
  zoom,
  activeLayers,
  selectedCoords,
  onMapClick,
  timeOffsetHours = 0,
  mapTypeId = 'roadmap',
  selectedDate,
  selectedPollutant = 'no2',
  onSelectSource,
}: MapInnerProps) {
  const mapContainerRef = useRef<HTMLDivElement>(null);
  const [mapInstance, setMapInstance] = useState<any>(null);
  const mapInstanceRef = useRef<any>(null);
  const infoWindowRef = useRef<any>(null);
  const animFrameRef = useRef<number | null>(null);
  const isFirstRenderRef = useRef<boolean>(true);

  // Overlay references
  const coarseOverlaysRef = useRef<any[]>([]);
  const heatmapOverlayRef = useRef<INO2HeatmapOverlay | null>(null);
  const windMarkersRef = useRef<any[]>([]);
  const poiMarkersRef = useRef<any[]>([]);
  const selectedMarkerRef = useRef<any>(null);
  const selectedPulseCircleRef = useRef<any>(null);

  // Load pollutant GeoTIFF data for smooth heatmap
  const dateIf = (on: boolean) => (on && selectedDate ? selectedDate : '');
  const { data: geoTiffData } = useHomeGeoTiffLoader(
    dateIf(activeLayers.downscaled),
    selectedPollutant,
    selectedPollutant === 'no2' ? 'fine' : 'filled', // only NO2 has a ~250 m map
  );
  const { data: rawData } = useHomeGeoTiffLoader(dateIf(activeLayers.rawCoarse || activeLayers.cloudFilled), selectedPollutant, 'raw');
  const { data: filledData } = useHomeGeoTiffLoader(dateIf(activeLayers.cloudFilled), selectedPollutant, 'filled');

  // Keep callback fresh in ref
  const onMapClickRef = useRef(onMapClick);
  useEffect(() => {
    onMapClickRef.current = onMapClick;
  }, [onMapClick]);

  // The satellite's cells; with cloud filling on, every cell, the estimated ones marked
  const coarseGrid = useMemo(() => {
    if (activeLayers.cloudFilled && filledData && rawData && filledData.values.length === rawData.values.length) {
      return coarseCells(filledData).map((c) => ({ ...c, estimated: !Number.isFinite(rawData.values[c.index]) }));
    }
    return activeLayers.rawCoarse && rawData ? coarseCells(rawData).map((c) => ({ ...c, estimated: false })) : [];
  }, [activeLayers.cloudFilled, activeLayers.rawCoarse, filledData, rawData]);

  // ERA5 wind of the selected day, loaded when its layer is switched on
  const [windArrows, setWindArrows] = useState<WindArrow[]>([]);
  useEffect(() => {
    if (!activeLayers.windVectors || !selectedDate) return;
    let cancelled = false;
    fetch(`${POI_API}/api/v1/trends/wind?date=${selectedDate}`)
      .then((res) => (res.ok ? res.json() : []))
      .then((arrows) => !cancelled && setWindArrows(arrows))
      .catch((err) => {
        console.warn('Wind unavailable:', err);
        if (!cancelled) setWindArrows([]);
      });
    return () => {
      cancelled = true;
    };
  }, [activeLayers.windVectors, selectedDate]);

  // Robust, reliable camera movement controller
  const flyTo = useCallback((targetCenter: [number, number], targetZoom: number) => {
    const map = mapInstanceRef.current;
    if (!map) return;

    if (animFrameRef.current) {
      cancelAnimationFrame(animFrameRef.current);
      animFrameRef.current = null;
    }

    const currentCenter = map.getCenter();
    if (!currentCenter) {
      map.setCenter({ lat: targetCenter[0], lng: targetCenter[1] });
      map.setZoom(Math.round(targetZoom));
      return;
    }

    const startLat = currentCenter.lat();
    const startLng = currentCenter.lng();
    const currentZoom = Math.round(typeof map.getZoom === 'function' ? map.getZoom() : targetZoom);

    const dLat = targetCenter[0] - startLat;
    const dLng = targetCenter[1] - startLng;
    const dist = Math.sqrt(dLat * dLat + dLng * dLng);

    // If practically already at destination, skip
    if (dist < 0.00005) {
      return;
    }

    // Dynamic viewport visibility check across any device screen size
    const bounds = typeof map.getBounds === 'function' ? map.getBounds() : null;
    const google = (window as any).google;
    const targetLatLng = google?.maps?.LatLng
      ? new google.maps.LatLng(targetCenter[0], targetCenter[1])
      : { lat: targetCenter[0], lng: targetCenter[1] };

    const isWithinView = bounds ? bounds.contains(targetLatLng) : dist < 0.04;

    // SCENARIO 1: Target is visible within current view (e.g. pin drop anywhere in view)
    // The level of zoom DOES NOT CHANGE; smoothly pan to center on the target.
    if (isWithinView) {
      map.panTo({ lat: targetCenter[0], lng: targetCenter[1] });
      return;
    }

    // SCENARIO 2: Target is outside current view (search or far benchmark region)
    // Zoom out, move across to the new location, and zoom back in to fixed locality level (14)
    const targetLocalityZoom = 14; // Fixed level that clearly shows the locality

    // Determine how far to zoom out based on distance
    const dipZoom =
      dist > 3.0
        ? Math.max(5, Math.min(currentZoom, targetLocalityZoom) - 4)
        : dist > 0.6
        ? Math.max(7, Math.min(currentZoom, targetLocalityZoom) - 3)
        : Math.max(9, Math.min(currentZoom, targetLocalityZoom) - 2);

    const duration = dist > 3.0 ? 1400 : dist > 0.6 ? 1000 : 750;
    const startTime = performance.now();

    function easeInOutCubic(t: number): number {
      return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
    }

    function step(now: number) {
      const elapsed = now - startTime;
      const progress = Math.min(1, elapsed / duration);
      const eased = easeInOutCubic(progress);

      const curLat = startLat + dLat * eased;
      const curLng = startLng + dLng * eased;

      map.setCenter({ lat: curLat, lng: curLng });

      // Phase 1 (0 to 35%): Zoom out to dip zoom
      if (progress < 0.35) {
        const outProgress = progress / 0.35;
        const z = Math.round(currentZoom + (dipZoom - currentZoom) * outProgress);
        if (map.getZoom() !== z) map.setZoom(z);
      }
      // Phase 2 (35% to 65%): Glide across terrain at dip zoom
      else if (progress < 0.65) {
        if (map.getZoom() !== dipZoom) map.setZoom(dipZoom);
      }
      // Phase 3 (65% to 100%): Swoop in to target locality zoom
      else {
        const inProgress = (progress - 0.65) / 0.35;
        const z = Math.round(dipZoom + (targetLocalityZoom - dipZoom) * inProgress);
        if (map.getZoom() !== z) map.setZoom(z);
      }

      if (progress < 1) {
        animFrameRef.current = requestAnimationFrame(step);
      } else {
        map.setCenter({ lat: targetCenter[0], lng: targetCenter[1] });
        map.setZoom(targetLocalityZoom);
        animFrameRef.current = null;
      }
    }

    animFrameRef.current = requestAnimationFrame(step);
  }, []);

  // 1. Initialize Google Map Instance
  useEffect(() => {
    let isCancelled = false;

    loadGoogleMaps()
      .then((googleMaps) => {
        if (isCancelled || !mapContainerRef.current) return;

        if (!mapInstanceRef.current) {
          const map = new googleMaps.Map(mapContainerRef.current, {
            center: { lat: center[0], lng: center[1] },
            zoom: Math.round(zoom),
            ...mapThemeOptions(currentTheme()),
            mapTypeId: mapTypeId,
            disableDefaultUI: false,
            zoomControl: true,
            zoomControlOptions: {
              position: googleMaps.ControlPosition.RIGHT_BOTTOM,
            },
            // Native dropdown disabled; custom styled dropdown is in the top bar beside TROPOMI box
            mapTypeControl: false,
            streetViewControl: false,
            fullscreenControl: false,
            scaleControl: true,
          });

          infoWindowRef.current = new googleMaps.InfoWindow();

          // Map click handler
          map.addListener('click', (e: any) => {
            if (e.latLng && onMapClickRef.current) {
              const lat = e.latLng.lat();
              const lng = e.latLng.lng();
              onMapClickRef.current([lat, lng]);
            }
          });

          // Cancel flight animation if user interacts directly
          map.addListener('dragstart', () => {
            if (animFrameRef.current) {
              cancelAnimationFrame(animFrameRef.current);
              animFrameRef.current = null;
            }
          });

          mapInstanceRef.current = map;
          setMapInstance(map);
        }
      })
      .catch((err) => {
        console.error('Google Maps initialization failed:', err);
      });

    return () => {
      isCancelled = true;
      if (animFrameRef.current) {
        cancelAnimationFrame(animFrameRef.current);
      }
    };
  }, []); // Run once on mount

  // 2. Smoothly move and zoom map when center or zoom changes
  useEffect(() => {
    if (!mapInstance) return;

    if (isFirstRenderRef.current) {
      isFirstRenderRef.current = false;
      return;
    }

    flyTo(center, zoom);
  }, [center, zoom, mapInstance, flyTo]);

  const theme = useTheme();
  useEffect(() => {
    mapInstance?.setOptions(mapThemeOptions(theme));
  }, [theme, mapInstance]);

  // 3. Update map type when prop changes
  useEffect(() => {
    if (mapInstance && mapTypeId) {
      mapInstance.setMapTypeId(mapTypeId);
    }
  }, [mapTypeId, mapInstance]);

  // 4. Render LAYER 1: the satellite's cells (~3.9 km), as observed or with clouds filled
  useEffect(() => {
    const map = mapInstance;
    const google = (window as any).google;
    if (!map || !google?.maps) return;

    coarseOverlaysRef.current.forEach((rect) => rect.setMap(null));
    coarseOverlaysRef.current = [];

    coarseGrid.forEach((c) => {
        const rect = new google.maps.Rectangle({
          bounds: c.bounds,
          strokeColor: c.estimated ? '#f59e0b' : '#818cf8',
          strokeOpacity: 0.45,
          strokeWeight: 0.75,
          fillColor: c.estimated ? '#f59e0b' : '#6366f1',
          fillOpacity: c.estimated ? 0.25 : 0.04,
          map: map,
          clickable: true,
        });

        rect.addListener('click', (e: any) => {
          if (infoWindowRef.current) {
            const content = `
              <div style="font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; font-size: 11px; padding: 6px 8px; background: var(--color-panel); color: var(--color-fg); border: 1px solid var(--color-line); border-radius: 6px; min-width: 210px;">
                <div style="display: flex; align-items: center; justify-content: space-between; border-bottom: 1px solid var(--color-line); padding-bottom: 4px; margin-bottom: 6px;">
                  <span style="font-size: 9px; color: var(--color-fg-muted); font-family: ui-monospace, monospace;">
                    ${selectedDate ?? ''}
                  </span>
                </div>
                <div style="font-family: ui-monospace, monospace; font-size: 13px; font-weight: 600; color: var(--color-fg); margin-bottom: 3px;">
                  ${c.value.toFixed(1)} <span style="font-size: 10px; color: var(--color-fg-muted); font-weight: normal;">${selectedPollutant === 'no2' ? 'µmol/m²' : 'µg/m³'}</span>
                </div>
                <div style="font-size: 10px; color: var(--color-fg-muted); font-family: ui-monospace, monospace; line-height: 1.4;">
                  ${c.estimated ? 'Estimate: this cell was cloudy (typically ± 27)' : selectedPollutant === 'no2' ? 'Observed by the satellite' : 'From the ~40 km CAMS model'}<br />
                  Center: ${c.center[0].toFixed(3)}°N, ${c.center[1].toFixed(3)}°E
                </div>
              </div>
            `;
            infoWindowRef.current.setOptions({ headerContent: selectedPollutant === 'no2' ? 'S5P TROPOMI grid' : 'CAMS grid', content });
            infoWindowRef.current.setPosition(e.latLng || { lat: c.center[0], lng: c.center[1] });
            infoWindowRef.current.open(map);
          }
        });

        coarseOverlaysRef.current.push(rect);
      });

    return () => {
      coarseOverlaysRef.current.forEach((rect) => rect.setMap(null));
      coarseOverlaysRef.current = [];
    };
  }, [coarseGrid, mapInstance, selectedDate, selectedPollutant]);

  // 5. Render LAYER 2: Fine Resolution AI/ML Cleaned Heatmap Overlay
  useEffect(() => {
    const map = mapInstance;
    const google = (window as any).google;
    if (!map || !google?.maps) return;

    if (heatmapOverlayRef.current) {
      heatmapOverlayRef.current.setMap(null);
      heatmapOverlayRef.current = null;
    }

    if (activeLayers.downscaled && geoTiffData) {
      const overlay = createNO2HeatmapOverlay({
        values: geoTiffData.values ?? geoTiffData.no2,
        width: geoTiffData.width,
        height: geoTiffData.height,
        bbox: geoTiffData.bbox,
        opacity: 0.75,
        pollutant: selectedPollutant,
      });

      overlay.setMap(map);
      heatmapOverlayRef.current = overlay;
    }

    return () => {
      if (heatmapOverlayRef.current) {
        heatmapOverlayRef.current.setMap(null);
        heatmapOverlayRef.current = null;
      }
    };
  }, [activeLayers.downscaled, geoTiffData, mapInstance, selectedPollutant]);

  // The stations' own readings of the day, as numbered circles above every layer
  const [noReadings, setNoReadings] = useState(false);
  useEffect(() => {
    const google = (window as any).google;
    const limits = STATION_LIMITS[selectedPollutant.toLowerCase()];
    if (!mapInstance || !google?.maps || !selectedDate || !limits) return;
    const abort = new AbortController();
    let markers: any[] = [];
    fetch(`${POI_API}/api/v1/evidence/readings?date=${selectedDate}&pollutant=${selectedPollutant.toLowerCase()}`, { signal: abort.signal })
      .then((res) => (res.ok ? res.json() : []))
      .then((readings: StationReading[]) => {
        if (abort.signal.aborted) return;
        setNoReadings(!readings.some((r) => !r.uploaded));
        markers = readings.map((r) => {
          const marker = new google.maps.Marker({
            position: { lat: r.lat, lng: r.lon },
            map: mapInstance,
            zIndex: 1000,
            title: r.uploaded ? `${r.station}: uploaded readings, ${r.value} µg/m³ on average over ${r.hours} h` : `${r.station} CPCB station measured ${r.value} µg/m³ that day (India's limit ${limits[0]}, WHO ${limits[1]})`,
            label: { text: String(r.value), color: '#090d16', fontSize: '11px', fontWeight: '700' },
            icon: {
              path: google.maps.SymbolPath.CIRCLE,
              scale: 13,
              fillColor: (r.hours ?? 24) < 12 ? '#d4d4d8' : r.value > limits[0] ? '#f87171' : r.value > limits[1] ? '#fbbf24' : '#34d399',
              fillOpacity: 1,
              strokeColor: r.uploaded ? '#2563eb' : '#ffffff',
              strokeWeight: r.uploaded ? 3 : 2,
            },
          });
          marker.addListener('click', () => onMapClickRef.current([r.lat, r.lon]));
          return marker;
        });
      })
      .catch(() => {}); // the map works without the circles
    return () => {
      abort.abort();
      setNoReadings(false);
      markers.forEach((m) => m.setMap(null));
    };
  }, [mapInstance, selectedDate, selectedPollutant]);

  // Our mobile unit's road sections, as small diamonds without the limit colours: it never decides whether the limit was kept
  const [driveDays, setDriveDays] = useState<string[] | null>(null); // set when the chosen day has no drive
  const [driveCheck, setDriveCheck] = useState(''); // how the drive compares with our map of that day
  useEffect(() => {
    const google = (window as any).google;
    if (!activeLayers.drive || selectedPollutant !== 'no2' || !mapInstance || !google?.maps || !selectedDate) return;
    const abort = new AbortController();
    let markers: any[] = [];
    fetch(`${POI_API}/api/v1/evidence/drive?date=${selectedDate}`, { signal: abort.signal })
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json();
      })
      .then((sections: DriveSection[]) => {
        if (abort.signal.aborted) return;
        if (sections.length === 0) {
          fetch(`${POI_API}/api/v1/evidence/drive/days`, { signal: abort.signal })
            .then((res) => (res.ok ? res.json() : []))
            .then((days: string[]) => !abort.signal.aborted && setDriveDays(days))
            .catch(() => !abort.signal.aborted && setDriveDays([]));
          return;
        }
        fetch(`${POI_API}/api/v1/evidence/drive/check?date=${selectedDate}`, { signal: abort.signal })
          .then((res) => (res.ok ? res.json() : Promise.reject(new Error(`HTTP ${res.status}`))))
          .then((check: { text: string }) => !abort.signal.aborted && setDriveCheck(check.text))
          .catch((err) => !abort.signal.aborted && console.warn('Drive check unavailable:', err));
        const route = new google.maps.LatLngBounds();
        sections.forEach((s) => route.extend({ lat: s.lat, lng: s.lon }));
        const view = mapInstance.getBounds();
        if (!view?.contains(route.getNorthEast()) || !view.contains(route.getSouthWest())) mapInstance.fitBounds(route, 80);
        markers = sections.map((s) => {
          const label = s.calibrated ? `Our mobile unit, error beside a station ± ${s.error} µg/m³` : 'Our mobile unit, uncalibrated';
          const value = s.calibrated ? `${s.value} µg/m³` : `${s.value > 0 ? '+' : ''}${s.value} % against the same trip, speed and drift removed`;
          const details = `${value} (readings: ${s.readings}, trips: ${s.trips})`;
          const marker = new google.maps.Marker({
            position: { lat: s.lat, lng: s.lon },
            map: mapInstance,
            zIndex: 900, // under the station circles
            title: `${label}: ${details}`,
            icon: {
              path: 'M 0 -6 L 6 0 L 0 6 L -6 0 Z',
              fillColor: s.calibrated || s.value > 0 ? '#1e3a8a' : '#93c5fd',
              fillOpacity: 1,
              strokeColor: '#ffffff',
              strokeWeight: 1.5,
            },
          });
          marker.addListener('click', () => {
            infoWindowRef.current?.setOptions({
              headerContent: label,
              content: `<div style="font-family: ui-sans-serif, system-ui, sans-serif; font-size: 11px; padding: 6px 8px; background: var(--color-panel); color: var(--color-fg); border: 1px solid var(--color-line); border-radius: 6px;">${details}</div>`,
            });
            infoWindowRef.current?.open(mapInstance, marker);
          });
          return marker;
        });
      })
      .catch((err) => {
        if (!abort.signal.aborted) console.warn('Mobile unit unavailable:', err);
      });
    return () => {
      abort.abort();
      setDriveDays(null);
      setDriveCheck('');
      markers.forEach((m) => m.setMap(null));
    };
  }, [activeLayers.drive, mapInstance, selectedDate, selectedPollutant]);

  // 6. Render LAYER 3: Wind Vector Advection Arrows
  useEffect(() => {
    const map = mapInstance;
    const google = (window as any).google;
    if (!map || !google?.maps) return;

    windMarkersRef.current.forEach((marker) => marker.setMap(null));
    windMarkersRef.current = [];

    if (activeLayers.windVectors) {
      windArrows.forEach((w) => {
        const speed = Math.hypot(w.u, w.v).toFixed(1);
        const heading = Math.round((Math.atan2(w.u, w.v) * 180) / Math.PI + 360) % 360; // direction it blows towards
        const marker = new google.maps.Marker({
          position: { lat: w.lat, lng: w.lng },
          icon: {
            path: 'M 0 -11 L 2.5 0 L 0.8 0 L 0.8 9 L -0.8 9 L -0.8 0 L -2.5 0 Z',
            fillColor: '#38bdf8',
            fillOpacity: 0.85,
            strokeColor: '#0284c7',
            strokeWeight: 0.8,
            scale: 1.1,
            rotation: heading,
            anchor: new google.maps.Point(0, 0),
          },
          map: map,
          title: `Wind: ${speed} m/s towards ${heading}°`,
        });

        marker.addListener('click', () => {
          if (infoWindowRef.current) {
            const content = `
              <div style="font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; font-size: 11px; padding: 6px 8px; background: var(--color-panel); color: var(--color-fg); border: 1px solid var(--color-line); border-radius: 6px;">
                <div style="color: var(--color-fg); font-family: ui-monospace, monospace; font-size: 12px; margin-bottom: 2px;">
                  Speed: <strong>${speed} m/s</strong>
                </div>
                <div style="color: var(--color-fg-muted); font-family: ui-monospace, monospace; font-size: 10px;">
                  Blowing towards ${heading}° · ${selectedDate ?? ''}, satellite pass
                </div>
              </div>
            `;
            infoWindowRef.current.setOptions({ headerContent: 'Wind at 10 m', content });
            infoWindowRef.current.open(map, marker);
          }
        });

        windMarkersRef.current.push(marker);
      });
    }

    return () => {
      windMarkersRef.current.forEach((marker) => marker.setMap(null));
      windMarkersRef.current = [];
    };
  }, [activeLayers.windVectors, windArrows, mapInstance, selectedDate]);

  // 7. Render LAYER 4: Pollution Source POIs (Factories, Highways, Power Plants)
  useEffect(() => {
    const map = mapInstance;
    const google = (window as any).google;
    if (!map || !google?.maps) return;

    const clear = () => {
      poiMarkersRef.current.forEach((marker) => marker.setMap(null));
      poiMarkersRef.current = [];
    };
    clear();
    if (!activeLayers.pois) return;

    const addMarker = (poi: POISource) => {
      const markerColor =
        poi.category === 'POWER_PLANT'
          ? '#f43f5e'
          : poi.category === 'TRAFFIC_CORRIDOR'
          ? '#38bdf8'
          : poi.category === 'FACTORY'
          ? '#fbbf24'
          : '#c084fc';

      const marker = new google.maps.Marker({
        position: { lat: poi.coordinates[0], lng: poi.coordinates[1] },
        icon: {
          path: google.maps.SymbolPath.CIRCLE,
          scale: 5.5,
          fillColor: markerColor,
          fillOpacity: 0.9,
          strokeColor: '#090d16',
          strokeWeight: 1.5,
        },
        map: map,
        title: poi.name,
      });

      marker.addListener('click', () => {
        if (onSelectSource) {
          onSelectSource(poi);
        }
        if (infoWindowRef.current) {
          const content = `
            <div style="font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; font-size: 11px; max-width: 250px; padding: 6px 8px; background: var(--color-panel); color: var(--color-fg); border: 1px solid var(--color-line); border-radius: 6px;">
              <div style="display: flex; align-items: center; margin-bottom: 4px;">
                <span style="font-size: 9px; font-family: ui-monospace, monospace; text-transform: uppercase; color: var(--color-fg-muted); background: var(--color-line); padding: 1px 4px; border-radius: 2px;">
                  ${escapeHtml(poi.category.replace('_', ' '))}
                </span>
              </div>
              <p style="font-size: 10px; color: var(--color-fg); line-height: 1.4;">
                ${escapeHtml(poi.details)}
              </p>
            </div>
          `;
          infoWindowRef.current.setOptions({ headerContent: poi.name, content });
          infoWindowRef.current.open(map, marker);
        }
      });

      poiMarkersRef.current.push(marker);
    };
    const addCorridor = (c: Corridor) => {
      const line = new google.maps.Polyline({
        path: c.path.map(([lat, lng]) => ({ lat, lng })),
        strokeColor: c.kind === 'railway' ? '#94a3b8' : '#38bdf8',
        strokeOpacity: 0.75,
        strokeWeight: c.kind === 'motorway' ? 3 : 2,
        map,
      });
      line.addListener('click', (e: { latLng: unknown }) => {
        if (!infoWindowRef.current) return;
        infoWindowRef.current.setOptions({
          headerContent: c.name,
          content: `<div style="font-family: ui-sans-serif, system-ui, sans-serif; font-size: 11px; padding: 6px 8px; background: var(--color-panel); color: var(--color-fg); border: 1px solid var(--color-line); border-radius: 6px;"><span style="color:var(--color-fg-muted)">${c.kind === 'railway' ? 'Railway corridor' : `Traffic corridor (${escapeHtml(c.kind)})`} · OpenStreetMap</span></div>`,
        });
        infoWindowRef.current.setPosition(e.latLng);
        infoWindowRef.current.open(map);
      });
      poiMarkersRef.current.push(line);
    };
    const draw = (points: POISource[], corridors: Corridor[]) => {
      clear();
      corridors.forEach(addCorridor);
      points.forEach(addMarker);
      KNOWN_POIS.forEach(addMarker); // curated sources stay on top
    };

    // All mapped industries, power plants and corridors in the visible area (OpenStreetMap, cached by the backend)
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const load = async () => {
      const bounds = map.getBounds();
      if (!bounds) return;
      const sw = bounds.getSouthWest();
      const ne = bounds.getNorthEast();
      const bbox = [sw.lng(), sw.lat(), ne.lng(), ne.lat()];
      if (bbox[2] - bbox[0] > 1 || bbox[3] - bbox[1] > 1) {
        draw([], []); // zoomed too far out for every source: curated ones only
        return;
      }
      if (!poiMarkersRef.current.length) draw([], []); // curated sources right away while the full set loads
      try {
        const token = typeof window !== 'undefined' ? localStorage.getItem('access_token') : null;
        const res = await fetch(`${POI_API}/api/v1/analyze/pois?bbox=${bbox.map((v) => v.toFixed(4)).join(',')}`, {
          headers: token ? { Authorization: `Bearer ${token}` } : {},
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        if (!cancelled) draw(data.points ?? [], data.corridors ?? []);
      } catch (err) {
        console.warn('Point sources unavailable; showing the curated list:', err);
        if (!cancelled) draw([], []);
      }
    };
    const idle = map.addListener('idle', () => {
      clearTimeout(timer);
      timer = setTimeout(load, 600);
    });
    load();

    return () => {
      cancelled = true;
      clearTimeout(timer);
      idle.remove();
      clear();
    };
  }, [activeLayers.pois, mapInstance]);

  // 8. Render Selected Coords Pinpoint Marker
  useEffect(() => {
    const map = mapInstance;
    const google = (window as any).google;
    if (!map || !google?.maps) return;

    if (selectedMarkerRef.current) {
      selectedMarkerRef.current.setMap(null);
      selectedMarkerRef.current = null;
    }
    if (selectedPulseCircleRef.current) {
      selectedPulseCircleRef.current.setMap(null);
      selectedPulseCircleRef.current = null;
    }

    if (selectedCoords) {
      const pulseCircle = new google.maps.Circle({
        strokeColor: '#3b82f6',
        strokeOpacity: 0.8,
        strokeWeight: 1.5,
        fillColor: '#3b82f6',
        fillOpacity: 0.15,
        map: map,
        center: { lat: selectedCoords[0], lng: selectedCoords[1] },
        radius: 350,
      });

      const marker = new google.maps.Marker({
        position: { lat: selectedCoords[0], lng: selectedCoords[1] },
        icon: {
          path: google.maps.SymbolPath.CIRCLE,
          scale: 9,
          fillColor: '#3b82f6',
          fillOpacity: 1.0,
          strokeColor: '#ffffff',
          strokeWeight: 3,
        },
        zIndex: 9999,
        map: map,
        title: 'Pinpoint Target',
      });

      marker.addListener('click', () => {
        if (infoWindowRef.current) {
          const content = `
            <div style="font-family: inherit; font-size: 12px; font-family: monospace; padding: 4px 6px;">
              <div style="color: var(--color-fg);">
                ${selectedCoords[0].toFixed(4)}°N, ${selectedCoords[1].toFixed(4)}°E
              </div>
            </div>
          `;
          infoWindowRef.current.setOptions({ headerContent: 'Pinpointed target', content });
          infoWindowRef.current.open(map, marker);
        }
      });

      selectedMarkerRef.current = marker;
      selectedPulseCircleRef.current = pulseCircle;
    }

    return () => {
      if (selectedMarkerRef.current) {
        selectedMarkerRef.current.setMap(null);
        selectedMarkerRef.current = null;
      }
      if (selectedPulseCircleRef.current) {
        selectedPulseCircleRef.current.setMap(null);
        selectedPulseCircleRef.current = null;
      }
    };
  }, [selectedCoords, mapInstance]);

  return (
    <div className="relative w-full h-full bg-core">
      <div ref={mapContainerRef} className="w-full h-full" />
      <div className="absolute bottom-8 left-4 max-w-[16rem] space-y-1.5 max-xl:bottom-auto max-xl:top-[13.5rem]">
        {noReadings && (
          <p role="status" className="bg-panel/95 border border-line rounded-md px-2.5 py-1.5 text-[11px] text-zinc-300 shadow-xl">
            No CPCB station readings for this day yet. Pick an earlier day to see them as numbered circles.
          </p>
        )}
        {driveCheck && (
          <p role="status" className="bg-panel/95 border border-line rounded-md px-2.5 py-1.5 text-[11px] text-zinc-300 shadow-xl">
            {driveCheck}
          </p>
        )}
        {driveDays && (
          <p role="status" className="bg-panel/95 border border-line rounded-md px-2.5 py-1.5 text-[11px] text-zinc-300 shadow-xl">
            No drive of our mobile unit on this day.{driveDays.length > 0 && ` Choose ${driveDays.join(' or ')} to see one.`}
          </p>
        )}
      </div>
    </div>
  );
}
