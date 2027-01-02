'use client';

import React, { useRef, useEffect, useState, useCallback, useMemo } from 'react';
import { currentTheme, useTheme, type Theme } from '@/lib/theme';
import ThemeToggle from '@/app/components/ThemeToggle';
import { useRouter, useSearchParams } from 'next/navigation';
import { Map, Marker, Popup, setWorkerUrl } from 'maplibre-gl';
import 'maplibre-gl/dist/maplibre-gl.css';
import {
  Layers,
  ArrowLeft,
  Info,
  Database,
  AlertTriangle,
  FileCode,
  CheckCircle2,
  X,
  Satellite,
  Radio,
} from 'lucide-react';

import HeatmapCanvas from './HeatmapCanvas';
import PlayerControls from './PlayerControls';
import RegionInfo from './RegionInfo';
import ColorScale from './ColorScale';

import { useGeoTiffLoader, type Frame } from './useGeoTiffLoader';
import { useAnimationEngine } from './useAnimationEngine';
import { WeatherCredit } from '../../components/LiveStationCheck';
import { useLiveFrames, warningEnd, type LiveCity } from './useLiveFrames';
import { DEFAULT_BBOX, USE_STUB_DATA, generateSyntheticTimestamps } from './stubs';

// Initialize MapLibre Worker from local public bundle
setWorkerUrl('/maplibre/maplibre-gl-worker.mjs');

const API_BASE = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';
const MUMBAI_CENTER: [number, number] = [72.85, 19.05];
const INITIAL_ZOOM = 9;
const LIVE_ZOOM = 9.9;
const LIVE_CITIES: { key: LiveCity; label: string; center: [number, number] }[] = [
  { key: 'mumbai', label: 'CPCB Mumbai', center: [72.945, 19.08] },
  { key: 'delhi', label: 'CPCB Delhi', center: [77.095, 28.62] },
];

interface PollutantDef {
  key: string;
  name: string;
  formula: string;
  hasRasters: boolean;
  units: string;
  measurementType: string;
  sourceDesc: string;
}

const POLLUTANTS: PollutantDef[] = [
  {
    key: 'no2',
    name: 'Nitrogen Dioxide',
    formula: 'NO₂',
    hasRasters: true,
    units: 'µmol/m²',
    measurementType: 'satellite_column',
    sourceDesc: 'Sentinel-5P TROPOMI OFFL L3 Tropospheric Column',
  },
  {
    key: 'pm25',
    name: 'Fine Particulate Matter',
    formula: 'PM₂.₅',
    hasRasters: true,
    units: 'µg/m³',
    measurementType: 'surface_concentration',
    sourceDesc: 'CAMS European/Global NRT Analysis (Surface PM2.5)',
  },
  {
    key: 'pm10',
    name: 'Particulate Matter 10',
    formula: 'PM₁₀',
    hasRasters: true,
    units: 'µg/m³',
    measurementType: 'surface_concentration',
    sourceDesc: 'CAMS European/Global NRT Analysis (Surface PM10)',
  },
  {
    key: 'so2',
    name: 'Sulfur Dioxide',
    formula: 'SO₂',
    hasRasters: true,
    units: 'µg/m³',
    measurementType: 'surface_concentration',
    sourceDesc: 'CAMS European/Global NRT Analysis (Surface SO2)',
  },
  {
    key: 'co',
    name: 'Carbon Monoxide',
    formula: 'CO',
    hasRasters: true,
    units: 'µg/m³',
    measurementType: 'surface_concentration',
    sourceDesc: 'CAMS European/Global NRT Analysis (Surface CO)',
  },
  {
    key: 'o3',
    name: 'Ground-Level Ozone',
    formula: 'O₃',
    hasRasters: true,
    units: 'µg/m³',
    measurementType: 'surface_concentration',
    sourceDesc: 'CAMS European/Global NRT Analysis (Surface O3)',
  },
];

const BASE_STYLE: Record<Theme, string> = {
  light: 'https://tiles.openfreemap.org/styles/liberty',
  dark: 'https://tiles.openfreemap.org/styles/dark',
};

interface StationRecord {
  period: string; station: string; lat: number; lon: number; days_above: number; days: number; highest: number;
}

const indianTime = (ms: number) =>
  new Date(ms).toLocaleString('en-IN', { timeZone: 'Asia/Kolkata', day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit', hour12: false });

/** Player texts for station data, in Indian time: "31 Dec, 03:00 IST" and "+6h forecast" or "-3h measured". */
function livePlayer(latest?: string, frame?: { time: string; forecast: boolean }, model?: string) {
  if (!latest || !frame) return { time: 'Loading…', lead: '–', method: 'CPCB stations' };
  const at = new Date(frame.time);
  const hours = Math.round((at.getTime() - new Date(latest).getTime()) / 3_600_000);
  return {
    time: `${at.toLocaleString('en-GB', { day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit' })} IST`,
    lead: frame.forecast ? `+${hours}h forecast` : hours ? `${hours}h measured` : `Latest reading, ${Math.max(0, Math.round((Date.now() - at.getTime()) / 3_600_000))}h old`,
    method: frame.forecast ? `${model} forecast` : 'CPCB readings',
  };
}

const NO_TIMES: string[] = [];
const NO_FRAMES = new globalThis.Map<string, Frame>();

export default function VisualizationMap() {
  const router = useRouter();
  const searchParams = useSearchParams();

  const requested = searchParams?.get('dataset') || 'no2_latest';
  const initialLive = LIVE_CITIES.find((c) => `live_${c.key}` === requested);
  const initialDataset = initialLive ? 'no2_latest' : requested;
  const initialPollutant = searchParams?.get('pollutant') || 'no2';

  const mapContainerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<Map | null>(null);
  const workerRef = useRef<Worker | null>(null);

  // Pollutant & Dataset selection state
  const [selectedPollutant, setSelectedPollutant] = useState<string>(initialPollutant);
  const [datasetId, setDatasetId] = useState<string>(initialDataset);
  const [showScienceTooltip, setShowScienceTooltip] = useState(false);
  const [unsupportedModalOpen, setUnsupportedModalOpen] = useState(false);
  const [unsupportedPol, setUnsupportedPol] = useState<PollutantDef | null>(null);

  // Application State
  const [availableDates, setAvailableDates] = useState<string[]>([]);
  const [preliminary, setPreliminary] = useState<string[]>([]);
  const [selectedDate, setSelectedDate] = useState<string>('');
  const [isLoadingDate, setIsLoadingDate] = useState(false);
  const [timestamps, setTimestamps] = useState<string[]>([]);
  const [currentNo2, setCurrentNo2] = useState<Float32Array | null>(null);
  const [currentBbox, setCurrentBbox] = useState<[number, number, number, number] | null>(DEFAULT_BBOX);
  const [gridWidth, setGridWidth] = useState(100);
  const [gridHeight, setGridHeight] = useState(100);
  const [isPlaying, setIsPlaying] = useState(true);
  const [speedMultiplier, setSpeedMultiplier] = useState<1 | 2 | 4 | 10>(1);
  const [opacity, setOpacity] = useState(0.75);
  // Live CPCB readings of a city instead of the stored satellite days (?dataset=live_mumbai)
  const [liveCity, setLiveCity] = useState<LiveCity | null>(initialLive?.key ?? null);

  const activePolDef = useMemo(() => {
    const def = POLLUTANTS.find((p) => p.key === selectedPollutant) || POLLUTANTS[0];
    return liveCity ? { ...def, units: 'µg/m³', measurementType: 'live_station' } : def;
  }, [selectedPollutant, liveCity]);

  // 1. Initialize Web Worker on client mount
  useEffect(() => {
    try {
      const worker = new Worker(new URL('./AdvectionWorker.ts', import.meta.url), {
        type: 'module',
      });
      workerRef.current = worker;
    } catch (err) {
      console.error('Failed to initialize AdvectionWorker:', err);
    }

    return () => {
      if (workerRef.current) {
        workerRef.current.terminate();
        workerRef.current = null;
      }
    };
  }, []);

  // 2. Fetch available dates for active dataset & pollutant
  useEffect(() => {
    let isCancelled = false;

    async function loadDates() {
      try {
        const token = typeof window !== 'undefined' ? localStorage.getItem('access_token') : null;
        const headers: Record<string, string> = {};
        if (token) headers['Authorization'] = `Bearer ${token}`;

        // The eight samples are a dataset of their own; everything else shows all uploaded periods in one calendar
        const samples = datasetId === 'no2_samples_8day';
        const res = await fetch(
          samples
            ? `${API_BASE}/api/v1/historical/${datasetId}/${selectedPollutant}/coverage`
            : `${API_BASE}/api/v1/downscale/dates?pollutant=${encodeURIComponent(selectedPollutant)}`,
          { headers },
        );
        if (!res.ok || isCancelled) return;
        const data = await res.json();
        const dates: string[] = samples
          ? data.dates.filter((d: { available: boolean }) => d.available).map((d: { date: string }) => d.date)
          : data.dates;
        if (isCancelled || !dates.length) return;
        setAvailableDates(dates);
        setPreliminary(data.preliminary ?? []);
        // A dataset opened from the list starts in its own period
        const period = datasetId.match(/_(20\d\d)$/)?.[1];
        setSelectedDate((current) => {
          if (dates.includes(current)) return current;
          const inPeriod = period && !data.default_date?.startsWith(period) ? dates.filter((d) => d.startsWith(period)).pop() : null;
          return inPeriod ?? data.default_date ?? dates[dates.length - 1];
        });
      } catch (err) {
        console.warn('Could not load dates from backend, please check the backend:', err);
      }
    }

    loadDates();
    return () => {
      isCancelled = true;
    };
  }, [datasetId, selectedPollutant]);

  // 3. Update 30-minute timestamp intervals whenever selectedDate changes
  useEffect(() => {
    if (!selectedDate) return; // the dates are still loading
    setIsLoadingDate(true);
    const newTimestamps = generateSyntheticTimestamps(48, selectedDate);
    setTimestamps(newTimestamps);
    const timer = setTimeout(() => {
      setIsLoadingDate(false);
    }, 200);
    return () => clearTimeout(timer);
  }, [selectedDate]);

  // 4. Initialize MapLibre GL Map
  useEffect(() => {
    if (!mapContainerRef.current || mapRef.current) return;

    const map = new Map({
      container: mapContainerRef.current,
      style: BASE_STYLE[currentTheme()],
      center: initialLive?.center ?? MUMBAI_CENTER,
      zoom: initialLive ? LIVE_ZOOM : INITIAL_ZOOM,
      pitch: 0,
      bearing: 0,
      attributionControl: false,
    });

    mapRef.current = map;

    return () => {
      map.remove();
      mapRef.current = null;
    };
  }, []);

  // The heatmap is a canvas above the map, so changing the base map keeps it
  const theme = useTheme();
  const shownTheme = useRef<Theme>(null);
  useEffect(() => {
    if (shownTheme.current && shownTheme.current !== theme) mapRef.current?.setStyle(BASE_STYLE[theme]);
    shownTheme.current = theme;
  }, [theme]);

  // 5. Data loader hook for GeoTIFF frame acquisition & caching
  const satellite = useGeoTiffLoader(timestamps, datasetId, selectedPollutant);
  const { live, loadFrame: loadLiveFrame, failed: liveFailed } = useLiveFrames(liveCity, selectedPollutant);
  const shownTimes = liveCity ? (live?.timestamps ?? NO_TIMES) : timestamps;

  // 6. Callback triggered by animation loop whenever advected grid is ready for display
  const handleFrameReady = useCallback(
    (
      no2: Float32Array,
      bbox: [number, number, number, number],
      width: number,
      height: number
    ) => {
      setCurrentNo2(no2);
      setCurrentBbox(bbox);
      setGridWidth(width);
      setGridHeight(height);
    },
    []
  );

  // 7. Animation Engine hook driving timeline progress and the wind-advection worker
  const { currentIndex, t, seek } = useAnimationEngine({
    timestamps: shownTimes,
    frames: liveCity ? (live?.grids ?? NO_FRAMES) : satellite.frames,
    loadFrame: liveCity ? loadLiveFrame : satellite.loadFrame,
    workerRef,
    isPlaying,
    speedMultiplier,
    onFrameReady: handleFrameReady,
  });

  // Live data opens at the latest reading, not 24 h earlier
  const mayStayHigh = live?.may_stay_high;
  const liveFrame = live?.frames[Math.min(currentIndex, live.frames.length - 1)];
  useEffect(() => {
    if (!live) return;
    const next = live.frames.findIndex((f) => f.forecast);
    seek((next < 0 ? live.frames.length : next) - 1);
  }, [live, seek]);

  // One dot per CPCB station with its value at the shown hour
  const dotsRef = useRef<HTMLElement[]>([]);
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !live) return;
    const markers = live.stations.map((s, i) => {
      const el = document.createElement('div');
      const high = live.may_stay_high?.stations.find((h) => h.index === i);
      el.className = `rounded-full border border-line px-1.5 py-0.5 text-[10px] font-mono font-bold shadow ${high ? 'bg-red-700 text-white z-[12]' : 'bg-panel/95 text-fg z-[11]'}`;
      el.title = high ? `${s.name}: averaged ${Math.round(high.mean)} µg/m³ over 24 hours, may stay high until ${indianTime(warningEnd(live.latest_reading))}` : s.name;
      return new Marker({ element: el }).setLngLat([s.lon, s.lat]).addTo(map);
    });
    dotsRef.current = markers.map((m) => m.getElement());
    return () => markers.forEach((m) => m.remove());
  }, [live]);
  useEffect(() => {
    dotsRef.current.forEach((el, i) => {
      const value = liveFrame?.stations[i];
      el.textContent = value == null ? '–' : String(Math.round(value));
    });
  }, [liveFrame]);

  // On satellite NO₂ days: how often each CPCB station measured more than the limit in that period (no prediction)
  const [stationRecord, setStationRecord] = useState<StationRecord[]>([]);
  useEffect(() => {
    fetch(`${API_BASE}/api/v1/evidence/stations`)
      .then((r) => (r.ok ? r.json() : Promise.reject(r.status)))
      .then(setStationRecord)
      .catch(() => {}); // the map works without the dots
  }, []);
  const recordPeriod = !liveCity && selectedPollutant === 'no2' && timestamps.length ? `Nov-Dec ${timestamps[0].slice(0, 4)}` : '';
  const shownRecord = useMemo(() => stationRecord.filter((s) => s.period === recordPeriod), [stationRecord, recordPeriod]);
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    const markers = shownRecord.map((s) => {
      const el = document.createElement('button');
      const color = s.days_above ? 'bg-red-700 text-white z-[12]' : 'bg-panel/95 text-fg z-[11]';
      el.className = `rounded-full border border-line px-1.5 py-0.5 text-[10px] font-mono font-bold shadow cursor-pointer ${color}`;
      el.textContent = `${s.days_above}/${s.days}`;
      const text = `${s.station}: above 80 µg/m³ on ${s.days_above} of ${s.days} measured days, ${s.period}. Highest day: ${Math.round(s.highest)} µg/m³.`;
      el.title = text;
      const popup = new Popup({ offset: 14, className: 'z-[13]' }).setText(text);
      popup.on('open', () => popup.getElement()?.style.setProperty('color', '#18181b')); // the popup is white in both themes
      return new Marker({ element: el }).setLngLat([s.lon, s.lat]).setPopup(popup).addTo(map);
    });
    return () => markers.forEach((m) => m.remove());
  }, [shownRecord]);

  const handleSelectLive = (city: LiveCity | null) => {
    setCurrentNo2(null);
    setLiveCity(city);
    const center = LIVE_CITIES.find((c) => c.key === city)?.center ?? MUMBAI_CENTER;
    mapRef.current?.jumpTo({ center, zoom: city ? LIVE_ZOOM : INITIAL_ZOOM });
  };

  const handleSelectPollutant = (pol: PollutantDef) => {
    if (!pol.hasRasters) {
      setUnsupportedPol(pol);
      setUnsupportedModalOpen(true);
      return;
    }
    // Clear stale raster immediately so the old pollutant's heatmap
    // doesn't persist while the new dataset loads.
    setCurrentNo2(null);
    setCurrentBbox(DEFAULT_BBOX);
    setSelectedPollutant(pol.key);
    if (pol.key === 'no2') {
      setDatasetId('no2_latest');
    } else {
      setDatasetId(`${pol.key}_cams_latest`);
    }
  };

  const handleSelectDataset = (newDsId: string) => {
    if (liveCity) handleSelectLive(null);
    setDatasetId(newDsId);
  };

  return (
    <div className="relative w-full h-full overflow-hidden bg-core select-none">
      {/* MapLibre container, without a z-index so that its station dots can lie above the heatmap (z-10) */}
      <div ref={mapContainerRef} className="absolute inset-0 w-full h-full" />

      {/* Layer 10: Canvas 2D Advected Heatmap Overlay */}
      <HeatmapCanvas
        no2={currentNo2}
        bbox={currentBbox}
        width={gridWidth}
        height={gridHeight}
        mapRef={mapRef}
        opacity={liveCity ? opacity * 0.65 : opacity} // softer: between stations it is a rough estimate
        pollutant={selectedPollutant}
      />

      {/* Layer 20: Top Navigation & Multi-Pollutant Control Bar */}
      <div className="absolute top-4 left-4 right-4 z-30 flex flex-wrap items-center justify-between gap-3 pointer-events-none">
        {/* Left: Back Button + Dataset Selector */}
        <div className="flex items-center gap-2 pointer-events-auto">
          <button
            onClick={() => router.back()}
            className="flex items-center gap-1.5 px-3 py-2 rounded-xl bg-panel/95 hover:bg-raised text-zinc-300 hover:text-fg border border-line shadow-2xl backdrop-blur-md text-xs font-medium transition-colors cursor-pointer group"
            aria-label="Go back to previous page"
          >
            <ArrowLeft className="w-4 h-4 text-zinc-400 group-hover:text-blue-400 group-hover:-translate-x-0.5 transition-transform" />
            <span>Back</span>
          </button>
          <ThemeToggle className="shadow-2xl" />

          {/* Dataset Switcher */}
            <div className="flex items-center bg-panel/95 border border-line rounded-xl p-1 shadow-2xl backdrop-blur-md">
              {LIVE_CITIES.slice(0, liveCity ? undefined : 1).map((c) => (
                <button
                  key={c.key}
                  onClick={() => handleSelectLive(c.key)}
                  className={`flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-xs font-medium transition-all ${
                    liveCity === c.key ? 'bg-blue-600 text-white shadow-sm' : 'text-zinc-400 hover:text-zinc-200'
                  }`}
                >
                  <Radio className="w-3.5 h-3.5" />
                  <span>{liveCity ? c.label : 'CPCB stations'}</span>
                </button>
              ))}
              <button
                onClick={() => handleSelectDataset(selectedPollutant === 'no2' ? 'no2_latest' : `${selectedPollutant}_cams_latest`)}
                className={`flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-xs font-medium transition-all ${
                  !liveCity && datasetId !== 'no2_samples_8day'
                    ? 'bg-blue-600 text-white shadow-sm'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                <Database className="w-3.5 h-3.5" />
                <span>Satellite Days</span>
              </button>
              {selectedPollutant === 'no2' && <button
                onClick={() => handleSelectDataset('no2_samples_8day')}
                className={`flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-xs font-medium transition-all ${
                  !liveCity && datasetId === 'no2_samples_8day'
                    ? 'bg-blue-600 text-white shadow-sm'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                <Satellite className="w-3.5 h-3.5" />
                <span>8-Day Samples</span>
              </button>}
            </div>
        </div>

        {/* Center: Multi-Pollutant Selector Bar */}
        <div className="flex items-center gap-1 bg-panel/95 border border-line rounded-xl p-1 shadow-2xl backdrop-blur-md pointer-events-auto">
          {POLLUTANTS.map((pol) => {
            const isSelected = selectedPollutant === pol.key;
            return (
              <button
                key={pol.key}
                onClick={() => handleSelectPollutant(pol)}
                className={`px-3 py-1.5 rounded-lg text-xs font-bold transition-all flex items-center gap-1.5 cursor-pointer ${
                  isSelected
                    ? 'bg-blue-600 text-white shadow-md'
                    : pol.hasRasters
                    ? 'text-zinc-200 hover:bg-raised'
                    : 'text-zinc-500 hover:text-zinc-300 hover:bg-surface'
                }`}
                title={pol.hasRasters ? `${pol.name} (Satellite Ready)` : `${pol.name} (Rasters Unavailable)`}
              >
                <span>{pol.formula}</span>
                {pol.hasRasters ? (
                  <span className="w-1.5 h-1.5 rounded-full bg-emerald-400" />
                ) : (
                  <span className="w-1.5 h-1.5 rounded-full bg-zinc-600" />
                )}
              </button>
            );
          })}
        </div>

        {/* Right: Scientific Measurement Badge & Opacity */}
        <div className="flex items-center gap-2 pointer-events-auto">
          {/* Scientific Measurement Badge */}
          <div className="relative">
            <button
              onClick={() => setShowScienceTooltip((prev) => !prev)}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-panel/95 border border-amber-500/30 text-amber-300 shadow-2xl backdrop-blur-md text-xs font-mono font-medium hover:bg-amber-500/10 transition-colors"
            >
              <Info className="w-3.5 h-3.5 text-amber-400" />
              <span className="hidden md:inline">
                {activePolDef.measurementType === 'satellite_column'
                  ? 'Tropospheric Column'
                  : liveCity
                  ? 'CPCB Stations'
                  : 'Surface Concentration'}
              </span>
              <span className="text-[10px] bg-amber-500/20 px-1 py-0.2 rounded border border-amber-500/30">
                {activePolDef.units}
              </span>
            </button>

            {/* Scientific Explanation Popover */}
            {showScienceTooltip && (
              <div className="absolute right-0 top-10 w-72 p-3.5 bg-surface border border-amber-500/40 rounded-xl shadow-2xl text-xs text-zinc-300 space-y-2 z-50">
                <div className="flex items-center justify-between text-amber-300 font-semibold text-[11px]">
                  <span>Scientific Measurement Notice</span>
                  <button onClick={() => setShowScienceTooltip(false)} className="text-zinc-400 hover:text-zinc-200">
                    ✕
                  </button>
                </div>
                {activePolDef.measurementType === 'satellite_column' ? (
                  <>
                    <p className="text-[11px] leading-relaxed">
                      Sentinel-5P TROPOMI measures <strong className="text-amber-200">atmospheric column density ({activePolDef.units})</strong> across the vertical troposphere.
                    </p>
                    <p className="text-[11px] text-zinc-400 leading-relaxed">
                      This represents integrated molecules per unit area, <span className="underline decoration-amber-400">not surface concentration (µg/m³)</span> at human breathing height. Cloud-masked pixels are masked to null.
                    </p>
                  </>
                ) : liveCity ? (
                  <>
                    <p className="text-[11px] leading-relaxed">
                      Hourly <strong className="text-amber-200">ground-level readings ({activePolDef.units})</strong> of the CPCB stations (dots), spread between them.
                      {live && live.frames.some((f) => f.forecast) && ' The next 24 hours are a forecast.'}
                    </p>
                    <p className="text-[11px] text-zinc-400 leading-relaxed">
                      Between stations the map is a rough estimate (typical NO₂ error 19–28 µg/m³). Readings reach us 2 to 10 hours late.
                    </p>
                    {live?.accuracy?.weather && <WeatherCredit />}
                  </>
                ) : (
                  <>
                    <p className="text-[11px] leading-relaxed">
                      CAMS reanalysis provides modelled <strong className="text-amber-200">surface ambient concentration ({activePolDef.units})</strong> at 2m breathing level.
                    </p>
                    <p className="text-[11px] text-zinc-400 leading-relaxed">
                      Evaluated against CPCB NAAQS thresholds. Chemical dispersion depends on local topography and diurnal boundary layer dynamics.
                    </p>
                  </>
                )}
              </div>
            )}
          </div>

          {/* Heatmap Opacity Control */}
          <div className="bg-panel/95 backdrop-blur-md border border-line rounded-xl p-2.5 shadow-2xl text-fg flex items-center gap-2">
            <Layers className="w-3.5 h-3.5 text-blue-400" />
            <input
              type="range"
              min="0"
              max="100"
              value={Math.round(opacity * 100)}
              onChange={(e) => setOpacity(Number(e.target.value) / 100)}
              className="w-20 sm:w-24 h-1.5 bg-raised rounded-lg appearance-none cursor-pointer accent-blue-500"
            />
            <span className="text-xs font-mono font-bold text-blue-400 w-8 text-right">
              {Math.round(opacity * 100)}%
            </span>
          </div>
        </div>
      </div>

      {/* Layer 20: Region & Telemetry Info Panel (Top-Left under Back button) */}
      <div className="absolute top-32 min-[1580px]:top-20 left-4 z-20">
        <RegionInfo
          bbox={currentBbox}
          no2={currentNo2}
          availableDates={liveCity ? [] : availableDates}
          selectedDate={selectedDate}
          onDateChange={setSelectedDate}
          isLoadingDate={isLoadingDate}
          preliminary={!liveCity && preliminary.includes(selectedDate)}
          sourceLabel={!liveCity ? undefined : liveFrame?.forecast ? 'Station Forecast' : 'CPCB Readings'}
          regionLabel={liveCity ? LIVE_CITIES.find((c) => c.key === liveCity)?.label : undefined}
          pollutant={activePolDef.key}
          pollutantName={activePolDef.formula}
          units={activePolDef.units}
          measurementType={activePolDef.measurementType}
          datasetName={
            datasetId === 'no2_samples_8day'
              ? '8-Day Samples (NO₂)'
              : `${availableDates.length}-Day ${selectedPollutant === 'no2' ? 'Sentinel-5P' : 'CAMS'} (${activePolDef.formula})`
          }
        />
      </div>

      {/* Layer 20: NO₂ Atmospheric Legend Scale (Bottom-Right) */}
      <ColorScale
        pollutant={activePolDef.key}
        units={activePolDef.units}
        measurementType={activePolDef.measurementType}
      />

      {/* Layer 20: Interactive Player Controls Panel (Fixed Bottom) */}
      <PlayerControls
        timestamps={shownTimes}
        live={liveCity ? livePlayer(live?.latest_reading, liveFrame, live?.model) : undefined}
        currentIndex={currentIndex}
        t={t}
        isPlaying={isPlaying}
        speedMultiplier={speedMultiplier}
        onPlayPause={() => setIsPlaying((p) => !p)}
        onSpeedChange={setSpeedMultiplier}
        onSeek={seek}
        availableDates={liveCity ? [] : availableDates}
        selectedDate={selectedDate}
        onDateChange={setSelectedDate}
        isLoadingDate={isLoadingDate}
      />

      {shownRecord.length > 0 && (
        <p className="hidden md:block absolute bottom-24 left-4 z-20 max-w-xs bg-panel/95 border border-line rounded-xl px-3 py-2 text-[11px] text-zinc-300 shadow-2xl">
          <strong className="text-fg">CPCB stations, {recordPeriod}:</strong> days measured above 80 µg/m³ / days measured. Red: at least one
          day above. Click one for details. Past readings, not a forecast.
        </p>
      )}

      {mayStayHigh && live && (
        <p role="status" className="hidden md:block absolute bottom-24 left-4 z-20 max-w-xs bg-panel/95 border border-line rounded-xl px-3 py-2 text-[11px] text-zinc-300 shadow-2xl">
          {mayStayHigh.stations.length > 0 ? (
            <>
              <strong className="text-fg">May stay high until {indianTime(warningEnd(live.latest_reading))} (red): </strong>
              {mayStayHigh.stations.map((h) => `${live.stations[h.index].name.split(',')[0]} (${Math.round(h.mean)})`).join(', ')}. Average NO₂ was
              above {mayStayHigh.limit} µg/m³ in the 24 hours to {indianTime(warningEnd(live.latest_reading) - 24 * 3600_000)}.
            </>
          ) : mayStayHigh.judged > 0 ? (
            <>
              <strong className="text-fg">No high-NO₂ warning.</strong> None of the {mayStayHigh.judged} CPCB stations with enough readings averaged above{' '}
              {mayStayHigh.limit} µg/m³ in the 24 hours to {indianTime(warningEnd(live.latest_reading) - 24 * 3600_000)}. A new high day can still start.
            </>
          ) : (
            <strong className="text-fg">Too few CPCB readings for a high-NO₂ warning.</strong>
          )}{' '}
          Simple rule, not AI: in {mayStayHigh.period}, {mayStayHigh.right}% of its warnings were right and it caught {mayStayHigh.found}% of the high periods.
        </p>
      )}

      {!liveCity && satellite.error && !currentNo2 && (
        <div role="alert" className="absolute top-1/2 left-1/2 -translate-x-1/2 z-30 bg-panel/95 border border-line rounded-xl px-4 py-3 text-xs text-fg shadow-2xl">
          {satellite.error}
        </div>
      )}

      {live?.stored_example && (
        <p role="status" className="pointer-events-none absolute top-20 left-1/2 -translate-x-1/2 z-30 bg-panel/95 border border-amber-500/40 rounded-xl px-4 py-2 text-xs text-amber-300 shadow-2xl">
          Stored example, not live: CPCB readings and forecast of {indianTime(Date.parse(`${live.latest_reading}+05:30`))}.
        </p>
      )}

      {liveCity && !live && (
        <div role="status" className="absolute top-1/2 left-1/2 -translate-x-1/2 z-30 bg-panel/95 border border-line rounded-xl px-4 py-3 text-xs text-fg shadow-2xl">
          {liveFailed ? 'CPCB readings are not available right now. The satellite maps still work.' : 'Loading the latest CPCB readings, up to a minute the first time…'}
        </div>
      )}

      {/* Unsupported Pollutant Modal */}
      {unsupportedModalOpen && unsupportedPol && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-sm p-4">
          <div className="w-full max-w-md bg-surface border border-amber-500/40 rounded-2xl p-6 shadow-2xl text-zinc-100 space-y-4">
            <div className="flex items-start justify-between">
              <div className="flex items-center gap-3">
                <span className="p-2.5 rounded-xl bg-amber-500/10 border border-amber-500/30 text-amber-400">
                  <AlertTriangle className="w-5 h-5" />
                </span>
                <div>
                  <h3 className="text-base font-bold text-zinc-100">
                    No Historical Rasters for {unsupportedPol.formula}
                  </h3>
                  <p className="text-xs text-zinc-400">{unsupportedPol.name}</p>
                </div>
              </div>
              <button
                onClick={() => setUnsupportedModalOpen(false)}
                className="text-zinc-400 hover:text-zinc-200 transition-colors"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            <div className="space-y-3 text-xs text-zinc-300 leading-relaxed bg-core p-3.5 rounded-xl border border-line">
              <p>
                <strong className="text-amber-300">Scientific Integrity Notice:</strong> For the period 1 November–31 December 2025, this repository only contains validated <strong className="text-zinc-100">Sentinel-5P NO₂ tropospheric column rasters</strong> over Mumbai.
              </p>
              <p className="text-zinc-400">
                Rasters for {unsupportedPol.name} ({unsupportedPol.formula}) are not bundled in this repo and cannot be fabricated.
              </p>
              <div className="pt-2 border-t border-line space-y-1 font-mono text-[11px] text-blue-400">
                <div className="flex items-center gap-1.5">
                  <FileCode className="w-3.5 h-3.5" />
                  <span>Acquisition Workflow: <code>backend/scripts/acquire_historical_pollutants.py</code></span>
                </div>
              </div>
            </div>

            <div className="flex items-center justify-end gap-3 pt-2">
              <button
                onClick={() => setUnsupportedModalOpen(false)}
                className="px-4 py-2 rounded-xl bg-zinc-800 hover:bg-zinc-700 text-zinc-200 text-xs font-semibold transition-colors"
              >
                Close
              </button>
              <button
                onClick={() => {
                  setUnsupportedModalOpen(false);
                  setSelectedPollutant('no2');
                }}
                className="px-4 py-2 rounded-xl bg-blue-600 hover:bg-blue-500 text-white text-xs font-semibold shadow-md transition-colors"
              >
                Switch to NO₂ (Available)
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
