'use client';

import React, { useEffect, useMemo, useState } from 'react';
import Link from 'next/link';
import { Layers, ChevronDown, Bot, Sparkles, LogIn, LogOut, User as UserIcon } from 'lucide-react';
import Sidebar from './components/Sidebar';
import MapView from './components/MapView';
import LocationSearch from './components/LocationSearch';
import TrendPanel from './components/TrendPanel';
import ReportGenerator from './components/ReportGenerator';
import PollutantSelector, { POLLUTANT_DEFS } from './components/PollutantSelector';
import SourcePopup from './components/SourcePopup';
import { calculateAttribution, complianceOf, getHazardCategory, PRESET_REGIONS } from '@/lib/constants';
import { PinpointAttributionResult, POISource } from '@/lib/types';
import { useAuth } from '@/lib/auth-context';

const API_BASE = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

/** GET /api/v1/trends/point: the uploaded day's value at the point and the forecast model's predictions. */
interface PointForecast {
  key: string;
  date: string;
  inside: boolean;
  /** Fully cloudy day without a model estimate, or the request failed: the fields below are missing. */
  no_data?: boolean;
  estimated: boolean;
  preliminary?: boolean;
  dataset_id: string;
  value: number;
  horizons: { hours: number; no2?: number; value?: number; confidence: number }[];
  wind: { speed: number; deg: number; direction: string; assumed: boolean };
}

function authHeaders(): Record<string, string> {
  const token = typeof window !== 'undefined' ? localStorage.getItem('access_token') : null;
  return token ? { Authorization: `Bearer ${token}` } : {};
}

export default function HomePage() {
  const { isAuthenticated, displayName, signOut } = useAuth();
  const [mapCenter, setMapCenter] = useState<[number, number]>(PRESET_REGIONS[0].center);
  const [mapZoom, setMapZoom] = useState<number>(PRESET_REGIONS[0].zoom);
  const [selectedLocationName, setSelectedLocationName] = useState<string>('Shivaji Park, Mumbai');
  const [selectedCoords, setSelectedCoords] = useState<[number, number] | null>(PRESET_REGIONS[0].center);
  const [timeOffsetHours, setTimeOffsetHours] = useState<number>(0);
  const [mapTypeId, setMapTypeId] = useState<'roadmap' | 'satellite' | 'hybrid' | 'terrain'>('roadmap');
  const [isMapTypeOpen, setIsMapTypeOpen] = useState<boolean>(false);
  const [isReportOpen, setIsReportOpen] = useState<boolean>(false);
  const mapTypeDropdownRef = React.useRef<HTMLDivElement>(null);

  React.useEffect(() => {
    function handleClickOutside(e: MouseEvent) {
      if (mapTypeDropdownRef.current && !mapTypeDropdownRef.current.contains(e.target as Node)) {
        setIsMapTypeOpen(false);
      }
    }
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, []);

  // Active layers state - kept OFF by default on startup
  const [activeLayers, setActiveLayers] = useState({
    downscaled: false,
    rawCoarse: false,
    cloudFilled: false,
    windVectors: false,
    pois: false,
    drive: false,
  });

  // Selected pollutant state ('no2' | 'pm25' | 'pm10' | 'so2' | 'o3' | 'co')
  const [selectedPollutant, setSelectedPollutant] = useState<string>('no2');

  // Active emission source clicked by user for agentic assessment
  const [activeSource, setActiveSource] = useState<POISource | null>(null);

  // Pinpoint intelligence analysis data
  // Uploaded days (same source as the Plume Flow page) and the one shown on the map / in the pinpoint card
  const [availableDates, setAvailableDates] = useState<string[]>([]);
  const [selectedDate, setSelectedDate] = useState<string>('');
  const [datesReady, setDatesReady] = useState<boolean>(false);
  const [pointForecast, setPointForecast] = useState<PointForecast | null>(null);

  useEffect(() => {
    let cancelled = false;
    const url = `${API_BASE}/api/v1/downscale/dates?pollutant=${encodeURIComponent(selectedPollutant)}`;
    fetch(url, { headers: authHeaders() })
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (!cancelled && Array.isArray(data?.dates) && data.dates.length > 0) {
          setAvailableDates(data.dates);
          setSelectedDate((current) => (current && data.dates.includes(current) ? current : data.default_date));
        }
      })
      .catch((err) => console.warn('Could not load uploaded dates:', err))
      .finally(() => !cancelled && setDatesReady(true));
    return () => {
      cancelled = true;
    };
  }, [selectedPollutant]);

  // Value at the pin for the selected day + the forecasting model's predictions
  const pointKey = selectedCoords && selectedDate ? `${selectedCoords[0]},${selectedCoords[1]},${selectedDate},${selectedPollutant}` : '';
  useEffect(() => {
    if (!pointKey || !selectedCoords) return;
    let cancelled = false;
    const [lat, lon] = selectedCoords;
    fetch(`${API_BASE}/api/v1/trends/point?lat=${lat}&lon=${lon}&date=${selectedDate}&pollutant=${encodeURIComponent(selectedPollutant)}`, { headers: authHeaders() })
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (!cancelled) setPointForecast({ ...(data ?? { no_data: true }), key: pointKey });
      })
      .catch((err) => {
        console.warn('Point forecast unavailable:', err);
        if (!cancelled) setPointForecast({ no_data: true, key: pointKey } as PointForecast);
      });
    return () => {
      cancelled = true;
    };
  }, [pointKey, selectedCoords, selectedDate, selectedPollutant]);

  const [trendData, setTrendData] = useState<PinpointAttributionResult | null>(() =>
    calculateAttribution(PRESET_REGIONS[0].center[0], PRESET_REGIONS[0].center[1], 'Shivaji Park, Mumbai', 'no2')
  );

  // Keep trendData updated when selectedPollutant changes
  useEffect(() => {
    if (!selectedCoords || activeSource) return; // a site's panel is open in its place
    setTrendData(calculateAttribution(selectedCoords[0], selectedCoords[1], selectedLocationName, selectedPollutant));
  }, [selectedPollutant]);

  const pinpointData = useMemo<PinpointAttributionResult | null>(() => {
    if (!trendData) return null;
    const pf = pointForecast;
    if (datesReady && !pointKey) return { ...trendData, dataStatus: 'none' };
    if (!pf || pf.key !== pointKey) return trendData;
    if (pf.no_data || !pf.inside) return { ...trendData, dataStatus: 'none' };
    const current = Math.round(pf.value);
    const hazard = getHazardCategory(current, selectedPollutant);
    const forecast = [{ hours: 0, value: current }, ...pf.horizons].map((h) => {
      const v = Math.round(h.value ?? current);
      return {
        timeOffsetHours: h.hours,
        label: h.hours ? `+${h.hours} Hours` : 'Current',
        no2Value: v,
        value: v,
        dispersionFactor: current ? Math.round((v / current) * 100) / 100 : 1,
        projectedAQI: v,
      };
    });
    return {
      ...trendData,
      currentNO2: current,
      currentValue: current,
      hazardBand: hazard.category,
      forecast,
      windVector: { speed: pf.wind.speed, direction: `${pf.wind.direction} (${pf.wind.deg}°)`, deg: pf.wind.deg, assumed: pf.wind.assumed },
      regulatoryCompliance: complianceOf(current, selectedPollutant),
      estimated: pf.estimated,
      preliminary: pf.preliminary,
      datasetId: pf.dataset_id,
      dataStatus: 'ok',
    };
  }, [trendData, pointForecast, pointKey, datesReady, selectedPollutant]);

  // Handle toggling of individual map layers
  const handleToggleLayer = (
    layerKey: 'downscaled' | 'rawCoarse' | 'cloudFilled' | 'windVectors' | 'pois' | 'drive'
  ) => {
    setActiveLayers((prev) => ({
      ...prev,
      [layerKey]: !prev[layerKey],
    }));
  };

  // Handle clicking benchmark preset regions
  const handleSelectRegion = (coords: [number, number], zoom: number) => {
    setMapCenter(coords);
    setMapZoom(zoom);
    setSelectedCoords(coords);
    const region = PRESET_REGIONS.find(
      (r) => r.center[0] === coords[0] && r.center[1] === coords[1]
    );
    const name = region?.name || 'Selected Benchmark Region';
    setSelectedLocationName(name);
    setActiveSource(null);
    setTrendData(calculateAttribution(coords[0], coords[1], name, selectedPollutant));
  };

  // Handle selecting from location search bar or geocoding
  const handleSelectLocation = (name: string, coords: [number, number]) => {
    setMapCenter(coords);
    setMapZoom(14); // Fixed locality level
    setSelectedCoords(coords);
    setSelectedLocationName(name);
    setActiveSource(null);
    setTrendData(calculateAttribution(coords[0], coords[1], name, selectedPollutant));
  };

  // Handle clicking directly on map coordinates (pin drop)
  const handleMapClick = (coords: [number, number]) => {
    setSelectedCoords(coords);
    setMapCenter(coords);
    const customName = `Pinpoint (${coords[0].toFixed(3)}°N, ${coords[1].toFixed(3)}°E)`;
    setSelectedLocationName(customName);
    setActiveSource(null);
    setTrendData(calculateAttribution(coords[0], coords[1], customName, selectedPollutant));
  };

  return (
    <div className="flex h-full w-full overflow-hidden bg-core">
      {/* Fixed Left Navigation & Controls */}
      <Sidebar
        activeLayers={activeLayers}
        onToggleLayer={handleToggleLayer}
        onSelectRegion={handleSelectRegion}
        selectedCoords={selectedCoords}
        selectedLocationName={selectedLocationName}
        selectedPollutant={selectedPollutant}
      />

      {/* Main Map Canvas Area */}
      <main className="relative flex-1 h-full w-full overflow-hidden">
        {/* Above the details panels (z-30, z-40), so its menus open over them. Floating Top Bar: Immediately to the right of the left slider at the top */}
        <div className={`absolute top-4 left-4 z-[45] flex flex-wrap items-center gap-2.5 pointer-events-none [&>*]:pointer-events-auto ${isAuthenticated ? 'right-64' : 'right-32'}`}>
          {/* AI Bot Agent Icon - outside the left slider, to its right at the top */}
          <button
            id="ai-agent-bot-icon"
            onClick={() => setIsReportOpen(!isReportOpen)}
            className={`relative w-10 h-10 rounded-lg flex items-center justify-center shadow-xl backdrop-blur-md transition-all cursor-pointer select-none shrink-0 group border ${
              isReportOpen
                ? 'bg-blue-600/35 border-blue-400 text-fg shadow-blue-500/30 ring-2 ring-blue-400/50'
                : 'bg-surface/95 border-line-strong hover:border-blue-400/80 hover:bg-raised text-blue-400 hover:text-blue-300'
            }`}
            title="AirQ Insight AI Agent (Chat, Analyse & PDF)"
            aria-label="AirQ Insight AI Agent"
          >
            <Bot className="w-5 h-5 transition-transform group-hover:scale-110" />
            <span className="absolute -top-1 -right-1 flex h-2.5 w-2.5">
              <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75"></span>
              <span className="relative inline-flex rounded-full h-2.5 w-2.5 bg-emerald-500 border border-line"></span>
            </span>
          </button>

          <LocationSearch
            onSelectLocation={handleSelectLocation}
            selectedLocationName={selectedLocationName}
          />

          {/* Pollutant Selector */}
          <PollutantSelector
            selected={selectedPollutant}
            onChange={(p) => setSelectedPollutant(p)}
          />

          {/* Satellite / Ingest Status Box */}
          <div className="hidden 2xl:flex items-center gap-2 h-10 px-3 bg-surface/95 border border-line-strong rounded-md text-xs shadow-xl backdrop-blur-md shrink-0 whitespace-nowrap select-none">
            <span className="w-2 h-2 rounded-full bg-blue-500 animate-pulse shrink-0" />
            <span className="font-mono text-zinc-300 text-xs whitespace-nowrap">
              {POLLUTANT_DEFS.find((d) => d.key === selectedPollutant)?.formula || 'NO₂'} L3 / ERA5 Ingest
            </span>
          </div>

          {/* Map Type Dropdown - exact h-10, px-3, whitespace-nowrap */}
          <div ref={mapTypeDropdownRef} className="relative shrink-0">
            <button
              onClick={() => setIsMapTypeOpen(!isMapTypeOpen)}
              className="flex items-center gap-2 h-10 px-3 bg-surface/95 border border-line-strong rounded-md text-xs shadow-xl backdrop-blur-md hover:border-line-strong hover:bg-raised text-zinc-200 transition-colors cursor-pointer shrink-0 whitespace-nowrap select-none"
            >
              <Layers className="w-4 h-4 text-blue-400 shrink-0" />
              <span className="font-medium text-xs whitespace-nowrap">
                {mapTypeId === 'roadmap'
                  ? 'Street Map'
                  : mapTypeId.charAt(0).toUpperCase() + mapTypeId.slice(1)}
              </span>
              <ChevronDown className="w-3.5 h-3.5 text-zinc-400 shrink-0" />
            </button>

            {isMapTypeOpen && (
              <div className="absolute top-full left-0 mt-1.5 w-36 bg-surface border border-line-strong rounded-md shadow-2xl overflow-hidden z-50 py-1">
                {(
                  [
                    { id: 'roadmap', label: 'Street Map' },
                    { id: 'satellite', label: 'Satellite' },
                    { id: 'hybrid', label: 'Hybrid' },
                    { id: 'terrain', label: 'Terrain' },
                  ] as const
                ).map((item) => (
                  <button
                    key={item.id}
                    onClick={() => {
                      setMapTypeId(item.id);
                      setIsMapTypeOpen(false);
                    }}
                    className={`w-full text-left px-3 py-2 text-xs flex items-center justify-between hover:bg-raised transition-colors cursor-pointer whitespace-nowrap ${
                      mapTypeId === item.id
                        ? 'text-blue-400 font-semibold bg-surface'
                        : 'text-zinc-300'
                    }`}
                  >
                    <span>{item.label}</span>
                    {mapTypeId === item.id && (
                      <span className="w-1.5 h-1.5 rounded-full bg-blue-400 shrink-0" />
                    )}
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>

        {/* Top Right Header Controls: Login / Account Action */}
        <div className="absolute top-4 right-4 z-30 flex items-center gap-2">
          {isAuthenticated ? (
            <div className="flex items-center gap-2 h-10 px-3 bg-surface/95 border border-line-strong rounded-md text-xs shadow-xl backdrop-blur-md select-none">
              <div className="w-6 h-6 rounded-full bg-blue-600/30 border border-blue-500/40 flex items-center justify-center text-blue-400 font-semibold text-[11px]">
                {displayName.charAt(0).toUpperCase()}
              </div>
              <span className="font-medium text-zinc-200 text-xs max-w-[130px] truncate" title={displayName}>
                {displayName}
              </span>
              <button
                onClick={() => signOut()}
                className="ml-1 p-1 text-zinc-400 hover:text-rose-400 hover:bg-rose-500/10 rounded transition-colors cursor-pointer"
                title="Sign Out"
                aria-label="Sign Out"
              >
                <LogOut className="w-3.5 h-3.5" />
              </button>
            </div>
          ) : (
            <Link
              href="/login"
              id="top-right-login-btn"
              className="flex items-center gap-2 h-10 px-4 bg-blue-600 hover:bg-blue-500 text-white font-medium text-xs rounded-md shadow-xl transition-all duration-150 border border-blue-400/40 hover:border-blue-300 hover:shadow-blue-500/25 active:scale-[0.98] select-none shrink-0"
              title="Sign in to your account"
            >
              <LogIn className="w-3.5 h-3.5 shrink-0" />
              <span>Login</span>
            </Link>
          )}
        </div>

        {/* The Google Maps Component */}
        <MapView
          center={mapCenter}
          zoom={mapZoom}
          activeLayers={activeLayers}
          selectedCoords={selectedCoords}
          onMapClick={handleMapClick}
          timeOffsetHours={timeOffsetHours}
          mapTypeId={mapTypeId}
          selectedDate={datesReady ? selectedDate || undefined : ''}
          selectedPollutant={selectedPollutant}
          onSelectSource={(source) => {
            setActiveSource(source);
            setTrendData(null); // one panel at a time
          }}
        />

        {/* Floating Emission Source Assessment Popup */}
        {activeSource && (
          <SourcePopup
            // a fresh panel per question, so a late answer never shows under another site's name
            key={`${activeSource.id}|${activeSource.coordinates}|${selectedPollutant}|${selectedDate}`}
            sourceId={activeSource.id || null}
            sourceName={activeSource.name}
            sourceCategory={activeSource.category}
            sourceLat={activeSource.coordinates[0]}
            sourceLon={activeSource.coordinates[1]}
            sourceDetails={activeSource.details}
            selectedPollutant={selectedPollutant}
            selectedDate={selectedDate || '2025-11-05'}
            onClose={() => setActiveSource(null)}
          />
        )}

        {/* Slide-in Trend & Attribution Panel */}
        {trendData && (
          <TrendPanel
            data={pinpointData}
            onClose={() => setTrendData(null)}
            onTimeSliderChange={(offset) => setTimeOffsetHours(offset)}
            dates={availableDates}
            selectedDate={selectedDate}
            onDateChange={setSelectedDate}
          />
        )}

        {/* Area Air Quality Report Agent (Analyse & PDF) Modal */}
        <ReportGenerator
          isOpen={isReportOpen}
          onClose={() => setIsReportOpen(false)}
          locationName={selectedLocationName}
          coords={selectedCoords}
          availableDates={availableDates}
          selectedDate={selectedDate || undefined}
          onDateChange={setSelectedDate}
        />
      </main>
    </div>
  );
}
