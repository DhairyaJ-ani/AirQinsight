'use client';

import React, { useEffect, useRef, useState, useCallback, useMemo } from 'react';
import {
  Sliders,
  Wind,
  Layers,
  Play,
  RotateCcw,
  Download,
  AlertTriangle,
  Factory,
  Shield,
  ShieldAlert,
  ShieldCheck,
  CheckCircle2,
  XCircle,
  Users,
  Compass,
  Flame,
  Activity,
  Zap,
  SplitSquareVertical,
  Maximize2,
  ChevronRight,
  Info,
  Loader2,
  Radio,
  FileText,
  MapPin,
  ExternalLink,
  Sparkles,
  Calendar,
  Eye,
} from 'lucide-react';
import Navbar from '../components/Navbar';
import { loadGoogleMaps, mapThemeOptions } from '@/lib/googleMaps';
import { currentTheme, useTheme } from '@/lib/theme';
import { createNO2HeatmapOverlay, INO2HeatmapOverlay } from '../components/NO2HeatmapOverlay';
import DatePicker from '../visualization/_components/DatePicker';
import DriversPanel, { type MapDrivers } from './_components/DriversPanel';
import { PRESET_REGIONS, KNOWN_POIS } from '@/lib/constants';

const API_BASE = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

interface FacilityNode {
  id: string;
  name: string;
  category: 'FACTORY' | 'TRAFFIC_CORRIDOR' | 'POWER_PLANT' | 'CONSTRUCTION_SITE';
  coordinates: [number, number]; // [lat, lng]
  emissionFactor: number; // 0.0 to 2.0 (1.0 = baseline)
  baselineFactor: number;
  active: boolean;
  details: string;
}

interface SimulationImpactData {
  baseline_peak_no2: number;
  simulated_peak_no2: number;
  peak_no2_change_ugm3: number;
  peak_no2_change_pct: number;
  baseline_mean_no2: number;
  simulated_mean_no2: number;
  mean_no2_change_ugm3: number;
  mean_no2_change_pct: number;
  baseline_exposed_pop: number | null;
  simulated_exposed_pop: number | null;
  exposed_pop_change: number | null;
  exposed_pop_change_pct: number | null;
  baseline_who_exposed_pop: number | null;
  simulated_who_exposed_pop: number | null;
  who_exposed_pop_change: number | null;
  plume_displacement_km: number;
  plume_heading_deg: number;
  baseline_compliance: string;
  stations_above?: string[]; // CPCB stations over the limit that day, "name value"
  simulated_compliance: string;
  compliance_improved: boolean;
  executive_summary: string;
  policy_recommendation: string;
}

/** "+1.2K" / "-2.3M"; undefined (no chip) when there is no population map. */
const signedCount = (n: number | null) =>
  n === null ? undefined : n.toLocaleString('en', { notation: 'compact', maximumFractionDigits: 1, signDisplay: 'exceptZero' });

/** One KPI of the bottom bar: small label, then the value with its unit, and a change chip that never wraps. */
function KpiCard({
  label,
  value,
  unit,
  change,
  good,
  note,
  status,
  statusText,
}: {
  label: string;
  value?: string;
  unit?: string;
  change?: string;
  good?: boolean;
  note?: string;
  status?: 'ok' | 'warn' | 'bad';
  statusText?: string;
}) {
  const statusStyle =
    status === 'ok'
      ? 'text-emerald-300 bg-emerald-500/10 border-emerald-500/30'
      : status === 'warn'
        ? 'text-amber-300 bg-amber-500/10 border-amber-500/30'
        : 'text-rose-300 bg-rose-500/10 border-rose-500/30';
  const StatusIcon = status === 'ok' ? CheckCircle2 : status === 'warn' ? AlertTriangle : XCircle;
  return (
    <div className="flex-1 basis-[9.5rem] min-w-[9.5rem] px-2.5 py-1.5 rounded-lg bg-core/70 border border-line space-y-1">
      <div className="text-[10px] uppercase font-mono text-zinc-400 truncate">{label}</div>
      {status ? (
        <span className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded border text-[11px] font-mono font-bold whitespace-nowrap ${statusStyle}`}>
          <StatusIcon className="w-3.5 h-3.5 shrink-0" />
          {statusText}
        </span>
      ) : (
        <div className="flex items-baseline gap-1.5 min-w-0">
          <span className="text-base font-bold font-mono text-fg whitespace-nowrap">{value}</span>
          {unit && <span className="text-[10px] text-zinc-400 shrink-0">{unit}</span>}
          {change && (
            <span
              className={`ml-auto shrink-0 px-1.5 py-0.5 rounded text-[10px] font-mono font-semibold whitespace-nowrap ${
                good ? 'text-emerald-300 bg-emerald-500/10' : 'text-rose-300 bg-rose-500/10'
              }`}
            >
              {change}
            </span>
          )}
          {note && <span className="ml-auto shrink-0 text-[10px] font-mono text-zinc-400 whitespace-nowrap">{note}</span>}
        </div>
      )}
    </div>
  );
}

const NOT_YET = 'not yet'; // the first run has not finished
const UNREACHABLE = 'The backend did not answer. Check that it runs, then reload the page.';

export default function SimulatorPage() {
  // Region state
  const [selectedRegionIndex, setSelectedRegionIndex] = useState(0);
  const currentRegion = PRESET_REGIONS[selectedRegionIndex];

  // Date selection state
  const [availableDates, setAvailableDates] = useState<string[]>([]);
  const [selectedDate, setSelectedDate] = useState<string>(''); // set once the stored days are known
  // [west, south, east, north] of the simulated grid, from the backend (the uploaded raster's extent)
  const [gridBounds, setGridBounds] = useState<[number, number, number, number] | null>(null);
  const simRunRef = useRef(0);

  // Map state
  const mapContainerRef = useRef<HTMLDivElement>(null);
  const [mapInstance, setMapInstance] = useState<any>(null);
  const mapInstanceRef = useRef<any>(null);
  const heatmapOverlayRef = useRef<INO2HeatmapOverlay | null>(null);
  const facilityMarkersRef = useRef<any[]>([]);
  const hotspotMarkersRef = useRef<any[]>([]);

  // Interactive Popup / Floating card state
  const [selectedFacility, setSelectedFacility] = useState<FacilityNode | null>(null);
  const [popupAnchor, setPopupAnchor] = useState<{ x: number; y: number } | null>(null);
  const popupCardRef = useRef<HTMLDivElement>(null);

  // Simulation View Mode: 'simulated' | 'baseline'
  const [viewMode, setViewMode] = useState<'simulated' | 'baseline'>('simulated');
  const [isSimulating, setIsSimulating] = useState(false);
  const [isDownloadingPdf, setIsDownloadingPdf] = useState(false);
  // the initial impact values are placeholders: only a finished run for the current levers may be exported
  const [reportReady, setReportReady] = useState(false);
  // why the chosen area and day cannot be simulated (no stored map, no finished run yet); null when there is a result
  const [noData, setNoData] = useState<string | null>(NOT_YET);
  // clouds hid the whole area: the map is the downscaling model's gap-filled estimate
  const [estimated, setEstimated] = useState(false);
  const [showFacilities, setShowFacilities] = useState(true);

  // Environmental Weather Levers
  const [windSpeed, setWindSpeed] = useState(1.0); // 0.2x to 3.0x
  const [windDirection, setWindDirection] = useState(0); // -180 to +180 deg
  const [temperatureDelta, setTemperatureDelta] = useState(0); // -5 to +5 C
  const [humidity, setHumidity] = useState(65); // 20% to 100%
  const [rainfall, setRainfall] = useState(0); // 0 to 40 mm/h
  const [blhFactor, setBlhFactor] = useState(1.0); // 0.3x to 2.5x

  // Emission Levers
  const [trafficEmission, setTrafficEmission] = useState(1.0); // 0.0 to 2.5
  const [industrialEmission, setIndustrialEmission] = useState(1.0);
  const [powerPlantEmission, setPowerPlantEmission] = useState(1.0);
  const [constructionEmission, setConstructionEmission] = useState(1.0);
  const [backgroundEmission, setBackgroundEmission] = useState(1.0);

  // Editable Facilities Nodes filtered to the current active region
  const [facilities, setFacilities] = useState<FacilityNode[]>(() => {
    return KNOWN_POIS.map((poi) => ({
      id: poi.id,
      name: poi.name,
      category: poi.category,
      coordinates: poi.coordinates,
      emissionFactor: 1.0,
      baselineFactor: 1.0,
      active: true,
      details: poi.details,
    }));
  });

  // Keep facilities in sync when region changes
  useEffect(() => {
    const [cLat, cLng] = currentRegion.center;
    // Sort or filter facilities closest to region (within 60km)
    const regional = KNOWN_POIS.filter((p) => {
      const dLat = Math.abs(p.coordinates[0] - cLat);
      const dLng = Math.abs(p.coordinates[1] - cLng);
      return dLat < 0.6 && dLng < 0.6;
    });
    const nodes: FacilityNode[] = (regional.length > 0 ? regional : KNOWN_POIS.slice(0, 10)).map((poi) => ({
      id: poi.id,
      name: poi.name,
      category: poi.category,
      coordinates: poi.coordinates,
      emissionFactor: 1.0,
      baselineFactor: 1.0,
      active: true,
      details: poi.details,
    }));
    setFacilities(nodes);
  }, [currentRegion]);

  // Current Results from Backend Simulator API
  const [impactData, setImpactData] = useState<SimulationImpactData>({
    baseline_peak_no2: 0,
    simulated_peak_no2: 0,
    peak_no2_change_ugm3: 0,
    peak_no2_change_pct: 0,
    baseline_mean_no2: 0,
    simulated_mean_no2: 0,
    mean_no2_change_ugm3: 0,
    mean_no2_change_pct: 0,
    baseline_exposed_pop: 0,
    simulated_exposed_pop: 0,
    exposed_pop_change: 0,
    exposed_pop_change_pct: 0,
    baseline_who_exposed_pop: 0,
    simulated_who_exposed_pop: 0,
    who_exposed_pop_change: 0,
    plume_displacement_km: 0,
    plume_heading_deg: 0,
    baseline_compliance: '',
    simulated_compliance: '',
    compliance_improved: false,
    executive_summary: '',
    policy_recommendation: '',
  });
  const measuredAbove = impactData.stations_above?.length ? `${impactData.stations_above.length} STATION${impactData.stations_above.length > 1 ? 'S' : ''} ABOVE THAT DAY` : '';

  // SHAP drivers of the day's map at its hotspots; null when the map cannot be explained
  const [drivers, setDrivers] = useState<MapDrivers | null>(null);
  const [selectedHotspot, setSelectedHotspot] = useState(0);
  // Places [lat, lng] the user added next to the map's own hotspots
  const [points, setPoints] = useState<[number, number][]>([]);
  const [addingPoint, setAddingPoint] = useState(false);

  // Grids for heatmap rendering
  const [baselineGrid, setBaselineGrid] = useState<number[][] | null>(null);
  const [simulatedGrid, setSimulatedGrid] = useState<number[][] | null>(null);

  // Fetch available dates on mount
  useEffect(() => {
    fetch(`${API_BASE}/api/v1/downscale/dates`)
      .then((r) => r.json())
      .then((data) => {
        if (data?.dates && Array.isArray(data.dates) && data.dates.length > 0) {
          setAvailableDates(data.dates);
          setSelectedDate(data.default_date ?? data.dates[data.dates.length - 1]);
        } else setNoData('No satellite days are stored.');
      })
      .catch((err) => {
        console.warn('Could not fetch available dates:', err);
        setNoData(UNREACHABLE);
      });
  }, []);

  // Dismiss popup on outside click
  useEffect(() => {
    function handleDocumentClick(e: MouseEvent) {
      if (popupCardRef.current && !popupCardRef.current.contains(e.target as Node)) {
        // Dismiss popup if click outside
        const mapDiv = mapContainerRef.current;
        if (mapDiv && !mapDiv.contains(e.target as Node)) {
          setSelectedFacility(null);
          setPopupAnchor(null);
        }
      }
    }
    document.addEventListener('mousedown', handleDocumentClick);
    return () => document.removeEventListener('mousedown', handleDocumentClick);
  }, []);

  const theme = useTheme();
  useEffect(() => {
    mapInstance?.setOptions(mapThemeOptions(theme));
  }, [theme, mapInstance]);

  // Initialize Google Maps
  useEffect(() => {
    let isCancelled = false;
    loadGoogleMaps()
      .then((googleMaps) => {
        if (isCancelled || !mapContainerRef.current) return;
        if (!mapInstanceRef.current) {
          const map = new googleMaps.Map(mapContainerRef.current, {
            center: { lat: currentRegion.center[0], lng: currentRegion.center[1] },
            zoom: currentRegion.zoom,
            ...mapThemeOptions(currentTheme()),
            mapTypeId: 'roadmap',
            disableDefaultUI: false,
            zoomControl: true,
            mapTypeControl: false,
            streetViewControl: false,
            fullscreenControl: false,
            scaleControl: true,
          });

          // Dismiss popup on map background click
          map.addListener('click', () => {
            setSelectedFacility(null);
            setPopupAnchor(null);
          });

          mapInstanceRef.current = map;
          setMapInstance(map);
        }
      })
      .catch((err) => console.error('Error loading Google Maps for simulator:', err));

    return () => {
      isCancelled = true;
    };
  }, [currentRegion]);

  // Execute simulation against backend API
  const executeSimulation = useCallback(
    async (overrides?: Partial<{
      windSpeed: number;
      windDir: number;
      traffic: number;
      industry: number;
      power: number;
      construction: number;
      rain: number;
      blh: number;
      temp: number;
      humid: number;
      date: string;
      facilityOverrides: FacilityNode[];
      points: [number, number][];
    }>) => {
      // only the newest run may update the page: an older one finishing late (e.g. the previous date,
      // or an earlier slider position) must not overwrite it
      const runId = ++simRunRef.current;
      setIsSimulating(true);
      setReportReady(false);
      const wSpeed = overrides?.windSpeed ?? windSpeed;
      const wDir = overrides?.windDir ?? windDirection;
      const traf = overrides?.traffic ?? trafficEmission;
      const ind = overrides?.industry ?? industrialEmission;
      const pow = overrides?.power ?? powerPlantEmission;
      const con = overrides?.construction ?? constructionEmission;
      const r = overrides?.rain ?? rainfall;
      const b = overrides?.blh ?? blhFactor;
      const t = overrides?.temp ?? temperatureDelta;
      const h = overrides?.humid ?? humidity;
      const targetDate = overrides?.date ?? selectedDate;
      const targetFacs = overrides?.facilityOverrides ?? facilities;

      try {
        const token = typeof window !== 'undefined' ? localStorage.getItem('access_token') : null;
        const res = await fetch(`${API_BASE}/api/v1/simulator/run`, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            ...(token ? { Authorization: `Bearer ${token}` } : {}),
          },
          body: JSON.stringify({
            region_name: currentRegion.name,
            bbox: [
              currentRegion.center[1] - 0.06,
              currentRegion.center[0] - 0.06,
              currentRegion.center[1] + 0.06,
              currentRegion.center[0] + 0.06,
            ].join(','),
            observation_date: targetDate,
            wind_speed_factor: wSpeed,
            wind_direction_delta_deg: wDir,
            temperature_delta_c: t,
            humidity_pct: h,
            rainfall_mm_h: r,
            blh_factor: b,
            traffic_emission_factor: traf,
            industrial_emission_factor: ind,
            power_plant_emission_factor: pow,
            construction_emission_factor: con,
            background_emission_factor: backgroundEmission,
            points: overrides?.points ?? points,
            node_overrides: targetFacs.map((f) => ({
              id: f.id,
              name: f.name,
              emission_factor: f.active ? f.emissionFactor : 0.0,
              coordinates: f.coordinates,
            })),
          }),
        });

        if (res.ok) {
          const data = await res.json();
          if (runId !== simRunRef.current) return;
          if (data.status === 'no_data') {
            setNoData(`${data.message} Choose another date or area.`);
            setBaselineGrid(null);
            setSimulatedGrid(null);
            setDrivers(null);
            return;
          }
          setNoData(null);
          setEstimated(Boolean(data.estimated));
          setDrivers(data.drivers ?? null);
          if (data.impact) {
            setImpactData(data.impact);
            setReportReady(true);
          }
          if (data.baseline_grid) setBaselineGrid(data.baseline_grid);
          if (data.simulated_grid) setSimulatedGrid(data.simulated_grid);
          if (Array.isArray(data.bounds) && data.bounds.length === 4) setGridBounds(data.bounds);
        } else if (runId === simRunRef.current) setNoData((old) => (old === NOT_YET ? UNREACHABLE : old));
      } catch (err) {
        if (runId === simRunRef.current) setNoData((old) => (old === NOT_YET ? UNREACHABLE : old));
        console.warn('Simulator run error, relying on responsive physical fallbacks:', err);
      } finally {
        if (runId === simRunRef.current) setIsSimulating(false);
      }
    },
    [
      windSpeed,
      windDirection,
      temperatureDelta,
      humidity,
      rainfall,
      blhFactor,
      trafficEmission,
      industrialEmission,
      powerPlantEmission,
      constructionEmission,
      backgroundEmission,
      facilities,
      points,
      currentRegion,
      selectedDate,
    ]
  );

  // Initial simulation run on load or date change
  useEffect(() => {
    if (!selectedDate) return;
    setSelectedHotspot(0);
    executeSimulation();
  }, [selectedRegionIndex, selectedDate]);

  // Update canvas heatmap overlay whenever grid or viewMode changes
  useEffect(() => {
    const map = mapInstanceRef.current;
    if (!map) return;

    const grid = viewMode === 'simulated' ? simulatedGrid || baselineGrid : baselineGrid;
    if (!grid || grid.length === 0) {
      heatmapOverlayRef.current?.setMap(null);
      heatmapOverlayRef.current = null;
      return;
    }

    const H = grid.length;
    const W = grid[0].length;
    const flat = new Float32Array(H * W);
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        flat[r * W + c] = grid[r][c];
      }
    }

    const bbox: [number, number, number, number] = gridBounds ?? [
      currentRegion.center[1] - 0.18,
      currentRegion.center[0] - 0.15,
      currentRegion.center[1] + 0.18,
      currentRegion.center[0] + 0.15,
    ];

    if (!heatmapOverlayRef.current) {
      try {
        const overlay = createNO2HeatmapOverlay({
          no2: flat,
          width: W,
          height: H,
          bbox,
          opacity: 0.82,
          palette: 'vivid', // exceedances above 80 µg/m³ turn red, >160 deep red / purple
        });
        overlay.setMap(map);
        heatmapOverlayRef.current = overlay;
      } catch (e) {
        console.warn('Could not initialize heatmap overlay:', e);
      }
    } else {
      heatmapOverlayRef.current.updateData({
        no2: flat,
        width: W,
        height: H,
        bbox,
      });
    }
  }, [simulatedGrid, baselineGrid, viewMode, currentRegion, gridBounds]);

  // "Add point": the next click inside the map's area becomes a numbered point; Escape cancels
  useEffect(() => {
    if (!addingPoint || !mapInstance) return;
    const click = mapInstance.addListener('click', (e: any) => {
      const [lat, lng] = [e.latLng.lat(), e.latLng.lng()];
      if (gridBounds) {
        const [west, south, east, north] = gridBounds;
        if (lng <= west || lng >= east || lat <= south || lat >= north) return;
      }
      const next: [number, number][] = [...points, [lat, lng]];
      setAddingPoint(false);
      setPoints(next);
      setSelectedHotspot(drivers?.hotspots.length ?? 0);
      executeSimulation({ points: next });
    });
    const cancel = (e: KeyboardEvent) => e.key === 'Escape' && setAddingPoint(false);
    window.addEventListener('keydown', cancel);
    mapInstance.setOptions({ draggableCursor: 'crosshair' });
    return () => {
      click.remove();
      window.removeEventListener('keydown', cancel);
      mapInstance.setOptions({ draggableCursor: null });
    };
  }, [addingPoint, mapInstance, gridBounds, points, drivers, executeSimulation]);

  const removePoint = (index: number) => {
    const next = points.filter((_, i) => i !== index);
    setPoints(next);
    setSelectedHotspot(0);
    executeSimulation({ points: next });
  };

  // Numbered markers on the hotspots explained in the drivers panel
  useEffect(() => {
    const google = (window as any).google;
    hotspotMarkersRef.current.forEach((m) => m.setMap(null));
    hotspotMarkersRef.current = [];
    if (!mapInstance || !google?.maps) return;
    drivers?.hotspots.forEach((h, i) => {
      const marker = new google.maps.Marker({
        position: { lat: h.lat, lng: h.lon },
        map: mapInstance,
        title: `${h.point === null ? 'Hotspot' : 'Your point'} ${h.rank}: near ${h.near}, ${h.value.toFixed(1)} µg/m³`,
        label: { text: String(h.rank), color: '#ffffff', fontSize: '12px', fontWeight: '700' },
        icon: {
          path: google.maps.SymbolPath.CIRCLE,
          scale: i === selectedHotspot ? 14 : 11,
          fillColor: h.point === null ? '#be123c' : '#1d4ed8',
          fillOpacity: 1,
          strokeWeight: 2,
          strokeColor: '#ffffff',
        },
      });
      marker.addListener('click', () => setSelectedHotspot(i));
      hotspotMarkersRef.current.push(marker);
    });
  }, [drivers, selectedHotspot, mapInstance]);

  // Render Facility Nodes on Map
  useEffect(() => {
    const map = mapInstanceRef.current;
    const google = (window as any).google;
    if (!map || !google?.maps || !showFacilities) {
      facilityMarkersRef.current.forEach((m) => m.setMap(null));
      facilityMarkersRef.current = [];
      return;
    }

    facilityMarkersRef.current.forEach((m) => m.setMap(null));
    facilityMarkersRef.current = [];

    facilities.forEach((fac) => {
      const marker = new google.maps.Marker({
        position: { lat: fac.coordinates[0], lng: fac.coordinates[1] },
        map,
        title: `${fac.name} (${Math.round(fac.emissionFactor * 100)}%)`,
        icon: {
          path: google.maps.SymbolPath.FORWARD_CLOSED_ARROW,
          scale: 6,
          fillColor: fac.active ? '#3b82f6' : '#71717a',
          fillOpacity: 1,
          strokeWeight: 1.5,
          strokeColor: '#ffffff',
          rotation: 0,
        },
      });

      marker.addListener('click', (e: any) => {
        const mapDiv = mapContainerRef.current;
        if (mapDiv) {
          const rect = mapDiv.getBoundingClientRect();
          if (e.domEvent?.clientX && e.domEvent?.clientY) {
            setPopupAnchor({
              x: e.domEvent.clientX - rect.left,
              y: e.domEvent.clientY - rect.top,
            });
          } else {
            setPopupAnchor({
              x: mapDiv.clientWidth / 2,
              y: Math.max(140, mapDiv.clientHeight / 2 - 80),
            });
          }
        }
        setSelectedFacility(fac);
      });

      facilityMarkersRef.current.push(marker);
    });
  }, [facilities, showFacilities, mapInstance]);

  // Preset Handlers
  const applyPreset = (presetKey: string) => {
    if (presetKey === 'odd_even') {
      setTrafficEmission(0.5);
      setConstructionEmission(0.8);
      executeSimulation({ traffic: 0.5, construction: 0.8 });
    } else if (presetKey === 'industrial_shutdown') {
      setIndustrialEmission(0.3);
      setPowerPlantEmission(0.6);
      setConstructionEmission(0.4);
      executeSimulation({ industry: 0.3, power: 0.6, construction: 0.4 });
    } else if (presetKey === 'monsoon_washout') {
      setRainfall(15.0);
      setWindSpeed(1.35);
      setHumidity(92);
      executeSimulation({ rain: 15.0, windSpeed: 1.35, humid: 92 });
    } else if (presetKey === 'wind_stagnation') {
      setWindSpeed(0.4);
      setBlhFactor(0.5);
      setTemperatureDelta(-3.0);
      executeSimulation({ windSpeed: 0.4, blh: 0.5, temp: -3.0 });
    } else if (presetKey === 'emergency_restrictions') {
      setTrafficEmission(0.4);
      setIndustrialEmission(0.3);
      setPowerPlantEmission(0.5);
      setConstructionEmission(0.0);
      executeSimulation({ traffic: 0.4, industry: 0.3, power: 0.5, construction: 0.0 });
    }
  };

  // Reset controls to baseline
  const resetControls = () => {
    setWindSpeed(1.0);
    setWindDirection(0);
    setTemperatureDelta(0);
    setHumidity(65);
    setRainfall(0);
    setBlhFactor(1.0);
    setTrafficEmission(1.0);
    setIndustrialEmission(1.0);
    setPowerPlantEmission(1.0);
    setConstructionEmission(1.0);
    setBackgroundEmission(1.0);
    const resetFacs = facilities.map((f) => ({ ...f, emissionFactor: 1.0, active: true }));
    setFacilities(resetFacs);
    executeSimulation({
      windSpeed: 1.0,
      windDir: 0,
      temp: 0,
      humid: 65,
      rain: 0,
      blh: 1.0,
      traffic: 1.0,
      industry: 1.0,
      power: 1.0,
      construction: 1.0,
      facilityOverrides: resetFacs,
    });
  };

  // Download high-resolution Unicode PDF Report
  const downloadReportPdf = async () => {
    try {
      setIsDownloadingPdf(true);
      const token = typeof window !== 'undefined' ? localStorage.getItem('access_token') : null;
      const res = await fetch(`${API_BASE}/api/v1/simulator/report`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          ...(token ? { Authorization: `Bearer ${token}` } : {}),
        },
        body: JSON.stringify({
          region_name: currentRegion.name,
          scenario_name: `Policy What-If Simulation Report${estimated ? ' (cloudy day: NO₂ estimated by the model)' : ''}`,
          drivers,
          impact: impactData,
          policy_changes: {
            'Traffic Emission Level': trafficEmission,
            'Industrial Emission Level': industrialEmission,
            'Power Plant Generation Factor': powerPlantEmission,
            'Construction Activity Factor': constructionEmission,
            'Boundary Layer Height': blhFactor,
            'Wind Velocity Factor': windSpeed,
          },
        }),
      });

      if (!res.ok) throw new Error('PDF generation request failed');
      const blob = await res.blob();
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `Simulation_Impact_Report_${currentRegion.name.split(' ')[0]}.pdf`;
      document.body.appendChild(a);
      a.click();
      window.URL.revokeObjectURL(url);
      document.body.removeChild(a);
    } catch (err) {
      console.error('Failed to export PDF simulation report:', err);
    } finally {
      setIsDownloadingPdf(false);
    }
  };

  return (
    <div className="flex flex-col h-screen w-full bg-core text-zinc-100 overflow-hidden font-sans select-none">
      <Navbar />

      {/* Top Bar: Sub-header and Quick Region & Date Selectors */}
      <header className="h-12 w-full bg-panel border-b border-line px-4 flex items-center justify-between shrink-0 z-30">
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-2">
            <span className="w-2 h-2 rounded-full bg-blue-400 animate-pulse" />
            <h1 className="text-xs sm:text-sm font-bold tracking-wide uppercase text-fg flex items-center gap-2 font-mono">
              WHAT-IF POLICY SIMULATOR
              <span className="hidden min-[1500px]:inline whitespace-nowrap px-1.5 py-0.5 rounded bg-blue-500/20 text-blue-300 border border-blue-500/30 text-[10px] font-sans font-semibold">
                COMMAND CENTER MODE
              </span>
            </h1>
          </div>

          {/* Region Selector */}
          <div className="hidden lg:flex items-center gap-1.5 text-[11px] text-zinc-300 border-l border-zinc-700/60 pl-3">
            <span>Region:</span>
            <select
              value={selectedRegionIndex}
              onChange={(e) => setSelectedRegionIndex(Number(e.target.value))}
              className="bg-raised border border-line-strong rounded px-2 py-0.5 text-xs text-fg outline-none focus:border-blue-500"
            >
              {PRESET_REGIONS.map((reg, idx) => (
                <option key={reg.name} value={idx}>
                  {reg.name}
                </option>
              ))}
            </select>
          </div>

          {/* Date Selector */}
          <div className="hidden sm:flex items-center gap-1.5 text-[11px] text-zinc-300 border-l border-zinc-700/60 pl-3">
            <Calendar className="w-3.5 h-3.5 text-blue-400" />
            <span>Date:</span>
            <DatePicker
              availableDates={availableDates.length > 0 ? availableDates : [selectedDate]}
              selectedDate={selectedDate}
              onDateChange={setSelectedDate} // the date effect re-runs the simulation once
              isLoading={isSimulating}
              variant="inline"
            />
          </div>
        </div>

        {/* Quick Action Buttons */}
        <div className="flex items-center gap-2">
          {/* Baseline vs Simulated View Toggle */}
          <div className="flex items-center bg-surface border border-line-strong rounded-lg p-0.5 text-[11px] font-medium">
            <button
              onClick={() => setViewMode('baseline')}
              className={`px-2.5 py-1 rounded-md transition-all ${
                viewMode === 'baseline'
                  ? 'bg-zinc-800 text-fg shadow-sm'
                  : 'text-zinc-400 hover:text-zinc-200'
              }`}
            >
              Baseline
            </button>
            <button
              onClick={() => setViewMode('simulated')}
              className={`px-2.5 py-1 rounded-md transition-all flex items-center gap-1 ${
                viewMode === 'simulated'
                  ? 'bg-blue-600 text-white shadow-sm shadow-blue-600/30 font-semibold'
                  : 'text-zinc-400 hover:text-zinc-200'
              }`}
            >
              <Sparkles className="w-3 h-3 text-blue-300" />
              What-If Simulated
            </button>
          </div>

          <button
            onClick={resetControls}
            title="Reset All Controls to Default Baseline"
            className="p-1.5 rounded-lg border border-line bg-surface text-zinc-400 hover:text-zinc-200 hover:bg-raised transition-colors"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>

          <button
            onClick={downloadReportPdf}
            disabled={isDownloadingPdf || !reportReady}
            aria-label="Export Simulation Report"
            title="Export Simulation Report"
            className="px-3 py-1.5 rounded-lg bg-blue-600 hover:bg-blue-500 text-white text-xs font-medium flex items-center gap-1.5 shadow-sm shadow-blue-600/30 transition-all disabled:opacity-50"
          >
            {isDownloadingPdf ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <Download className="w-3.5 h-3.5" />
            )}
            <span className="hidden min-[1400px]:inline whitespace-nowrap">Export Simulation Report</span>
          </button>
        </div>
      </header>

      {/* Main Command Center Grid: 3-column Layout */}
      <div className="flex-1 w-full flex overflow-hidden relative">
        {/* LEFT COLUMN: Scenario Controls & Levers */}
        <aside className="w-80 h-full bg-panel border-r border-line flex flex-col shrink-0 overflow-y-auto p-3 space-y-4 z-20">
          {/* Presets Header */}
          <div>
            <div className="flex items-center justify-between text-[11px] font-semibold text-zinc-400 uppercase tracking-wider mb-2">
              <span className="flex items-center gap-1.5">
                <Zap className="w-3.5 h-3.5 text-amber-400" />
                Policy Presets
              </span>
              <span className="text-[9px] font-mono text-zinc-500">ONE-CLICK</span>
            </div>
            <div className="grid grid-cols-2 gap-1.5">
              <button
                onClick={() => applyPreset('odd_even')}
                className="px-2.5 py-1.5 text-left text-[11px] rounded bg-raised hover:bg-hover border border-line-strong text-zinc-300 font-medium transition-colors"
              >
                Odd-Even Traffic
              </button>
              <button
                onClick={() => applyPreset('industrial_shutdown')}
                className="px-2.5 py-1.5 text-left text-[11px] rounded bg-raised hover:bg-hover border border-line-strong text-zinc-300 font-medium transition-colors"
              >
                Industrial Shutdown
              </button>
              <button
                onClick={() => applyPreset('monsoon_washout')}
                className="px-2.5 py-1.5 text-left text-[11px] rounded bg-raised hover:bg-hover border border-line-strong text-zinc-300 font-medium transition-colors"
              >
                Monsoon Washout
              </button>
              <button
                onClick={() => applyPreset('wind_stagnation')}
                className="px-2.5 py-1.5 text-left text-[11px] rounded bg-raised hover:bg-hover border border-line-strong text-zinc-300 font-medium transition-colors"
              >
                Wind Stagnation
              </button>
              <button
                onClick={() => applyPreset('emergency_restrictions')}
                className="col-span-2 px-2.5 py-1.5 text-center text-[11px] rounded bg-rose-950/40 hover:bg-rose-900/50 border border-rose-800/40 text-rose-300 font-semibold transition-colors"
              >
                Emergency Restrictions (Stage IV)
              </button>
            </div>
          </div>

          {/* Meteorological Controls */}
          <div className="space-y-3 pt-3 border-t border-line">
            <div className="flex items-center justify-between text-[11px] font-semibold text-zinc-400 uppercase tracking-wider">
              <span className="flex items-center gap-1.5">
                <Wind className="w-3.5 h-3.5 text-cyan-400" />
                Weather & Meteorology
              </span>
            </div>

            {/* Wind Speed Factor */}
            <div className="space-y-1">
              <div className="flex justify-between text-xs">
                <span className="text-zinc-300">Wind Velocity</span>
                <span className="font-mono text-cyan-400 font-semibold">
                  {windSpeed.toFixed(1)}x
                </span>
              </div>
              <input
                type="range"
                min="0.2"
                max="2.5"
                step="0.05"
                value={windSpeed}
                onChange={(e) => {
                  const val = parseFloat(e.target.value);
                  setWindSpeed(val);
                  executeSimulation({ windSpeed: val });
                }}
                className="w-full accent-cyan-400 bg-zinc-800 h-1.5 rounded-lg cursor-pointer"
              />
            </div>

            {/* Wind Direction Delta */}
            <div className="space-y-1">
              <div className="flex justify-between text-xs">
                <span className="text-zinc-300">Wind Heading Delta</span>
                <span className="font-mono text-cyan-400 font-semibold">
                  {windDirection > 0 ? `+${windDirection}°` : `${windDirection}°`}
                </span>
              </div>
              <input
                type="range"
                min="-180"
                max="180"
                step="5"
                value={windDirection}
                onChange={(e) => {
                  const val = parseInt(e.target.value);
                  setWindDirection(val);
                  executeSimulation({ windDir: val });
                }}
                className="w-full accent-cyan-400 bg-zinc-800 h-1.5 rounded-lg cursor-pointer"
              />
            </div>

            {/* Boundary Layer Height */}
            <div className="space-y-1">
              <div className="flex justify-between text-xs">
                <span className="text-zinc-300">Boundary Layer (Mixing)</span>
                <span className="font-mono text-cyan-400 font-semibold">{blhFactor.toFixed(2)}x</span>
              </div>
              <input
                type="range"
                min="0.3"
                max="2.0"
                step="0.05"
                value={blhFactor}
                onChange={(e) => {
                  const val = parseFloat(e.target.value);
                  setBlhFactor(val);
                  executeSimulation({ blh: val });
                }}
                className="w-full accent-cyan-400 bg-zinc-800 h-1.5 rounded-lg cursor-pointer"
              />
            </div>

            {/* Rainfall Scavenging */}
            <div className="space-y-1">
              <div className="flex justify-between text-xs">
                <span className="text-zinc-300">Precipitation Washout</span>
                <span className="font-mono text-cyan-400 font-semibold">{rainfall.toFixed(1)} mm/h</span>
              </div>
              <input
                type="range"
                min="0"
                max="35"
                step="0.5"
                value={rainfall}
                onChange={(e) => {
                  const val = parseFloat(e.target.value);
                  setRainfall(val);
                  executeSimulation({ rain: val });
                }}
                className="w-full accent-cyan-400 bg-zinc-800 h-1.5 rounded-lg cursor-pointer"
              />
            </div>
          </div>

          {/* Sectoral Emissions Levers */}
          <div className="space-y-3 pt-3 border-t border-line">
            <div className="flex items-center justify-between text-[11px] font-semibold text-zinc-400 uppercase tracking-wider">
              <span className="flex items-center gap-1.5">
                <Factory className="w-3.5 h-3.5 text-amber-400" />
                Sector Anthropogenic Levers
              </span>
            </div>
            <p className="text-[11px] text-zinc-400 mb-3">
              Mumbai&apos;s 2023 emission shares (MPCB, with aircraft added by us): traffic 27.1%, industry 16.2%, power 33.4%. Homes, aircraft and other, 23.3%, stay the same.
              In the same study&apos;s own model, short-term traffic measures cut NOₓ at the worst traffic spot from 233 to 156 µg/m³, and power plant and
              large-industry measures from 44 to 29 at theirs.
            </p>

            {/* Vehicular Traffic */}
            <div className="space-y-1">
              <div className="flex justify-between text-xs">
                <span className="text-zinc-300">Vehicular Traffic</span>
                <span className="font-mono text-amber-400 font-semibold">
                  {Math.round(trafficEmission * 100)}%
                </span>
              </div>
              <input
                type="range"
                min="0.0"
                max="2.0"
                step="0.05"
                value={trafficEmission}
                onChange={(e) => {
                  const val = parseFloat(e.target.value);
                  setTrafficEmission(val);
                  executeSimulation({ traffic: val });
                }}
                className="w-full accent-amber-400 bg-zinc-800 h-1.5 rounded-lg cursor-pointer"
              />
            </div>

            {/* Industrial Stacks */}
            <div className="space-y-1">
              <div className="flex justify-between text-xs">
                <span className="text-zinc-300">Industrial Process Stacks</span>
                <span className="font-mono text-amber-400 font-semibold">
                  {Math.round(industrialEmission * 100)}%
                </span>
              </div>
              <input
                type="range"
                min="0.0"
                max="2.0"
                step="0.05"
                value={industrialEmission}
                onChange={(e) => {
                  const val = parseFloat(e.target.value);
                  setIndustrialEmission(val);
                  executeSimulation({ industry: val });
                }}
                className="w-full accent-amber-400 bg-zinc-800 h-1.5 rounded-lg cursor-pointer"
              />
            </div>

            {/* Power Plants */}
            <div className="space-y-1">
              <div className="flex justify-between text-xs">
                <span className="text-zinc-300">Thermal Power Generation</span>
                <span className="font-mono text-amber-400 font-semibold">
                  {Math.round(powerPlantEmission * 100)}%
                </span>
              </div>
              <input
                type="range"
                min="0.0"
                max="2.0"
                step="0.05"
                value={powerPlantEmission}
                onChange={(e) => {
                  const val = parseFloat(e.target.value);
                  setPowerPlantEmission(val);
                  executeSimulation({ power: val });
                }}
                className="w-full accent-amber-400 bg-zinc-800 h-1.5 rounded-lg cursor-pointer"
              />
            </div>

            {/* Construction Dust & Heavy Equipment */}
            <div className="space-y-1">
              <div className="flex justify-between text-xs">
                <span className="text-zinc-300">Construction Activity (dust, no NO₂ effect)</span>
                <span className="font-mono text-amber-400 font-semibold">
                  {Math.round(constructionEmission * 100)}%
                </span>
              </div>
              <input
                type="range"
                min="0.0"
                max="2.0"
                step="0.05"
                value={constructionEmission}
                onChange={(e) => {
                  const val = parseFloat(e.target.value);
                  setConstructionEmission(val);
                  executeSimulation({ construction: val });
                }}
                className="w-full accent-amber-400 bg-zinc-800 h-1.5 rounded-lg cursor-pointer"
              />
            </div>

            {/* Individual Industrial Stacks & Facility Nodes */}
            <div className="space-y-2 pt-2 border-t border-line/60">
              <div className="flex items-center justify-between text-[11px] font-semibold text-zinc-300">
                <span className="flex items-center gap-1.5">
                  <Flame className="w-3.5 h-3.5 text-rose-400" />
                  Individual Stacks & Clusters ({facilities.length})
                </span>
                <span className="text-[9px] font-mono text-zinc-500">LIVE COUPLING</span>
              </div>
              <div className="space-y-2 max-h-48 overflow-y-auto pr-1">
                {facilities.map((fac) => (
                  <div key={fac.id} className="p-2 rounded bg-surface/80 border border-line space-y-1">
                    <div className="flex items-center justify-between text-[11px]">
                      <span className="text-zinc-200 font-medium truncate max-w-[170px]" title={fac.name}>
                        {fac.name}
                      </span>
                      <span className={`font-mono text-[10px] font-bold ${fac.emissionFactor === 0 ? 'text-zinc-500' : fac.emissionFactor > 1 ? 'text-rose-400' : 'text-blue-400'}`}>
                        {Math.round(fac.emissionFactor * 100)}%
                      </span>
                    </div>
                    <div className="flex items-center gap-2">
                      <input
                        type="range"
                        min="0.0"
                        max="2.0"
                        step="0.05"
                        value={fac.emissionFactor}
                        onChange={(e) => {
                          const val = parseFloat(e.target.value);
                          const updated = facilities.map((f) =>
                            f.id === fac.id ? { ...f, emissionFactor: val } : f
                          );
                          setFacilities(updated);
                          if (selectedFacility?.id === fac.id) {
                            setSelectedFacility({ ...selectedFacility, emissionFactor: val });
                          }
                          executeSimulation({ facilityOverrides: updated });
                        }}
                        className="w-full accent-blue-500 bg-zinc-800 h-1 rounded cursor-pointer"
                      />
                      <button
                        type="button"
                        onClick={() => {
                          const val = fac.emissionFactor > 0 ? 0.0 : 1.0;
                          const updated = facilities.map((f) =>
                            f.id === fac.id ? { ...f, emissionFactor: val } : f
                          );
                          setFacilities(updated);
                          if (selectedFacility?.id === fac.id) {
                            setSelectedFacility({ ...selectedFacility, emissionFactor: val });
                          }
                          executeSimulation({ facilityOverrides: updated });
                        }}
                        className={`text-[9px] px-1.5 py-0.5 rounded font-mono font-semibold transition-colors ${
                          fac.emissionFactor > 0
                            ? 'bg-rose-950/60 text-rose-300 border border-rose-800/50 hover:bg-rose-900/80'
                            : 'bg-emerald-950/60 text-emerald-300 border border-emerald-800/50 hover:bg-emerald-900/80'
                        }`}
                      >
                        {fac.emissionFactor > 0 ? 'Halt' : 'Reset'}
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </aside>

        {/* CENTER COLUMN: Interactive Map & Overlays */}
        <main className="flex-1 h-full relative overflow-hidden flex flex-col bg-core">
          {/* Map Canvas */}
          <div ref={mapContainerRef} className="w-full h-full relative" />

          {/* Top Floating Controls Overlay */}
          <div className="absolute top-3 left-3 z-10 flex flex-col gap-2">
            {/* Legend Card with strict CPCB Hazard Scale */}
            <div className="p-2.5 rounded-xl bg-panel/90 backdrop-blur-md border border-line shadow-2xl space-y-1.5">
              <div className="flex items-center justify-between text-[11px] font-mono">
                <span className="text-zinc-300 font-semibold">CPCB Hazard Scale</span>
                <span
                  className={`px-1.5 py-0.5 rounded text-[10px] font-bold ${
                    noData
                      ? 'bg-zinc-500/20 text-zinc-300 border border-zinc-500/30'
                      : impactData.simulated_compliance === 'COMPLIANT' && measuredAbove
                      ? 'bg-amber-500/20 text-amber-300 border border-amber-500/30'
                      : impactData.simulated_compliance === 'COMPLIANT'
                      ? 'bg-emerald-500/20 text-emerald-400 border border-emerald-500/30'
                      : impactData.simulated_compliance === 'CRITICAL'
                      ? 'bg-purple-500/20 text-purple-300 border border-purple-500/30'
                      : 'bg-rose-500/20 text-rose-400 border border-rose-500/30'
                  }`}
                >
                  {noData === NOT_YET ? 'CALCULATING' : noData ? 'NO DATA' : impactData.simulated_compliance === 'COMPLIANT' ? measuredAbove || 'MAP BELOW LIMIT' : impactData.simulated_compliance}
                </span>
              </div>

              {estimated && !noData && (
                <div role="status" className="w-56 text-[10px] text-amber-200">
                  Cloudy day: NO₂ is estimated by the downscaling model, not observed.
                </div>
              )}

              {/* Continuous CPCB Color Gradient */}
              <div className="space-y-1">
                <div className="w-56 h-2 rounded overflow-hidden bg-gradient-to-r from-[#10b981] via-[#facc15] via-[#f97316] via-[#ef4444] to-[#9333ea]" />
                <div className="flex justify-between text-[9px] font-mono text-zinc-400">
                  <span>0</span>
                  <span>40</span>
                  <span>80 (CPCB)</span>
                  <span>180</span>
                  <span>280+</span>
                </div>
              </div>
            </div>

            {/* Toggle Overlay Buttons */}
            <div className="flex gap-1.5">
              <button
                onClick={() => setShowFacilities(!showFacilities)}
                className={`px-2 py-1 rounded text-[11px] font-medium border transition-colors ${
                  showFacilities
                    ? 'bg-blue-600/30 text-blue-300 border-blue-500/50'
                    : 'bg-surface text-zinc-400 border-zinc-800'
                }`}
              >
                Facility Markers
              </button>
            </div>
            {addingPoint && (
              <div role="status" className="px-2 py-1 rounded bg-blue-600 text-white text-[11px] font-medium w-fit">
                Click a place in the coloured area. Esc cancels.
              </div>
            )}
          </div>

          {/* FLOATING ANCHORED POPUP CARD (Z-50, Highest Z-index, Auto-flip) */}
          {popupAnchor && selectedFacility && (
            <div
              ref={popupCardRef}
              style={{
                position: 'absolute',
                left: `${Math.max(20, Math.min(popupAnchor.x, (mapContainerRef.current?.clientWidth || 700) - 340))}px`,
                top: popupAnchor.y < 240
                  ? `${popupAnchor.y + 18}px`
                  : `${Math.max(16, popupAnchor.y - 16)}px`,
                transform: popupAnchor.y < 240 ? 'none' : 'translateY(-100%)',
              }}
              className="z-50 w-84 p-4 rounded-xl bg-surface/98 backdrop-blur-xl border border-line-strong shadow-2xl space-y-2.5 animate-in fade-in zoom-in-95 duration-150"
            >
              {/* FACILITY EDITABLE NODE POPUP */}
              {selectedFacility && (
                <>
                  <div className="flex items-start justify-between border-b border-zinc-800/80 pb-2">
                    <div className="space-y-0.5">
                      <div className="flex items-center gap-1.5">
                        <Factory className="w-3.5 h-3.5 text-blue-400" />
                        <h4 className="text-xs font-bold text-fg leading-tight">
                          {selectedFacility.name}
                        </h4>
                      </div>
                      <span className="text-[10px] uppercase font-mono px-1 py-0.2 rounded bg-blue-500/20 text-blue-300 border border-blue-500/30 font-semibold">
                        {selectedFacility.category.replace('_', ' ')}
                      </span>
                    </div>
                    <button
                      onClick={() => {
                        setSelectedFacility(null);
                        setPopupAnchor(null);
                      }}
                      className="text-zinc-400 hover:text-fg text-xs p-1"
                    >
                      ✕
                    </button>
                  </div>

                  {/* Live Emission Slider */}
                  <div className="space-y-1.5 bg-panel p-2.5 rounded-lg border border-zinc-800">
                    <div className="flex justify-between text-xs">
                      <span className="text-zinc-300 font-medium">Stack Emission Output</span>
                      <span className="font-mono text-blue-400 font-bold">
                        {Math.round(selectedFacility.emissionFactor * 100)}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min="0.0"
                      max="2.0"
                      step="0.05"
                      value={selectedFacility.emissionFactor}
                      onChange={(e) => {
                        const newFactor = parseFloat(e.target.value);
                        const updated = facilities.map((f) =>
                          f.id === selectedFacility.id ? { ...f, emissionFactor: newFactor } : f
                        );
                        setFacilities(updated);
                        setSelectedFacility({ ...selectedFacility, emissionFactor: newFactor });
                        executeSimulation({ facilityOverrides: updated });
                      }}
                      className="w-full accent-blue-500 bg-zinc-800 h-1.5 rounded cursor-pointer"
                    />
                    <div className="flex justify-between text-[9px] font-mono text-zinc-500">
                      <span>0% (Shutdown)</span>
                      <span>100% (Baseline)</span>
                      <span>200% (Peak Surge)</span>
                    </div>
                  </div>

                  {/* Fast Action Buttons */}
                  <div className="flex gap-2 pt-1">
                    <button
                      onClick={() => {
                        const newFactor = selectedFacility.emissionFactor > 0 ? 0.0 : 1.0;
                        const updated = facilities.map((f) =>
                          f.id === selectedFacility.id ? { ...f, emissionFactor: newFactor } : f
                        );
                        setFacilities(updated);
                        setSelectedFacility({ ...selectedFacility, emissionFactor: newFactor });
                        executeSimulation({ facilityOverrides: updated });
                      }}
                      className={`flex-1 py-1.5 rounded-lg text-xs font-semibold transition-colors ${
                        selectedFacility.emissionFactor > 0
                          ? 'bg-rose-950/60 text-rose-300 border border-rose-800/50 hover:bg-rose-900/70'
                          : 'bg-emerald-950/60 text-emerald-300 border border-emerald-800/50 hover:bg-emerald-900/70'
                      }`}
                    >
                      {selectedFacility.emissionFactor > 0 ? 'Shutdown Stack' : 'Restart Baseline'}
                    </button>
                  </div>
                </>
              )}

            </div>
          )}

          {/* Bottom Live KPI Bar: one card per metric (label / value / change chip), never overlapping */}
          {noData ? (
            <div role="status" className="absolute bottom-4 left-4 right-4 z-10 p-4 rounded-xl bg-panel/90 border border-amber-500/40 text-sm text-amber-200">
              {noData === NOT_YET ? 'Calculating the NO₂ map and what drives it. The first time takes a few seconds.' : <><span className="font-semibold">No data.</span> {noData}</>}
            </div>
          ) : (
          <div className="absolute bottom-4 left-4 right-4 z-10 p-2 rounded-xl bg-panel/90 backdrop-blur-md border border-line shadow-2xl flex flex-wrap gap-2">
            <KpiCard
              label="Peak NO₂"
              value={impactData.simulated_peak_no2.toFixed(1)}
              unit="µg/m³"
              change={`${impactData.peak_no2_change_pct > 0 ? '+' : ''}${impactData.peak_no2_change_pct.toFixed(1)}%`}
              good={impactData.peak_no2_change_pct <= 0}
            />
            <KpiCard
              label="Area Average"
              value={impactData.simulated_mean_no2.toFixed(1)}
              unit="µg/m³"
              change={`${impactData.mean_no2_change_pct > 0 ? '+' : ''}${impactData.mean_no2_change_pct.toFixed(1)}%`}
              good={impactData.mean_no2_change_pct <= 0}
            />
            <KpiCard
              label="People above CPCB limit"
              value={impactData.simulated_exposed_pop?.toLocaleString() ?? 'No data'}
              change={signedCount(impactData.exposed_pop_change)}
              good={(impactData.exposed_pop_change ?? 0) <= 0}
            />
            <KpiCard
              label="People above WHO limit"
              value={impactData.simulated_who_exposed_pop?.toLocaleString() ?? 'No data'}
              change={signedCount(impactData.who_exposed_pop_change)}
              good={(impactData.who_exposed_pop_change ?? 0) <= 0}
            />
            <KpiCard
              label="Plume Shift"
              value={impactData.plume_displacement_km.toFixed(2)}
              unit="km"
              note={`@${impactData.plume_heading_deg.toFixed(0)}°`}
            />
            <KpiCard
              label="CPCB Compliance"
              status={impactData.simulated_peak_no2 > 80 ? 'bad' : measuredAbove ? 'warn' : 'ok'}
              statusText={impactData.simulated_peak_no2 > 80 ? 'EXCEEDANCE' : measuredAbove || 'MAP BELOW LIMIT'}
            />
            <KpiCard
              label="WHO Guideline"
              status={impactData.simulated_peak_no2 <= 25 ? 'ok' : 'warn'}
              statusText={impactData.simulated_peak_no2 <= 25 ? 'MAP BELOW LIMIT' : 'EXCEEDED'}
            />
          </div>
          )}
        </main>

        {/* RIGHT COLUMN: guideline check and recommendation */}
        {!noData && (
        <aside className="w-92 h-full bg-panel border-l border-line flex flex-col shrink-0 overflow-y-auto p-3.5 space-y-4 z-20">
          <DriversPanel
            drivers={drivers}
            selected={selectedHotspot}
            onSelect={setSelectedHotspot}
            adding={addingPoint}
            onAdd={points.length < 10 ? () => setAddingPoint((on) => !on) : null}
            onRemove={removePoint}
          />

          {/* DYNAMIC MISSION CARDS & GUIDELINE VERIFICATION */}
          <div className="p-3 rounded-lg bg-surface border border-line space-y-2.5">
            <div className="text-[11px] font-semibold text-zinc-300 uppercase tracking-wider font-mono flex items-center justify-between">
              <span>Regulatory Verification</span>
              <ShieldCheck className="w-3.5 h-3.5 text-blue-400" />
            </div>

            <div className="space-y-1.5 text-xs">
              <div className="flex items-center justify-between p-2 rounded bg-zinc-900/60 border border-zinc-800">
                <span className="text-zinc-300">CPCB 24-Hour Standard (80 µg/m³)</span>
                {impactData.simulated_peak_no2 <= 80 && measuredAbove ? (
                  <span className="text-[10px] font-mono font-bold text-amber-400 flex items-center gap-1" title={impactData.stations_above?.join(', ')}>
                    <AlertTriangle className="w-3 h-3" /> {measuredAbove}
                  </span>
                ) : impactData.simulated_peak_no2 <= 80 ? (
                  <span className="text-[10px] font-mono font-bold text-emerald-400 flex items-center gap-1">
                    <CheckCircle2 className="w-3 h-3" /> MAP BELOW LIMIT
                  </span>
                ) : impactData.simulated_peak_no2 > 180 ? (
                  <span className="text-[10px] font-mono font-bold text-purple-400 flex items-center gap-1">
                    <XCircle className="w-3 h-3" /> CRITICAL ({impactData.simulated_peak_no2.toFixed(1)})
                  </span>
                ) : (
                  <span className="text-[10px] font-mono font-bold text-rose-400 flex items-center gap-1">
                    <XCircle className="w-3 h-3" /> EXCEEDANCE ({impactData.simulated_peak_no2.toFixed(1)})
                  </span>
                )}
              </div>

              <div className="flex items-center justify-between p-2 rounded bg-zinc-900/60 border border-zinc-800">
                <span className="text-zinc-300">WHO 24-Hour Guideline (25 µg/m³)</span>
                {impactData.simulated_peak_no2 <= 25 ? (
                  <span className="text-[10px] font-mono font-bold text-emerald-400 flex items-center gap-1">
                    <CheckCircle2 className="w-3 h-3" /> MAP BELOW LIMIT
                  </span>
                ) : (
                  <span className="text-[10px] font-mono font-bold text-amber-400 flex items-center gap-1">
                    <AlertTriangle className="w-3 h-3" /> EXCEEDED ({impactData.simulated_peak_no2.toFixed(1)})
                  </span>
                )}
              </div>
            </div>
          </div>

          {/* Action Recommendations / Directives */}
          <div className="space-y-1.5 pt-2 border-t border-line">
            <div className="text-[11px] font-semibold text-zinc-300 uppercase tracking-wider font-mono">
              Mission Directives
            </div>
            <div className="p-3 rounded-lg bg-blue-950/30 border border-blue-500/30 text-xs text-blue-200 leading-relaxed space-y-1">
              <div className="font-semibold text-fg">Autonomous Policy Guidance:</div>
              <div>{impactData.policy_recommendation.replaceAll('**', '')}</div>
            </div>
          </div>
        </aside>
        )}
      </div>
    </div>
  );
}
