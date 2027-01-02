'use client';

import React, { useEffect, useState } from 'react';
import { Radio } from 'lucide-react';

const API_BASE = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

/** GET /api/v1/trends/station */
interface StationForecast {
  key: string;
  model: string;
  units: string;
  latest_reading: string;
  /** Hours since that reading, when it was loaded. */
  age: number;
  within_2km: boolean;
  station: {
    name: string;
    value: number;
    distance_km: number;
    horizons: { hours: number; valid_at: string; value: number }[];
    /** Average of each coming 24 hours, Mumbai only; empty when too few of the last 24 hours were measured. */
    days?: { day: number; to: string; value: number; low: number; high: number }[];
    day_readings?: number;
  };
  /** ``rmse``: typical error of each day on unseen months. */
  days_accuracy?: { rmse: number[]; needs: number };
}

const clock = (iso: string) =>
  new Date(iso).toLocaleString('en-GB', { day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit' });

/** 24-hour limits in µg/m³: India (CPCB) and WHO. */
const LIMITS: Record<string, { cpcb: number; who: number }> = {
  no2: { cpcb: 80, who: 25 },
  pm25: { cpcb: 60, who: 15 },
  pm10: { cpcb: 100, who: 45 },
};

/** One hour's reading in plain words. The limits are for a whole day, so it says "if it stays like this". */
function meaning(value: number, pollutant: string, rest = 'if it stays like this for 24 hours.') {
  const limit = LIMITS[pollutant];
  if (!limit) return null;
  if (value > limit.cpcb) return { word: 'High', color: 'text-red-400', text: `Above India's limit (${limit.cpcb}) ${rest}` };
  if (value > limit.who) return { word: 'Medium', color: 'text-amber-300', text: `Within India's limit (${limit.cpcb}) but above the WHO guideline (${limit.who}) ${rest}` };
  return { word: 'Low', color: 'text-emerald-400', text: `Within India's limit (${limit.cpcb}) and the WHO guideline (${limit.who}) ${rest}` };
}

const LIVE_H = 3; // readings arrive hours late; older ones are not called live

/** The nearest CPCB station's latest reading, its forecast, and whether the area is already measured. */
export default function LiveStationCheck({ lat, lon, pollutant, name }: { lat: number; lon: number; pollutant: string; name: string }) {
  const key = `${lat},${lon},${pollutant}`;
  const [result, setResult] = useState<StationForecast | { key: string; error: number } | null>(null);

  useEffect(() => {
    const abort = new AbortController();
    const token = localStorage.getItem('access_token');
    fetch(`${API_BASE}/api/v1/trends/station?lat=${lat}&lon=${lon}&pollutant=${pollutant}`, {
      headers: token ? { Authorization: `Bearer ${token}` } : {},
      signal: abort.signal,
    })
      .then(async (res) => {
        if (!res.ok) return setResult({ key, error: res.status });
        const data = await res.json();
        const age = Math.max(0, Math.round((Date.now() - new Date(data.latest_reading).getTime()) / 3.6e6));
        setResult({ ...data, age, key });
      })
      .catch(() => !abort.signal.aborted && setResult({ key, error: 0 }));
    return () => abort.abort();
  }, [lat, lon, pollutant, key]);

  const now = result?.key === key ? result : null;
  const ahead = now && 'station' in now ? now.station.horizons.filter((h) => new Date(h.valid_at) > new Date()).slice(0, 4) : [];
  const days = now && 'station' in now ? now.station.days?.filter((d) => new Date(d.to) > new Date()) : undefined;
  const age = now && 'station' in now ? now.age : null;
  const plain = now && 'station' in now ? meaning(now.station.value, pollutant) : null;
  return (
    <div className="p-3 rounded-md bg-surface border border-line space-y-2">
      <div className="flex items-center gap-1.5 font-semibold text-zinc-200">
        <Radio className="w-3.5 h-3.5 text-emerald-400" />
        <span>{age !== null && age <= LIVE_H ? 'Live CPCB reading nearby' : 'Latest CPCB reading nearby'}</span>
      </div>
      {!now ? (
        <p role="status" className="text-[11px] text-zinc-400">Loading the latest readings…</p>
      ) : 'error' in now ? (
        <p role="status" className="text-[11px] text-zinc-400">
          {now.error === 404 ? 'Station readings cover Mumbai and Delhi only.' : 'CPCB readings are not available right now.'}
        </p>
      ) : (
        <>
          <div className="flex items-baseline gap-2">
            <span className="text-2xl font-bold font-mono text-fg">{Math.round(now.station.value)}</span>
            <span className="text-xs text-zinc-400 font-mono">{now.units}</span>
            <span className="text-[11px] text-zinc-400 ml-auto text-right">
              {now.station.name.split(',')[0]}, {now.station.distance_km} km away
              <br />
              {clock(now.latest_reading)} · {age} h ago
            </span>
          </div>
          {plain && (
            <p className="text-xs text-zinc-200 leading-snug">
              <strong className={plain.color}>{plain.word}.</strong> {plain.text}
            </p>
          )}
          {ahead.length > 0 && (
            <div className="flex gap-2 text-center font-mono">
              {ahead.map((h) => (
                <div key={h.hours} className="flex-1 rounded bg-raised py-1">
                  <div className="text-xs font-bold text-fg">{Math.round(h.value)}</div>
                  <div className="text-[9px] text-zinc-400">{clock(h.valid_at)}</div>
                </div>
              ))}
            </div>
          )}
          {ahead.length > 0 && <p className="text-[10px] text-zinc-400">Forecast by {now.model} from this station&apos;s readings.</p>}
          {days && days.length > 0 && now.days_accuracy && (
            <div className="space-y-1.5 border-t border-line pt-2">
              <p className="text-[11px] font-semibold text-zinc-200">Expected daily average</p>
              <div className="flex gap-2 text-center">
                {days.map((d) => {
                  const level = meaning(d.value, pollutant, 'on average.');
                  return (
                    <div key={d.day} className="flex-1 rounded bg-raised py-1.5" title={level?.text}>
                      <div className="text-[10px] text-zinc-300">{d.day === 1 ? 'Next 24 h' : `Day ${d.day}`}</div>
                      <div className="text-base font-bold font-mono text-fg">{Math.round(d.value)}</div>
                      {level && <div className={`text-[10px] font-semibold ${level.color}`}>{level.word}</div>}
                      <div className="text-[9px] text-zinc-400">likely {Math.round(d.low)} to {Math.round(d.high)}</div>
                      <div className="text-[9px] text-zinc-400 font-mono">until {clock(d.to)}</div>
                    </div>
                  );
                })}
              </div>
              <p className="text-[10px] text-zinc-400">
                Our own forecast in µg/m³, counted from the latest reading. Typical error on unseen months:{' '}
                {days.map((d) => `±${Math.round(now.days_accuracy!.rmse[d.day - 1])}`).join(', ')}.
              </p>
            </div>
          )}
          {now.days_accuracy && now.station.days?.length === 0 && (
            <p className="text-[11px] text-zinc-400 border-t border-line pt-2">
              No daily forecast yet: it needs {now.days_accuracy.needs} hourly readings from the last 24 hours, and this station sent{' '}
              {now.station.day_readings}.
            </p>
          )}
          <p className="text-[11px] text-zinc-300 leading-snug">
            {now.within_2km
              ? `A CPCB station already measures the area around ${name}, so drones are more useful elsewhere. An exact spot can still differ by about 20 µg/m³.`
              : `No CPCB station with usable readings within 2 km of ${name}: a drone check would add new information.`}
          </p>
        </>
      )}
    </div>
  );
}
