'use client';

import React, { useEffect, useState } from 'react';
import { Radio } from 'lucide-react';

const API_BASE = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

/** GET /api/v1/trends/station */
interface StationForecast {
  key: string;
  units: string;
  latest_reading: string;
  /** Hours since that reading, when it was loaded. */
  age: number;
  /** The live feed has nothing usable: these are the last stored readings, not current ones. */
  stored_example?: boolean;
  within_2km: boolean;
  city: string;
  /** Average of all reporting stations; null with too few of them. Missing from an older backend. */
  city_average?: { stations: number; value: number; horizons: { hours: number; valid_at: string; value: number; miss: number; miss_usual: number }[] } | null;
  /** "Open-Meteo" when the forecast also used the weather forecast; its licence asks for a visible link. */
  accuracy?: { weather?: string };
  station: { name: string; value: number; distance_km: number; horizons: { hours: number; valid_at: string; value: number }[] };
}

const clock = (iso: string) =>
  new Date(iso).toLocaleString('en-GB', { day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit' });

const hour = (iso: string) => new Date(iso).toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' });
const day = (iso: string) => new Date(iso).toLocaleDateString('en-GB', { day: 'numeric', month: 'short' });

/** 24-hour limits in µg/m³: India (CPCB) and WHO. */
const LIMITS: Record<string, { cpcb: number; who: number }> = {
  no2: { cpcb: 80, who: 25 },
  pm25: { cpcb: 60, who: 15 },
  pm10: { cpcb: 100, who: 45 },
};

/** One hour's reading in plain words. The limits are for a whole day, so it says "if it stays like this". */
function meaning(value: number, pollutant: string) {
  const limit = LIMITS[pollutant];
  if (!limit) return null;
  const rest = 'if it stays like this for 24 hours.';
  if (value > limit.cpcb) return { word: 'High', color: 'text-red-400', text: `Above India's limit (${limit.cpcb}) ${rest}` };
  if (value > limit.who) return { word: 'Medium', color: 'text-amber-300', text: `Within India's limit (${limit.cpcb}) but above the WHO guideline (${limit.who}) ${rest}` };
  return { word: 'Low', color: 'text-emerald-400', text: `Within India's limit (${limit.cpcb}) and the WHO guideline (${limit.who}) ${rest}` };
}

const LIVE_H = 3; // readings arrive hours late; older ones are not called live

/** Asked for by the licence of the weather data (CC BY 4.0). */
export function WeatherCredit() {
  return (
    <p className="text-[11px] text-zinc-400 leading-snug">
      Weather forecasts: <a href="https://open-meteo.com/" target="_blank" rel="noopener noreferrer" className="underline">Open-Meteo</a>
    </p>
  );
}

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
  const cityAverage = now && 'station' in now ? now.city_average : null;
  const later = now && 'station' in now ? now.station.horizons.filter((h) => now.stored_example || new Date(h.valid_at) > new Date()) : [];
  const known = later.filter((h) => h.hours < 24); // the city average has no 24 h step
  const steps = known.length ? known : later;
  const ahead = [...steps.slice(0, 3), ...steps.slice(3).slice(-1)]; // the next hours are the most accurate; the last one shows the trend
  const cityLast = cityAverage?.horizons.find((h) => h.hours === ahead[ahead.length - 1]?.hours);
  const age = now && 'station' in now ? now.age : null;
  const example = Boolean(now && 'station' in now && now.stored_example);
  const plain = now && 'station' in now && !example ? meaning(now.station.value, pollutant) : null;
  return (
    <div className="p-3 rounded-md bg-surface border border-line space-y-2">
      <div className="flex items-center gap-1.5 font-semibold text-zinc-200">
        <Radio className={`w-3.5 h-3.5 ${example ? 'text-zinc-400' : 'text-emerald-400'}`} />
        <span>{example ? 'Stored example, not live' : age !== null && age <= LIVE_H ? 'Live CPCB reading nearby' : 'Latest CPCB reading nearby'}</span>
      </div>
      {!now ? (
        <p role="status" className="text-[11px] text-zinc-400">Loading the latest readings…</p>
      ) : 'error' in now ? (
        <p role="status" className="text-[11px] text-zinc-400">
          {now.error === 404 ? 'Station readings cover Mumbai and Delhi only.' : 'CPCB readings are not available right now.'}
        </p>
      ) : (
        <>
          {example && (
            <p role="status" className="text-[11px] text-amber-300 leading-snug">
              No live readings right now. This shows the stored readings and forecast of {clock(now.latest_reading)}.
            </p>
          )}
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
            <table className="w-full text-center tabular-nums">
              <caption className="pt-1 pb-1.5 text-left text-xs font-semibold text-zinc-200">{example ? 'The hours after that reading' : 'Next hours'} ({now.units})</caption>
              <thead>
                <tr className="text-[11px] text-zinc-400 align-top">
                  <td />
                  {[now.latest_reading, ...ahead.map((h) => h.valid_at)].map((iso, i, all) => (
                    <th key={iso} scope="col" className="pb-1 font-normal">
                      {i === 0 ? 'Latest' : hour(iso)}
                      {i > 0 && day(iso) !== day(all[i - 1]) && <div className="text-[10px]">{day(iso)}</div>}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {[
                  { label: now.station.name.split(',')[0], value: now.station.value, next: ahead },
                  ...(cityAverage ? [{ label: `${now.city[0].toUpperCase()}${now.city.slice(1)} average`, value: cityAverage.value, next: cityAverage.horizons }] : []),
                ].map((row) => (
                  <tr key={row.label} className="border-t border-line text-sm text-fg">
                    <th scope="row" className="py-1.5 pr-1 text-left text-[11px] font-normal leading-tight text-zinc-300">{row.label}</th>
                    <td className="text-zinc-400">{Math.round(row.value)}</td>
                    {ahead.map((h) => {
                      const same = row.next.find((n) => n.hours === h.hours);
                      return <td key={h.hours} className="font-semibold">{same ? Math.round(same.value) : '–'}</td>;
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          {cityLast && (
            <p className="text-[11px] text-zinc-400 leading-snug">
              The city forecast is usually off by about {Math.round(cityLast.miss)}. A single street can differ much more.
            </p>
          )}
          {now.accuracy?.weather && <WeatherCredit />}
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
