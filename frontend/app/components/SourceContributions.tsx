'use client';

import React, { useEffect, useState } from 'react';
import { Building, Car, Factory, Loader2, Zap } from 'lucide-react';
import { POISource } from '@/lib/types';

const API_BASE = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

interface Contributions {
  sites: { id: string; result: 'supports' | 'possible' | 'unclear' | 'against'; percent: number | null; label: string; text: string }[];
  limits: string;
  /** The downscaled 250 m cell at the pin; null on days without a stored map. */
  cell: { value: number; average: number; drivers: { label: string; ugm3: number }[] } | null;
}

interface Props {
  lat: number;
  lon: number;
  date?: string;
  pollutant: string;
  sources: POISource[];
  /** Shown when there is nothing to check (other pollutants, other cities). */
  summary: string;
}

function SourceIcon({ category }: { category: string }) {
  switch (category) {
    case 'TRAFFIC_CORRIDOR':
      return <Car className="w-3.5 h-3.5 shrink-0 text-blue-400" />;
    case 'FACTORY':
      return <Factory className="w-3.5 h-3.5 shrink-0 text-amber-400" />;
    case 'POWER_PLANT':
      return <Zap className="w-3.5 h-3.5 shrink-0 text-rose-400" />;
    default:
      return <Building className="w-3.5 h-3.5 shrink-0 text-purple-400" />;
  }
}

/** What moves NO2 in the pinned 250 m cell (SHAP of the downscaling model), then the listed sites around it. */
export default function SourceContributions({ lat, lon, date, pollutant, sources, summary }: Props) {
  const [answer, setAnswer] = useState<{ key: string; data: Contributions | null } | null>(null);
  const checkable = pollutant === 'no2' && !!date && sources.length > 0;
  const key = checkable ? `${lat},${lon},${date}` : '';

  useEffect(() => {
    if (!key) return;
    let cancelled = false;
    const token = localStorage.getItem('access_token');
    fetch(`${API_BASE}/api/v1/analyze/contributions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...(token ? { Authorization: `Bearer ${token}` } : {}) },
      body: JSON.stringify({
        lat,
        lon,
        date,
        sites: sources.map((s) => ({ id: s.id, name: s.name, lat: s.coordinates[0], lon: s.coordinates[1] })),
      }),
    })
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => !cancelled && setAnswer({ key, data }))
      .catch(() => !cancelled && setAnswer({ key, data: null }));
    return () => {
      cancelled = true;
    };
  }, [key, lat, lon, date, sources]);

  const current = answer?.key === key ? answer : null;
  const data = checkable ? current?.data : null;
  const checks = new Map((data?.sites ?? []).map((x) => [x.id, x]));
  const cell = data?.cell;
  const largest = Math.max(1, ...(cell?.drivers ?? []).map((d) => Math.abs(d.ugm3)));

  return (
    <>
      {checkable && !current && (
        <p className="flex items-center gap-2 text-[11px] text-zinc-400">
          <Loader2 className="w-4 h-4 text-blue-400 animate-spin" /> Checking this 250 m cell…
        </p>
      )}
      {cell && (
        <div className="p-2.5 rounded bg-surface border border-line space-y-1.5 text-[11px]">
          <p className="font-medium text-zinc-200">
            This 250 m cell: {Math.round(cell.value)} µg/m³ NO₂ at ground level (model average {Math.round(cell.average)})
          </p>
          {cell.drivers.map((d) => (
            <div key={d.label}>
              <div className="flex items-center justify-between gap-2 text-zinc-300">
                <span>{d.label}</span>
                <span className={`font-mono font-semibold ${d.ugm3 > 0 ? 'text-rose-400' : 'text-emerald-400'}`}>
                  {d.ugm3 > 0 ? '+' : ''}{d.ugm3.toFixed(1)}
                </span>
              </div>
              <div className="w-full h-1 bg-hover rounded-full overflow-hidden">
                <div className={`h-full rounded-full ${d.ugm3 > 0 ? 'bg-rose-500' : 'bg-emerald-500'}`} style={{ width: `${(Math.abs(d.ugm3) / largest) * 100}%` }} />
              </div>
            </div>
          ))}
          <p className="text-[10px] text-zinc-400">Our model&apos;s explanation. A drone or a sensor here confirms it.</p>
        </div>
      )}
      {!cell && (!checkable || current) && <p className="text-[11px] text-zinc-400">{summary}</p>}

      <div className="space-y-1.5">
        {sources.map((src) => {
          const check = checks.get(src.id);
          const rises = check?.result === 'supports' || check?.result === 'possible'; // both years of maps show it
          return (
            <div key={src.id} className="p-2 rounded bg-surface border border-line space-y-1.5">
              <div className="flex items-center gap-1.5 font-medium text-zinc-200 min-w-0">
                <SourceIcon category={src.category} />
                <span className="truncate" title={src.name}>{src.name}</span>
              </div>
              <div className="flex items-center justify-between text-[10px] text-zinc-400 font-mono">
                <span>{src.distanceKm || 0} km away</span>
                <span className="capitalize">{src.category.replace('_', ' ').toLowerCase()}</span>
              </div>
              {check && (
                <details className="text-[11px]">
                  <summary className="cursor-pointer text-zinc-300">
                    <span className={rises ? 'text-amber-400' : ''}>
                      {rises ? `+${check.percent}% NO₂ with wind from here` : check.label}
                    </span>
                    <span className="float-right text-blue-400 underline">Why?</span>
                  </summary>
                  <p className="mt-1 text-zinc-400 leading-snug">{check.text}</p>
                </details>
              )}
            </div>
          );
        })}
        {data && <p className="text-[10px] text-zinc-400">{data.limits}</p>}
      </div>
    </>
  );
}
