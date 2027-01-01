'use client';

import React, { useEffect, useState } from 'react';
import { Building, Car, Factory, Loader2, ShieldCheck, Zap } from 'lucide-react';
import { POISource } from '@/lib/types';
import FineCell, { FineCellValue } from './FineCell';

const API_BASE = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

const LIMIT = {
  over: { label: 'OVER LIMIT', color: 'bg-red-500/20 text-red-400' },
  within: { label: 'WITHIN LIMIT', color: 'bg-emerald-500/20 text-emerald-400' },
  unconfirmed: { label: 'NOT CONFIRMED', color: 'bg-amber-500/20 text-amber-400' },
};

interface Contributions {
  sites: { id: string; result: 'supports' | 'possible' | 'unclear' | 'against'; percent: number | null; label: string; text: string }[];
  limits: string;
  /** The downscaled 250 m cell at the pin; null on days without a stored map. */
  cell: FineCellValue | null;
  /** The 24-hour limit that day: a CPCB station decides, the map alone does not. */
  limit?: { status: keyof typeof LIMIT; text: string }; // missing from an older backend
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

  return (
    <>
      {checkable && !current && (
        <p className="flex items-center gap-2 text-[11px] text-zinc-400">
          <Loader2 className="w-4 h-4 text-blue-400 animate-spin" /> Checking this 250 m cell…
        </p>
      )}
      {cell && <FineCell cell={cell} />}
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

      {data?.limit && (
        <div className="p-2.5 rounded bg-surface border border-line text-[11px]">
          <div className="flex items-center gap-2">
            <ShieldCheck className="w-4 h-4 shrink-0 text-emerald-400" />
            <span className="font-medium text-zinc-200">India&apos;s NO₂ limit that day</span>
            <span className={`ml-auto shrink-0 font-mono text-[10px] font-bold px-1.5 py-0.5 rounded ${LIMIT[data.limit.status].color}`}>
              {LIMIT[data.limit.status].label}
            </span>
          </div>
          <p className="mt-1 text-zinc-400 leading-snug">{data.limit.text}</p>
        </div>
      )}
    </>
  );
}
