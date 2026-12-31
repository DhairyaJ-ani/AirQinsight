'use client';

import React, { useEffect, useState } from 'react';
import { Building, Car, Factory, Info, Loader2, Zap } from 'lucide-react';
import { POISource } from '@/lib/types';

const API_BASE = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

interface SiteSign {
  id: string;
  result: 'supports' | 'possible' | 'unclear' | 'against';
  /** How much higher NO2 is with the wind from this site's side; null when it cannot be compared. */
  percent: number | null;
  label: string;
  text: string;
}

interface Contributions {
  headline: string;
  day: string | null;
  sites: SiteSign[];
  limits: string;
  /** Published split of what the whole city emits. */
  city: { shares: { name: string; percent: number }[]; note: string; source: string };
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

const TONE: Record<SiteSign['result'], { text: string; bar: string }> = {
  supports: { text: 'text-rose-400', bar: 'bg-rose-500' },
  possible: { text: 'text-amber-400', bar: 'bg-amber-500' },
  unclear: { text: 'text-zinc-400', bar: 'bg-zinc-500' },
  against: { text: 'text-emerald-400', bar: 'bg-emerald-500' },
};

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

/** The Analysis Agent's check of each listed site: is the air here dirtier when the wind comes from it? */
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
  const signs = new Map((data?.sites ?? []).map((s) => [s.id, s]));
  const rank = new Map((data?.sites ?? []).map((s, i) => [s.id, i]));
  const ordered = data ? [...sources].sort((a, b) => (rank.get(a.id) ?? 99) - (rank.get(b.id) ?? 99)) : sources;

  return (
    <>
      <div className="p-2.5 rounded bg-blue-950/20 border border-blue-900/40 text-[11px] text-blue-200/90 leading-relaxed flex items-start gap-2">
        {checkable && !current ? (
          <Loader2 className="w-4 h-4 text-blue-400 shrink-0 mt-0.5 animate-spin" />
        ) : (
          <Info className="w-4 h-4 text-blue-400 shrink-0 mt-0.5" />
        )}
        <div className="space-y-1">
          <p>
            {checkable && !current ? 'Checking two years of maps and wind…' : data ? data.headline : summary}
            {checkable && current && !data && ' The check of each site is not available for this place right now.'}
          </p>
          {data?.day && <p>{data.day}</p>}
          {data && <p className="text-[10px] text-zinc-400">{data.limits}</p>}
        </div>
      </div>

      {data && (
        <div className="p-2.5 rounded bg-surface border border-line space-y-1.5 text-[11px]">
          <p className="font-medium text-zinc-200">What emits NOₓ in Mumbai city</p>
          {data.city.shares.map((share) => (
            <div key={share.name}>
              <div className="flex items-center justify-between gap-2 text-zinc-300">
                <span>{share.name}</span>
                <span className="font-mono font-semibold">{share.percent.toFixed(1)}%</span>
              </div>
              <div className="w-full h-1 bg-hover rounded-full overflow-hidden">
                <div className="h-full rounded-full bg-blue-500" style={{ width: `${share.percent}%` }} />
              </div>
            </div>
          ))}
          <p className="text-[10px] text-zinc-400 leading-snug">
            {data.city.note}{' '}
            <a href={data.city.source} target="_blank" rel="noreferrer" className="text-blue-400 hover:text-blue-300">
              NEERI and IIT Bombay for MPCB, December 2023
            </a>
          </p>
        </div>
      )}

      {data && <p className="text-[11px] font-medium text-zinc-200">NO₂ rise here with the wind from each site</p>}
      <div className="space-y-1.5">
        {ordered.map((src) => {
          const sign = signs.get(src.id);
          return (
            <div key={src.id} className="p-2 rounded bg-surface border border-line space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-1.5 font-medium text-zinc-200 min-w-0">
                  <SourceIcon category={src.category} />
                  <span className="truncate" title={src.name}>{src.name}</span>
                </div>
                {sign && (
                  <span className={`font-mono font-semibold text-[11px] shrink-0 ${TONE[sign.result].text}`}>
                    {sign.percent !== null ? `${sign.percent > 0 ? '+' : ''}${sign.percent}%` : '—'}
                  </span>
                )}
              </div>

              {sign && sign.percent !== null && sign.percent > 0 && (
                <div className="w-full h-1 bg-hover rounded-full overflow-hidden">
                  <div className={`h-full rounded-full ${TONE[sign.result].bar}`} style={{ width: `${Math.min(100, sign.percent)}%` }} />
                </div>
              )}

              <div className="flex items-center justify-between text-[10px] text-zinc-400 font-mono">
                <span>Proximity: {src.distanceKm || 0} km</span>
                {sign ? (
                  <span className={TONE[sign.result].text}>{sign.label}</span>
                ) : (
                  <span className="capitalize">{src.category.replace('_', ' ').toLowerCase()}</span>
                )}
              </div>

              {sign && (
                <details className="text-[10px] text-zinc-400 leading-snug">
                  <summary className="cursor-pointer text-blue-400 hover:text-blue-300">Why</summary>
                  <p className="mt-1">{sign.text}</p>
                </details>
              )}
            </div>
          );
        })}
      </div>
    </>
  );
}
