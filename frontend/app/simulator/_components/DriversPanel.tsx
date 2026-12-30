'use client';

import React, { useState } from 'react';
import { Plus, X } from 'lucide-react';

export interface Driver {
  key: string;
  label: string;
  shap: number; // µg/m³ added to (or taken from) the model's average
  percentage: number;
}

export interface DriverHotspot {
  rank: number;
  near: string;
  lat: number;
  lon: number;
  value: number;
  simulated_value: number;
  source_labels: string[];
  summary: string;
  drivers: Driver[];
  point: number | null; // index in the user's added points; null for the map's own hotspots
}

export interface MapDrivers {
  base_value: number;
  hotspots: DriverHotspot[];
  importance: { key: string; label: string; mean_abs: number }[];
  beeswarm: { key: string; label: string; points: [number, number][] }[]; // [SHAP, input value rank 0..1]
}

const UP = '#f43f5e';
const DOWN = '#10b981';
const signed = (v: number) => `${v > 0 ? '+' : ''}${v.toFixed(1)}`;

/** Running total from the model's average to its estimate, one step per driver. */
function Waterfall({ base, hotspot }: { base: number; hotspot: DriverHotspot }) {
  const steps = hotspot.drivers.map((d, i) => {
    const from = hotspot.drivers.slice(0, i).reduce((sum, p) => sum + p.shap, base);
    return { ...d, from, to: from + d.shap };
  });
  const all = [base, ...steps.map((s) => s.to)];
  const lo = Math.min(...all);
  const span = Math.max(...all) - lo || 1;
  const pct = (v: number) => ((v - lo) / span) * 100;
  return (
    <div className="space-y-1.5 text-[11px]">
      <div className="flex justify-between text-zinc-400">
        <span>Model average</span>
        <span className="font-mono">{base.toFixed(1)}</span>
      </div>
      {steps.map((s) => (
        <div key={s.key} className="grid grid-cols-[9rem_1fr_2.5rem] items-center gap-2">
          <span className="text-zinc-300 leading-tight">{s.label}</span>
          <div className="relative h-3 rounded bg-zinc-800/60">
            <div
              className="absolute h-full rounded-sm"
              style={{
                left: `${pct(Math.min(s.from, s.to))}%`,
                width: `${Math.max(0.8, (Math.abs(s.shap) / span) * 100)}%`,
                backgroundColor: s.shap > 0 ? UP : DOWN,
              }}
            />
          </div>
          <span className="font-mono text-right text-zinc-200">{signed(s.shap)}</span>
        </div>
      ))}
      <div className="flex justify-between border-t border-zinc-800 pt-1.5 font-semibold text-fg">
        <span>Estimate here</span>
        <span className="font-mono">{hotspot.value.toFixed(1)} µg/m³</span>
      </div>
    </div>
  );
}

/** SHAP values of cells spread over the whole map; colour is the input's value from low to high. */
function Beeswarm({ rows }: { rows: MapDrivers['beeswarm'] }) {
  const max = Math.max(1, ...rows.flatMap((r) => r.points.map(([s]) => Math.abs(s))));
  const x = (s: number) => 100 + (s / max) * 92;
  return (
    <div className="space-y-1 text-[11px]">
      {rows.map((r) => (
        <div key={r.key} className="grid grid-cols-[9rem_1fr] items-center gap-2">
          <span className="text-zinc-300 leading-tight">{r.label}</span>
          <svg viewBox="0 0 200 18" className="w-full" aria-hidden="true">
            <line x1="100" x2="100" y1="0" y2="18" stroke="var(--color-zinc-600)" strokeWidth="0.6" />
            {r.points.map(([s, rank], i) => (
              <circle key={i} cx={x(s)} cy={3 + ((i * 7) % 13)} r="1.4" fill={`hsl(${220 + rank * 130} 85% 62%)`} opacity="0.8" />
            ))}
          </svg>
        </div>
      ))}
      <div className="grid grid-cols-3 font-mono text-[10px] text-zinc-400 pl-[9.5rem]">
        <span>-{max.toFixed(0)}</span>
        <span className="text-center">0</span>
        <span className="text-right">+{max.toFixed(0)}</span>
      </div>
      <p className="text-[10px] text-zinc-400">Each dot is one place on the map, in µg/m³. Blue: low input value. Pink: high.</p>
    </div>
  );
}

function Importance({ rows }: { rows: MapDrivers['importance'] }) {
  const max = Math.max(...rows.map((r) => r.mean_abs)) || 1;
  return (
    <div className="space-y-1.5 text-[11px]">
      {rows.map((r) => (
        <div key={r.key} className="grid grid-cols-[9rem_1fr_2.5rem] items-center gap-2">
          <span className="text-zinc-300 leading-tight">{r.label}</span>
          <div className="h-3 rounded bg-zinc-800/60">
            <div className="h-full rounded-sm bg-blue-500" style={{ width: `${(r.mean_abs / max) * 100}%` }} />
          </div>
          <span className="font-mono text-right text-zinc-200">{r.mean_abs.toFixed(1)}</span>
        </div>
      ))}
      <p className="text-[10px] text-zinc-400">Average effect over the whole map, up or down, in µg/m³.</p>
    </div>
  );
}

const VIEWS = [
  ['waterfall', 'Waterfall'],
  ['beeswarm', 'Beeswarm'],
  ['bar', 'Whole map'],
] as const;

const tab = (on: boolean) =>
  `px-2 py-1 rounded text-[11px] font-medium transition-colors ${
    on ? 'bg-blue-600 text-white' : 'text-zinc-300 hover:text-fg bg-zinc-800/60'
  }`;

/** SHAP drivers of the day's map: `selected` is the index of the hotspot also picked on the map. */
export default function DriversPanel({
  drivers,
  selected,
  onSelect,
  adding,
  onAdd,
  onRemove,
}: {
  drivers: MapDrivers | null;
  selected: number;
  onSelect: (index: number) => void;
  adding: boolean;
  onAdd: (() => void) | null; // null: no more points can be added
  onRemove: (point: number) => void;
}) {
  const [view, setView] = useState<(typeof VIEWS)[number][0]>('waterfall');
  const spot = drivers?.hotspots[selected] ?? drivers?.hotspots[0];
  return (
    <section className="p-3 rounded-lg bg-surface border border-line space-y-3" aria-label="Model drivers">
      <h2 className="text-xs font-bold text-fg uppercase tracking-wider font-mono">What drives NO₂ here (SHAP)</h2>
      {!drivers || !spot ? (
        <p className="text-xs text-zinc-300">No explanation is available for this map.</p>
      ) : (
        <>
          <div className="flex flex-wrap gap-1" role="group" aria-label="Hotspot">
            {drivers.hotspots.map((h, i) => (
              <button key={h.rank} onClick={() => onSelect(i)} aria-pressed={h === spot} className={tab(h === spot)}>
                {h.rank}. {h.near}
              </button>
            ))}
            <button
              onClick={onAdd ?? undefined}
              disabled={!onAdd}
              aria-pressed={adding}
              title={onAdd ? 'Click, then pick a place on the map' : 'Remove a point to add another'}
              className={`${tab(adding)} flex items-center gap-1 cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed`}
            >
              <Plus className="w-3 h-3" /> {adding ? 'Click on the map…' : 'Add point'}
            </button>
          </div>
          <p className="text-xs text-zinc-200 leading-relaxed">{spot.summary}</p>
          {spot.point !== null && (
            <button
              onClick={() => onRemove(spot.point!)}
              className="flex items-center gap-1 text-[11px] text-rose-400 hover:text-rose-300 cursor-pointer"
            >
              <X className="w-3 h-3" /> Remove point {spot.rank}
            </button>
          )}
          <p className="text-[11px] text-zinc-300">
            With your scenario: <strong className="font-mono text-fg">{spot.simulated_value.toFixed(1)} µg/m³</strong>. Land
            use here: {spot.source_labels.join(', ')}.
          </p>
          <div className="flex gap-1" role="group" aria-label="Chart">
            {VIEWS.map(([id, label]) => (
              <button key={id} onClick={() => setView(id)} aria-pressed={view === id} className={tab(view === id)}>
                {label}
              </button>
            ))}
          </div>
          {view === 'waterfall' && <Waterfall base={drivers.base_value} hotspot={spot} />}
          {view === 'beeswarm' && <Beeswarm rows={drivers.beeswarm} />}
          {view === 'bar' && <Importance rows={drivers.importance} />}
          <p className="text-[10px] text-zinc-400 leading-relaxed">
            Exact SHAP values of the model that made this day&apos;s map, so the sliders do not change them. They show what the
            model relied on, not measured emission shares.
          </p>
        </>
      )}
    </section>
  );
}
