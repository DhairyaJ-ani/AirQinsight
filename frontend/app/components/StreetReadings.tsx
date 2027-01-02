'use client';

import React, { useState } from 'react';
import { MapPin } from 'lucide-react';

const API_BASE = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

interface Saved {
  days: { date: string; spots: { station: string; value: number; hours: number }[] }[];
  used: number;
  left_out: number;
}

async function call(path: string, init: RequestInit) {
  const token = localStorage.getItem('access_token');
  const res = await fetch(`${API_BASE}/api/v1/evidence/street${path}`, { ...init, headers: token ? { Authorization: `Bearer ${token}` } : {} });
  const data = await res.json().catch(() => null);
  if (!res.ok) throw new Error(typeof data?.detail === 'string' ? data.detail : `The server answered HTTP ${res.status}`);
  return data;
}

/** Upload of measured street NO2 for a day with a map: at those spots the app shows it instead of the map's estimate. */
export default function StreetReadings() {
  const [saved, setSaved] = useState<Saved | null>(null);
  const [message, setMessage] = useState('');
  const [busy, setBusy] = useState(false);

  const run = async (work: () => Promise<void>) => {
    setBusy(true);
    setMessage('');
    try {
      await work();
    } catch (err) {
      setMessage(err instanceof Error ? err.message : 'The upload failed');
    }
    setBusy(false);
  };

  const upload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = ''; // the same file can be chosen again
    if (!file) return;
    const body = new FormData();
    body.append('file', file);
    run(async () => setSaved(await call('', { method: 'POST', body })));
  };

  const remove = (date: string) =>
    run(async () => {
      await call(`?date=${date}`, { method: 'DELETE' });
      setSaved((s) => s && { ...s, days: s.days.filter((d) => d.date !== date) });
      setMessage(`All uploaded readings of ${date} are removed.`);
    });

  return (
    <section className="p-4 bg-surface border border-line rounded-md space-y-2">
      <h2 className="flex items-center gap-2 text-sm font-semibold text-zinc-100">
        <MapPin className="w-4 h-4 text-emerald-400" /> Measured street readings (NO₂)
      </h2>
      <p className="text-xs text-zinc-400 leading-relaxed max-w-2xl">
        For a day we already have a map of, your measured values replace our estimate at those spots. CSV with the columns{' '}
        <span className="font-mono text-zinc-300">time, lat, lon, no2</span> and, if you like, <span className="font-mono text-zinc-300">name</span>:
        Indian time like 2026-12-30 14:05, NO₂ in µg/m³ from a calibrated sensor, up to 5 MB.
      </p>
      <label className={`inline-block px-3.5 py-1.5 rounded text-white text-xs font-medium focus-within:ring-2 focus-within:ring-blue-400 ${busy ? 'bg-zinc-600' : 'bg-blue-600 hover:bg-blue-500 cursor-pointer'}`}>
        {busy ? 'Working…' : 'Choose CSV'}
        <input type="file" accept=".csv,text/csv" className="sr-only" disabled={busy} onChange={upload} />
      </label>
      {message && <p role="status" className="text-xs text-amber-300">{message}</p>}
      {saved?.days.map((d) => (
        <p key={d.date} role="status" className="text-xs text-zinc-200">
          <strong>{d.date}</strong>: {d.spots.slice(0, 5).map((s) => `${s.station} ${s.value} µg/m³ (${s.hours} h)`).join(', ')}
          {d.spots.length > 5 ? ` and ${d.spots.length - 5} more spots` : ''}. Choose this day on the map to see them.{' '}
          <button type="button" disabled={busy} onClick={() => remove(d.date)} className="text-blue-400 underline cursor-pointer">Remove this day&apos;s uploaded readings</button>
        </p>
      ))}
      {saved && saved.left_out > 0 && saved.days.length > 0 && (
        <p className="text-[11px] text-zinc-400">{saved.used} readings used, {saved.left_out} left out: no clock time, outside Mumbai, impossible values or a day without a map.</p>
      )}
    </section>
  );
}
