'use client';

import React, { useEffect, useState } from 'react';
import { Download } from 'lucide-react';
import Navbar from '../components/Navbar';

const API = `${process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'}/api/v1/evidence`;

interface Score {
  period: string; stations: number; station_days: number; mean_error: number; error_of_average: number; rmse: number;
  match_days: number; match_places: number; above_limit: number; above_limit_found: number;
}
interface Accuracy {
  scores: Score[];
  often_above_limit: { period: string; station: string; days_above: number; days: number; highest: number }[];
  cite: string;
}

const ROWS: [string, (s: Score) => string][] = [
  ['CPCB stations compared', (s) => `${s.stations} (${s.station_days} station days)`],
  ['Average difference from the station', (s) => `${s.mean_error} µg/m³`],
  ['Typical error (RMSE)', (s) => `${s.rmse} µg/m³`],
  ['Same error if we always guessed the average', (s) => `${s.error_of_average} µg/m³`],
  ['Match with good and bad days (1 is perfect)', (s) => String(s.match_days)],
  ['Match with cleaner and dirtier places (1 is perfect)', (s) => String(s.match_places)],
  ['Station readings above 80 µg/m³ that the map found', (s) => `${s.above_limit_found} of ${s.above_limit}`],
];

export default function AccuracyPage() {
  const [data, setData] = useState<Accuracy | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    fetch(`${API}/accuracy`).then((r) => (r.ok ? r.json() : Promise.reject(r.status))).then(setData).catch(() => setFailed(true));
  }, []);

  return (
    <div className="min-h-screen w-full bg-core text-fg">
      <Navbar />
      <main className="max-w-4xl mx-auto p-4 sm:p-6 space-y-6 text-sm">
        <div>
          <h1 className="text-2xl font-bold">How accurate is the NO₂ map?</h1>
          <p className="text-zinc-400 mt-1">
            We compared the ground-level map of Mumbai with every CPCB station day we have. Use it to compare days. Do not use it
            to compare neighbourhoods or to call an area safe.
          </p>
        </div>
        {failed && <p role="alert">The accuracy data could not be loaded. Is the backend running?</p>}
        {data && (
          <>
            <div className="overflow-x-auto bg-panel border border-line rounded-xl">
              <table className="w-full text-left">
                <thead>
                  <tr className="border-b border-line">
                    <th className="p-3">Check</th>
                    {data.scores.map((s) => <th key={s.period} className="p-3">{s.period}</th>)}
                  </tr>
                </thead>
                <tbody>
                  {ROWS.map(([label, value]) => (
                    <tr key={label} className="border-b border-line last:border-0">
                      <td className="p-3 text-zinc-400">{label}</td>
                      {data.scores.map((s) => <td key={s.period} className="p-3 font-mono">{value(s)}</td>)}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <a href={`${API}/csv`} className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-white font-semibold">
              <Download className="w-4 h-4" /> Download evidence (CSV)
            </a>
            <section>
              <h2 className="text-lg font-semibold">Stations most often above the CPCB limit</h2>
              <p className="text-zinc-400">Measured, not from the map. A high station does not prove which site causes it. Stations close together can also disagree: two about 1 km apart in Bandra averaged 21 and 46 µg/m³ on the same 18 days of 2025. Days with a stuck sensor are left out.</p>
              <ul className="mt-2 space-y-1">
                {data.often_above_limit.map((p) => (
                  <li key={p.period + p.station}>{p.period}: <b>{p.station}</b>, {p.days_above} of {p.days} days, highest {Math.round(p.highest)} µg/m³</li>
                ))}
              </ul>
            </section>
            <p className="text-xs text-zinc-400">{data.cite}</p>
          </>
        )}
      </main>
    </div>
  );
}
