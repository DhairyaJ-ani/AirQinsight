'use client';

import React, { useEffect, useState } from 'react';
import Link from 'next/link';
import { useRouter } from 'next/navigation';
import Navbar from '../components/Navbar';
import ReportGenerator from '../components/ReportGenerator';
import { PRESET_REGIONS } from '@/lib/constants';

const API_BASE = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

export default function ReportsPage() {
  const router = useRouter();
  const [dates, setDates] = useState<string[]>([]);
  const [date, setDate] = useState('');

  // The stored days and the newest one, as on the map page
  useEffect(() => {
    fetch(`${API_BASE}/api/v1/downscale/dates`)
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (!data?.dates?.length) return;
        setDates(data.dates);
        setDate(data.default_date);
      })
      .catch(() => {}); // the report then offers any day
  }, []);
  return (
    <div className="flex flex-col h-screen w-full bg-core text-zinc-100 overflow-hidden">
      <Navbar />
      <div className="flex-1 w-full overflow-hidden flex flex-col p-4 sm:p-6 max-w-7xl mx-auto">
        <div className="mb-4">
          <h1 className="text-xl sm:text-2xl font-bold tracking-tight text-fg flex items-center gap-2">
            Environmental Intelligence Reports
            <span className="text-xs px-2 py-0.5 rounded-full bg-blue-500/20 text-blue-400 border border-blue-500/30 font-mono font-medium">
              CPCB / WHO COMPLIANCE
            </span>
          </h1>
          <p className="text-xs sm:text-sm text-zinc-400 mt-1">
            Generate and inspect comprehensive multi-lingual satellite air quality audits, weather-adjusted trends, drone haze observations, and what-if simulation dossiers.{' '}
            <Link href="/accuracy" className="text-blue-400 underline">How accurate is the map?</Link>
          </p>
        </div>

        <div className="flex-1 bg-panel border border-line rounded-xl overflow-hidden shadow-2xl relative">
          <ReportGenerator
            isOpen={true}
            onClose={() => router.push('/')}
            locationName={PRESET_REGIONS[0].name}
            coords={PRESET_REGIONS[0].center}
            availableDates={dates}
            selectedDate={date || undefined}
            onDateChange={setDate}
          />
        </div>
      </div>
    </div>
  );
}
