'use client';

import { useEffect, useState } from 'react';
import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { MAPS_UNAVAILABLE } from '@/lib/googleMaps';

/** Says why the Google map is empty and where the maps work without a key. */
export default function MapKeyNotice() {
  const pathname = usePathname();
  const [failedOn, setFailedOn] = useState<string | null>(null);

  useEffect(() => {
    const show = () => setFailedOn(window.location.pathname);
    window.addEventListener(MAPS_UNAVAILABLE, show);
    return () => window.removeEventListener(MAPS_UNAVAILABLE, show);
  }, []);

  if (failedOn !== pathname) return null;
  return (
    <div role="status" className="fixed bottom-6 left-1/2 z-50 w-[min(28rem,90vw)] -translate-x-1/2 rounded-lg border border-line bg-surface p-4 text-sm text-zinc-200 shadow-lg">
      <p className="font-medium">This map needs a Google Maps key</p>
      <p className="mt-1 text-xs text-zinc-400">
        Set NEXT_PUBLIC_GOOGLE_MAPS_API_KEY in frontend/.env.local and restart. Without a key, these work:
      </p>
      <p className="mt-2 flex gap-4 text-xs">
        <Link href="/visualization" className="text-blue-400 underline">Map on Plume Flow</Link>
        <Link href="/chatbot" className="text-blue-400 underline">Chatbot</Link>
        <Link href="/accuracy" className="text-blue-400 underline">Map accuracy</Link>
      </p>
    </div>
  );
}
