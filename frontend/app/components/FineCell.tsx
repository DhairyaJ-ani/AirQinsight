import Link from 'next/link';

export interface FineCellValue {
  value: number;
  average: number;
  drivers: { label: string; ugm3: number }[];
}

/** The downscaled 250 m cell at a place, and what moves it (SHAP of the downscaling model). */
export default function FineCell({ cell }: { cell: FineCellValue }) {
  const largest = Math.max(1, ...cell.drivers.map((d) => Math.abs(d.ugm3)));
  return (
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
      <p className="text-[10px] text-zinc-400">Our model&apos;s explanation. A drone or a sensor here confirms it.{' '}
        <Link href="/accuracy" target="_blank" className="text-blue-400 underline">How accurate is this?</Link>
      </p>
    </div>
  );
}
