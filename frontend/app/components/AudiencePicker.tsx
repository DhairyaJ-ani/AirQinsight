'use client';

import { AUDIENCES, useAudience } from '@/lib/audience';

/** "I am a": decides how reports are laid out and what the chat adds. */
export default function AudiencePicker() {
  const [audience, choose] = useAudience();
  return (
    <div className="flex items-center gap-1.5">
      <span className="text-[11px] font-medium text-zinc-400">Report for:</span>
      <div className="flex gap-1" role="radiogroup" aria-label="Who the report is for">
        {AUDIENCES.map((a) => (
          <button
            key={a.id}
            type="button"
            role="radio"
            aria-checked={audience === a.id}
            title={a.hint}
            onClick={() => choose(a.id)}
            className={`h-6 px-2.5 rounded border text-[11px] font-medium transition-all cursor-pointer ${
              audience === a.id
                ? 'bg-blue-600/25 border-blue-500/80 text-blue-200 ring-1 ring-blue-500/30'
                : 'bg-panel border-line-strong text-zinc-400 hover:border-line-strong hover:text-zinc-200'
            }`}
          >
            {a.label}
          </button>
        ))}
      </div>
    </div>
  );
}
