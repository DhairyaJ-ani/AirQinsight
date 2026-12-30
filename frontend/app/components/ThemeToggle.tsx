'use client';

import { Moon, Sun } from 'lucide-react';
import { setTheme, useTheme } from '@/lib/theme';

export default function ThemeToggle({ className = '' }: { className?: string }) {
  const next = useTheme() === 'light' ? 'dark' : 'light';
  const label = `Switch to ${next} mode`;
  return (
    <button
      type="button"
      onClick={() => setTheme(next)}
      aria-label={label}
      title={label}
      className={`flex items-center justify-center w-8 h-8 shrink-0 rounded-md border border-line-strong bg-raised text-fg-muted hover:text-fg hover:bg-hover transition-colors cursor-pointer focus-visible:outline-2 focus-visible:outline-blue-500 ${className}`}
    >
      {next === 'light' ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
    </button>
  );
}
