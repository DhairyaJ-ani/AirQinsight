'use client';

import { useCallback, useSyncExternalStore } from 'react';
import { useAuth } from './auth-context';
import { supabase } from './supabase';

export type Audience = 'general' | 'researcher' | 'officer';

export const AUDIENCES: { id: Audience; label: string; hint: string }[] = [
  { id: 'general', label: 'General', hint: 'The usual report' },
  { id: 'researcher', label: 'Researcher', hint: 'Reports laid out as a paper in English, with references' },
  { id: 'officer', label: 'Officer', hint: 'Reports as a note for the file, with the laws that apply' },
];

const KEY = 'audience';
const CHANGED = 'audience-changed';

const known = (value: unknown): Audience | null => AUDIENCES.find((a) => a.id === value)?.id ?? null;

function subscribe(onChange: () => void) {
  window.addEventListener(CHANGED, onChange);
  window.addEventListener('storage', onChange);
  return () => {
    window.removeEventListener(CHANGED, onChange);
    window.removeEventListener('storage', onChange);
  };
}

/** Who reads the reports. The login remembers it; without a login, this browser does. It changes the layout only and gives no rights. */
export function useAudience(): [Audience, (next: Audience) => void] {
  const { user } = useAuth();
  const here = useSyncExternalStore(subscribe, () => localStorage.getItem(KEY), () => null);
  const audience = known(here) ?? known(user?.user_metadata?.audience) ?? 'general';

  const choose = useCallback(
    (next: Audience) => {
      if (next === audience) return;
      localStorage.setItem(KEY, next);
      window.dispatchEvent(new Event(CHANGED));
      if (user) void supabase.auth.updateUser({ data: { audience: next } });
    },
    [audience, user]
  );
  return [audience, choose];
}
