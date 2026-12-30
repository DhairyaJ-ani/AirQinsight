'use client';

import { useSyncExternalStore } from 'react';

export type Theme = 'dark' | 'light';

const KEY = 'airq-theme'; // also read by the script in app/layout.tsx
const EVENT = 'airq-theme-change';

export function currentTheme(): Theme {
  return document.documentElement.classList.contains('light') ? 'light' : 'dark';
}

function show(theme: Theme) {
  document.documentElement.classList.toggle('light', theme === 'light');
  window.dispatchEvent(new Event(EVENT));
}

export function setTheme(theme: Theme) {
  try {
    localStorage.setItem(KEY, theme);
  } catch {
    // storage blocked: the choice lasts until the page is reloaded
  }
  show(theme);
}

function subscribe(onChange: () => void) {
  const otherTab = (e: StorageEvent) => {
    if (e.key === KEY) show(e.newValue === 'light' ? 'light' : 'dark');
  };
  window.addEventListener(EVENT, onChange);
  window.addEventListener('storage', otherTab);
  return () => {
    window.removeEventListener(EVENT, onChange);
    window.removeEventListener('storage', otherTab);
  };
}

/** The theme on screen, for what CSS cannot colour (map tiles, canvases). */
export function useTheme(): Theme {
  return useSyncExternalStore(subscribe, currentTheme, () => 'dark');
}
