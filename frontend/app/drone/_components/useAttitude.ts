import { useEffect, useRef } from 'react';

export const droneApi = () => `${process.env.NEXT_PUBLIC_API_URL || `http://${window.location.hostname || 'localhost'}:8000`}/api/v1/drone`;

/** Calls ``onData`` with the flight controller's attitude, or null when the backend cannot be reached. Stops on unmount. */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export function useAttitude(onData: (data: any | null) => void) {
  const latest = useRef(onData);
  useEffect(() => {
    latest.current = onData;
  });

  useEffect(() => {
    let stopped = false;
    let polling = false;
    let timer: ReturnType<typeof setTimeout> | undefined;

    // Without a WebSocket: ask again only after the answer; fast with a drone connected, else every 2 s
    const poll = async () => {
      if (stopped) return;
      polling = true;
      let data = null;
      try {
        const res = await fetch(`${droneApi()}/attitude`);
        if (res.ok) data = await res.json();
      } catch {
        // unreachable: data stays null
      }
      if (stopped) return;
      latest.current(data);
      timer = setTimeout(poll, data?.connected ? 40 : 2000);
    };

    const ws = new WebSocket(`${droneApi().replace(/^http/, 'ws')}/ws/attitude`);
    ws.onmessage = (event) => {
      if (!stopped) latest.current(JSON.parse(event.data));
    };
    ws.onclose = () => {
      if (!polling) poll(); // also follows every connection error
    };

    return () => {
      stopped = true;
      clearTimeout(timer);
      ws.close();
    };
  }, []);
}
