import React, { createContext, useContext, useEffect, useState, useCallback } from 'react';
import { api } from '../services/api';
import type { HealthResponse } from '../types/api';

interface BackendContextValue {
  health: HealthResponse | null;
  online: boolean;
  checking: boolean;
  refreshHealth: () => Promise<void>;
}

const BackendContext = createContext<BackendContextValue>({
  health: null,
  online: false,
  checking: true,
  refreshHealth: async () => {},
});

export function BackendProvider({ children }: { children: React.ReactNode }) {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [online, setOnline] = useState(false);
  const [checking, setChecking] = useState(true);

  const refreshHealth = useCallback(async () => {
    try {
      const h = await api.health();
      setHealth(h);
      setOnline(true);
    } catch {
      setHealth(null);
      setOnline(false);
    } finally {
      setChecking(false);
    }
  }, []);

  useEffect(() => {
    refreshHealth();
    const timer = window.setInterval(refreshHealth, 15000);
    return () => window.clearInterval(timer);
  }, [refreshHealth]);

  return (
    <BackendContext.Provider value={{ health, online, checking, refreshHealth }}>
      {children}
    </BackendContext.Provider>
  );
}

export function useBackend() {
  return useContext(BackendContext);
}
