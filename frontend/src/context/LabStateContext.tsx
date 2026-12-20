import React, { createContext, useContext, useState, useCallback, useEffect } from 'react';
import { api } from '../services/api';
import type { LayerMatrixResponse, ResultsResponse } from '../types/api';

interface LabStateValue {
  selectedLayer: 'conv2' | 'fc1';
  setSelectedLayer: (layer: 'conv2' | 'fc1') => void;
  matrixData: LayerMatrixResponse | null;
  setMatrixData: (m: LayerMatrixResponse | null) => void;
  results: ResultsResponse | null;
  refreshResults: () => Promise<void>;
}

const LabStateContext = createContext<LabStateValue>({
  selectedLayer: 'fc1',
  setSelectedLayer: () => {},
  matrixData: null,
  setMatrixData: () => {},
  results: null,
  refreshResults: async () => {},
});

/**
 * Shared scientific state across the Homepage and all /lab/* modules so
 * selecting a layer in Network Explorer seamlessly populates Matrix Playground,
 * SVD Studio, Rank Explorer, and Live Experiment Lab.
 */
export function LabStateProvider({ children }: { children: React.ReactNode }) {
  const [selectedLayer, setSelectedLayer] = useState<'conv2' | 'fc1'>('fc1');
  const [matrixData, setMatrixData] = useState<LayerMatrixResponse | null>(null);
  const [results, setResults] = useState<ResultsResponse | null>(null);

  const refreshResults = useCallback(async () => {
    try {
      const r = await api.results();
      setResults(r);
    } catch {
      setResults(null);
    }
  }, []);

  useEffect(() => {
    refreshResults();
  }, [refreshResults]);

  // Keep matrixData synced automatically when navigating directly to /lab/svd or /lab/rank
  useEffect(() => {
    let alive = true;
    api
      .layerMatrix(selectedLayer, 14, 24)
      .then((m) => {
        if (alive) setMatrixData(m);
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, [selectedLayer]);

  return (
    <LabStateContext.Provider
      value={{
        selectedLayer,
        setSelectedLayer,
        matrixData,
        setMatrixData,
        results,
        refreshResults,
      }}
    >
      {children}
    </LabStateContext.Provider>
  );
}

export function useLabState() {
  return useContext(LabStateContext);
}
