import { useEffect } from 'react';
import { BrowserRouter, Navigate, Route, Routes, useLocation, useNavigate } from 'react-router-dom';
import { AnimatePresence, MotionConfig, motion } from 'framer-motion';

import { BackendProvider } from './context/BackendContext';
import { LabStateProvider, useLabState } from './context/LabStateContext';
import { LabLayout } from './components/LabLayout';
import { Homepage } from './home/Homepage';
import { LabHubPage } from './pages/LabHubPage';
import type { SceneId } from './lib/scenes';

import { Scene01Network } from './scenes/Scene01Network';
import { Scene02Matrix } from './scenes/Scene02Matrix';
import { Scene03Decomposition } from './scenes/Scene03Decomposition';
import { Scene04Compression } from './scenes/Scene04Compression';
import { Scene05Algorithms } from './scenes/Scene05Algorithms';
import { Scene06Experiments } from './scenes/Scene06Experiments';
import { Scene07Results } from './scenes/Scene07Results';
import { Scene08DatasetExplorer } from './scenes/Scene08DatasetExplorer';
import { Scene09DigitPlayground } from './scenes/Scene09DigitPlayground';
import { Scene10ModelEvaluation } from './scenes/Scene10ModelEvaluation';
import { SceneDataPrep } from './scenes/SceneDataPrep';

const SCENE_TO_ROUTE: Record<SceneId, string> = {
  dataset: '/lab/dataset',
  preparation: '/lab/preparation',
  network: '/lab/network',
  matrix: '/lab/matrix',
  decomposition: '/lab/svd',
  compression: '/lab/rank',
  algorithms: '/lab/algorithms',
  experiments: '/lab/experiments',
  evaluation: '/lab/evaluation',
  results: '/lab/results',
  draw: '/lab/draw',
};

function ScrollToTopOnRoute() {
  const { pathname } = useLocation();
  useEffect(() => {
    window.scrollTo(0, 0);
  }, [pathname]);
  return null;
}

function LabSceneFade({ children }: { children: React.ReactNode }) {
  return (
    <motion.div
      initial={{ opacity: 0, scale: 1.012 }}
      animate={{ opacity: 1, scale: 1 }}
      exit={{ opacity: 0, scale: 0.99 }}
      transition={{ duration: 0.3, ease: [0.22, 1, 0.36, 1] }}
      className="w-full h-full bg-[#09090B]"
    >
      {children}
    </motion.div>
  );
}

function RoutedExperience() {
  const location = useLocation();
  const navigate = useNavigate();
  const { selectedLayer, setSelectedLayer, matrixData, setMatrixData } = useLabState();

  const goScene = (id: SceneId) => navigate(SCENE_TO_ROUTE[id]);

  return (
    <AnimatePresence mode="wait">
      <Routes location={location} key={location.pathname}>
        <Route path="/" element={<Homepage />} />

        <Route path="/lab" element={<LabLayout><LabSceneFade><LabHubPage /></LabSceneFade></LabLayout>} />
        <Route
          path="/lab/network"
          element={
            <LabLayout>
              <LabSceneFade>
                <Scene01Network selectedLayer={selectedLayer} onSelectLayer={setSelectedLayer} onNavigate={goScene} />
              </LabSceneFade>
            </LabLayout>
          }
        />
        <Route
          path="/lab/matrix"
          element={
            <LabLayout>
              <LabSceneFade>
                <Scene02Matrix selectedLayer={selectedLayer} onSelectLayer={setSelectedLayer} onMatrixLoaded={setMatrixData} onNavigate={goScene} />
              </LabSceneFade>
            </LabLayout>
          }
        />
        <Route
          path="/lab/svd"
          element={
            <LabLayout>
              <LabSceneFade>
                <Scene03Decomposition matrixData={matrixData} onNavigate={goScene} />
              </LabSceneFade>
            </LabLayout>
          }
        />
        <Route path="/lab/rank" element={<LabLayout><LabSceneFade><Scene04Compression matrixData={matrixData} /></LabSceneFade></LabLayout>} />
        <Route path="/lab/algorithms" element={<LabLayout><LabSceneFade><Scene05Algorithms onNavigate={goScene} /></LabSceneFade></LabLayout>} />
        <Route path="/lab/experiments" element={<LabLayout><LabSceneFade><Scene06Experiments selectedLayer={selectedLayer} /></LabSceneFade></LabLayout>} />
        <Route path="/lab/results" element={<LabLayout><LabSceneFade><Scene07Results /></LabSceneFade></LabLayout>} />
        <Route path="/lab/dataset" element={<LabLayout><LabSceneFade><Scene08DatasetExplorer /></LabSceneFade></LabLayout>} />
        <Route path="/lab/preparation" element={<LabLayout><LabSceneFade><SceneDataPrep onNavigate={goScene} /></LabSceneFade></LabLayout>} />
        <Route path="/lab/draw" element={<LabLayout><LabSceneFade><Scene09DigitPlayground /></LabSceneFade></LabLayout>} />
        <Route path="/lab/evaluation" element={<LabLayout><LabSceneFade><Scene10ModelEvaluation /></LabSceneFade></LabLayout>} />

        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </AnimatePresence>
  );
}

export default function App() {
  return (
    <MotionConfig reducedMotion="user">
      <BackendProvider>
        <LabStateProvider>
          <BrowserRouter>
            <ScrollToTopOnRoute />
            <div className="inst-grain" aria-hidden="true" />
            <RoutedExperience />
          </BrowserRouter>
        </LabStateProvider>
      </BackendProvider>
    </MotionConfig>
  );
}
