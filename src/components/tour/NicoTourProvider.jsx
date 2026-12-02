import React, { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { TOUR_STEPS } from './tourSteps.js';
import { reducedMotion } from './placement.js';
import NicoTourOverlay from './NicoTourOverlay.jsx';
import NicoTourStage, { FAREWELL_MS } from './NicoTourStage.jsx';
import './NicoTour.css';

const STORAGE_KEY = 'fsa.nicoTour.completedAt';
const GREETING_MS = 3200;

const TourContext = createContext({ startTour() {}, active: false, completed: false });
export const useNicoTour = () => useContext(TourContext);

const readCompleted = () => { try { return !!window.localStorage.getItem(STORAGE_KEY); } catch { return false; } };
const writeCompleted = () => { try { window.localStorage.setItem(STORAGE_KEY, new Date().toISOString()); } catch { /* storage unavailable */ } };

/** Centre of the element Nico currently occupies (greeting card or the panel avatar), for the farewell jump. */
function nicoOrigin() {
  const el = document.querySelector('[data-nico-anchor]');
  if (!el) return null;
  const r = el.getBoundingClientRect();
  return { x: r.left + r.width / 2, y: r.top + r.height / 2 };
}

/**
 * Owns the whole tour lifecycle: idle → greeting → touring → complete → farewell → idle.
 * Skip and Escape go straight to farewell from any phase, so Nico always says hi first and bye last.
 * It sits above the page content, so tour state survives page changes made through `go()`.
 */
export function NicoTourProvider({ page, go, children }) {
  const [phase, setPhase] = useState('idle');
  const [index, setIndex] = useState(0);
  const [farewell, setFarewell] = useState(null); // { kind: 'finish' | 'skip', from, seated }
  const [landing, setLanding] = useState(null); // origin of the completion jump
  const [completed, setCompleted] = useState(readCompleted);
  const [run, setRun] = useState(0); // remounts the stage on replay

  const phaseRef = useRef(phase); phaseRef.current = phase;
  const goRef = useRef(go); goRef.current = go;
  const pageRef = useRef(page); pageRef.current = page;
  const timers = useRef(new Set());
  const returnFocus = useRef(null);

  const later = useCallback((fn, ms) => {
    const id = setTimeout(() => { timers.current.delete(id); fn(); }, ms);
    timers.current.add(id);
  }, []);
  const clearTimers = useCallback(() => { timers.current.forEach(clearTimeout); timers.current.clear(); }, []);
  useEffect(() => clearTimers, [clearTimers]);

  const cleanup = useCallback(() => {
    clearTimers();
    setPhase('idle'); setFarewell(null); setLanding(null); setIndex(0);
    const el = returnFocus.current; returnFocus.current = null;
    if (el && document.contains(el)) el.focus({ preventScroll: true });
  }, [clearTimers]);

  const startTour = useCallback(() => {
    clearTimers();
    if (phaseRef.current === 'idle' || phaseRef.current === 'farewell') returnFocus.current = document.activeElement;
    setFarewell(null); setLanding(null); setIndex(0); setRun(r => r + 1);
    setPhase('greeting');
    later(() => { if (phaseRef.current === 'greeting') setPhase('touring'); }, GREETING_MS);
  }, [clearTimers, later]);

  const begin = useCallback(() => { if (phaseRef.current === 'greeting') { clearTimers(); setPhase('touring'); } }, [clearTimers]);

  /** The single farewell path for Finish, Skip, Escape and Start-your-first-analysis. Runs at most once. */
  const exit = useCallback(kind => {
    const p = phaseRef.current;
    if (p === 'idle' || p === 'farewell') return;
    clearTimers();
    setFarewell({ kind, from: p === 'complete' ? null : nicoOrigin(), seated: p === 'complete' });
    setPhase('farewell');
    phaseRef.current = 'farewell';
    // Cleanup never depends on an animation event, so the tour cannot get stuck.
    later(cleanup, reducedMotion() ? FAREWELL_MS.reduced : FAREWELL_MS[p === 'complete' ? 'seated' : 'jump']);
  }, [cleanup, clearTimers, later]);

  const complete = useCallback(() => {
    setLanding(nicoOrigin());
    writeCompleted(); setCompleted(true);
    setPhase('complete');
  }, []);

  const indexRef = useRef(index); indexRef.current = index;
  const next = useCallback(() => {
    if (phaseRef.current !== 'touring') return;
    if (indexRef.current < TOUR_STEPS.length - 1) { indexRef.current += 1; setIndex(indexRef.current); } else complete();
  }, [complete]);
  const back = useCallback(() => {
    if (phaseRef.current !== 'touring' || indexRef.current === 0) return;
    indexRef.current -= 1; setIndex(indexRef.current);
  }, []);
  const skip = useCallback(() => exit('skip'), [exit]);
  const finish = useCallback(() => exit('finish'), [exit]);
  const startFirstAnalysis = useCallback(() => {
    if (pageRef.current !== 'New analysis') goRef.current('New analysis');
    exit('finish');
  }, [exit]);

  // Keyboard: → next, ← back, Esc leaves (with Nico's goodbye). Captured on document so the app's own
  // single-key shortcuts (N, Ctrl+K) cannot navigate away underneath the tour.
  useEffect(() => {
    if (phase === 'idle' || phase === 'farewell') return undefined;
    const onKey = e => {
      const key = e.key;
      if (key === 'Escape') { e.preventDefault(); e.stopPropagation(); phase === 'complete' ? finish() : skip(); return; }
      if (phase === 'complete') return; // the completion card is non-modal; leave other keys to the page
      if (key === 'ArrowRight') { e.preventDefault(); e.stopPropagation(); phase === 'greeting' ? begin() : next(); return; }
      if (key === 'ArrowLeft') { e.preventDefault(); e.stopPropagation(); back(); return; }
      if (key.toLowerCase() === 'n' || ((e.ctrlKey || e.metaKey) && key.toLowerCase() === 'k')) e.stopPropagation();
    };
    document.addEventListener('keydown', onKey, true);
    return () => document.removeEventListener('keydown', onKey, true);
  }, [phase, begin, next, back, skip, finish]);

  const value = useMemo(() => ({ startTour, active: phase !== 'idle', completed }), [startTour, phase, completed]);

  return <TourContext.Provider value={value}>
    {children}
    {phase !== 'idle' && createPortal(<>
      {phase === 'touring' && <NicoTourOverlay index={index} page={page} go={go} onNext={next} onBack={back} onSkip={skip}/>}
      <NicoTourStage key={run} phase={phase} landing={landing} farewell={farewell}
        onBegin={begin} onSkip={skip} onFinish={finish} onReplay={startTour} onStartFirst={startFirstAnalysis}/>
    </>, document.body)}
  </TourContext.Provider>;
}
