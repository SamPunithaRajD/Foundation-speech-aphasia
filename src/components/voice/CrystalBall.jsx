import React, { useEffect, useRef, useState } from 'react';
import { Mic, Square } from 'lucide-react';

/** The microphone as a crystal ball. Press to start or stop; facets open with the live input level (decoration, not analysis). */
export default function CrystalBall({ mode, level, disabled, onClick }) {
  const host = useRef(null), state = useRef({ mode, level }), [ready, setReady] = useState(false);
  state.current = { mode, level };
  useEffect(() => {
    const allowed = window.matchMedia('(prefers-reduced-motion: no-preference)');
    let dispose = null, run = 0;
    const stop = () => { run += 1; dispose?.(); dispose = null; setReady(false); };
    const start = async () => {
      stop();
      if (!allowed.matches) return;
      const mine = run;
      try {
        const { createCrystalBall } = await import('./CrystalBallScene.js');
        if (mine !== run || !host.current) return;
        dispose = createCrystalBall(host.current, () => state.current);
        setReady(true);
      } catch { /* no WebGL: the still crystal stays */ }
    };
    start();
    allowed.addEventListener('change', start);
    return () => { allowed.removeEventListener('change', start); stop(); };
  }, []);
  const on = mode === 'recording' || mode === 'paused';
  return <button type="button" className={`crystal-ball is-${mode} ${ready ? 'is-3d' : ''}`} disabled={disabled} onClick={onClick} aria-label={on ? 'Stop recording' : 'Start recording'}>
    <svg className="crystal-still" viewBox="0 0 100 100" aria-hidden="true"><path d="M50 8 86 29v42L50 92 14 71V29ZM50 8 32 40h36ZM14 29l18 11-18 31M86 29 68 40l18 31M32 40l18 34 18-34M14 71l36 3 36-3M50 74v18"/></svg>
    <span ref={host} className="crystal-canvas" aria-hidden="true"/>
    <span className="crystal-icon" aria-hidden="true">{on ? <Square size={18}/> : <Mic size={24}/>}</span>
  </button>;
}
