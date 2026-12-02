import React, { useEffect, useRef, useState } from 'react';

// Still picture: stacked sound ridges. Shown until 3D is ready, and instead of it on phones, with reduced motion or without WebGL.
const RIDGES = Array.from({ length: 11 }, (_, r) => {
  const pts = Array.from({ length: 81 }, (_, c) => {
    const x = c / 80 * 2 - 1;
    const w = Math.abs(Math.sin(c * 0.42 + r * 0.9) + 0.6 * Math.sin(c * 0.83 - r * 1.3));
    return `${c * 10},${(90 + r * 15 - w * Math.exp(-x * x * 4) * 34).toFixed(1)}`;
  });
  return `M${pts.join('L')}`;
});

/** Decoration only: never shows results. `level` (0..1) is the live microphone level; leave it out for calm idle motion. */
export default function VoiceField({ level = null, still = false, className = '' }) {
  const host = useRef(null), levelRef = useRef(level), [ready, setReady] = useState(false);
  levelRef.current = level;
  useEffect(() => {
    if (still) return undefined;
    const allowed = window.matchMedia('(min-width: 901px) and (prefers-reduced-motion: no-preference)');
    let dispose = null, run = 0;
    const stop = () => { run += 1; dispose?.(); dispose = null; setReady(false); };
    const start = async () => {
      stop();
      if (!allowed.matches) return;
      const mine = run;
      try {
        const { createVoiceField } = await import('./VoiceFieldScene.js');
        if (mine !== run || !host.current) return;
        dispose = createVoiceField(host.current, () => levelRef.current);
        setReady(true);
      } catch { /* no WebGL: the still picture stays */ }
    };
    start();
    allowed.addEventListener('change', start);
    return () => { allowed.removeEventListener('change', start); stop(); };
  }, [still]);
  return <div className={`voice-field ${ready ? 'is-3d' : ''} ${className}`} aria-hidden="true">
    <svg viewBox="0 0 800 250" preserveAspectRatio="xMidYMid slice">{RIDGES.map((d, i) => <path key={i} d={d} opacity={0.22 + i * 0.06}/>)}</svg>
    <div ref={host} className="voice-field-canvas"/>
  </div>;
}
