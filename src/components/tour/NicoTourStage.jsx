import React, { useEffect, useRef, useState } from 'react';
import { ArrowRight, Check, RotateCcw, X } from 'lucide-react';
import Nico from '../mascot/Nico';
import { reducedMotion } from './placement.js';

/** Total farewell durations (ms). The provider removes everything after these, whatever the animations do. */
export const FAREWELL_MS = { jump: 2500, seated: 1800, reduced: 1700 };
const JUMP_MS = 900;

const LANDER = { w: 150, h: 162, right: 24, bottom: 18 };

function landerSize() {
  return window.innerWidth < 640 ? { ...LANDER, w: 112, h: 121, right: 12, bottom: 12 } : LANDER;
}

/**
 * Nico outside the panel: jumps from `from` to the bottom-right corner, sits, curls his tail and waves.
 * mode: 'land' (completion, stays seated) | 'jump-bye' (skip/escape) | 'seated-bye' (after the completion card).
 */
function Lander({ from, mode, bubble }) {
  const reduced = reducedMotion();
  const [state, setState] = useState(mode === 'seated-bye' || reduced || !from ? 'sat' : 'flying');
  const geo = useRef(null);
  if (!geo.current) {
    const s = landerSize();
    const cx = window.innerWidth - s.right - s.w / 2, cy = window.innerHeight - s.bottom - s.h / 2;
    geo.current = { s, dx: from ? from.x - cx : 0, dy: from ? from.y - cy : 0 };
  }
  useEffect(() => {
    const ids = [];
    const at = (ms, fn) => ids.push(setTimeout(fn, ms));
    if (state === 'flying') at(JUMP_MS, () => setState('sat'));
    if (mode === 'jump-bye') at(reduced || !from ? 1250 : 2000, () => setState('leaving'));
    if (mode === 'seated-bye') at(reduced ? 1250 : 1300, () => setState('leaving'));
    return () => ids.forEach(clearTimeout);
  }, []); // eslint-disable-line react-hooks/exhaustive-deps -- one timeline per mount

  const { s, dx, dy } = geo.current;
  const expression = state === 'flying' ? 'happy' : mode === 'land' ? 'success' : 'goodbye';
  return <div className={`nico-tour-lander is-${state} ${reduced ? 'is-reduced' : ''}`}
    style={{ width: s.w, height: s.h, right: s.right, bottom: s.bottom, '--dx': `${dx}px`, '--dy': `${dy}px` }}>
    {state !== 'flying' && bubble && <div className="nico-tour-bubble is-lander" role="status">{bubble}</div>}
    <Nico expression={expression} size="large" tablet={false} className={state === 'flying' ? '' : 'nico-waving nico-sitting'}
      label={state === 'flying' ? 'Nico jumping down' : 'Nico sitting and waving'}/>
  </div>;
}

/** Greeting before the first step, completion card, and the goodbye — the parts of the tour outside the spotlight. */
export default function NicoTourStage({ phase, landing, farewell, onBegin, onSkip, onFinish, onReplay, onStartFirst }) {
  const beginRef = useRef(null);
  const primaryRef = useRef(null);
  useEffect(() => { if (phase === 'greeting') beginRef.current?.focus({ preventScroll: true }); }, [phase]);
  useEffect(() => { if (phase === 'complete') primaryRef.current?.focus({ preventScroll: true }); }, [phase]);

  if (phase === 'greeting') {
    return <div className="nico-tour-greeting" role="dialog" aria-modal="true" aria-labelledby="nico-greet-text">
      <div className="nico-tour-greet-card">
        <div className="nico-tour-bubble is-greet" id="nico-greet-text">Hi! I'm Nico! Your little guide to FoundationSpeech-Aphasia. Let me show you around!</div>
        <div data-nico-anchor className="nico-tour-greet-nico">
          <Nico size="large" expression="happy" tablet={false} className="nico-waving" label="Nico waving hello"/>
        </div>
        <div className="nico-tour-greet-actions">
          <button type="button" className="nico-tour-skip" onClick={onSkip}><X size={14}/> Skip tour</button>
          <button type="button" ref={beginRef} className="nico-tour-next" onClick={onBegin}>Let's go <ArrowRight size={15}/></button>
        </div>
        <span className="nico-tour-greet-timer" aria-hidden="true"/>
      </div>
    </div>;
  }

  if (phase === 'complete') {
    return <>
      <Lander from={landing} mode="land" bubble="You're all set! Your research journey starts here."/>
      <section className="nico-tour-complete" role="dialog" aria-modal="false" aria-labelledby="nico-done-title" aria-describedby="nico-done-text">
        <span className="nico-tour-done-icon"><Check size={16}/></span>
        <h2 id="nico-done-title">You're all set!</h2>
        <p id="nico-done-text">Nico has shown you around FoundationSpeech-Aphasia. You're ready to explore the workspace and start your first analysis.</p>
        <div className="nico-tour-complete-actions">
          <button type="button" ref={primaryRef} className="nico-tour-next" onClick={onStartFirst}>Start your first analysis <ArrowRight size={15}/></button>
          <button type="button" className="nico-tour-back" onClick={onReplay}><RotateCcw size={14}/> Replay tour</button>
          <button type="button" className="nico-tour-skip" onClick={onFinish}>Finish</button>
        </div>
      </section>
    </>;
  }

  if (phase === 'farewell' && farewell) {
    const bubble = farewell.kind === 'skip' ? 'No worries! See you around!' : 'Bye! Thanks for exploring with me. See you around!';
    return <Lander from={farewell.from} mode={farewell.seated ? 'seated-bye' : 'jump-bye'} bubble={bubble}/>;
  }
  return null;
}
