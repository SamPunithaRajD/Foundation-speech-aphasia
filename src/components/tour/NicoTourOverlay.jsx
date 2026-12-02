import React, { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { ArrowLeft, ArrowRight, Check, CircleDot, X } from 'lucide-react';
import Nico from '../mascot/Nico';
import { TOUR_STAGES, TOUR_STEPS, TOTAL_STEPS, stageIndexOf } from './tourSteps.js';
import { isSheet, panelPosition, scrollTargetIntoView, spotlightBox, visibleRect } from './placement.js';

const FIND_TIMEOUT_MS = 2500;
/** True when an ancestor scrolls horizontally, so the target can be brought into view sideways. */
const inScroller = el => {
  for (let n = el.parentElement; n && n !== document.body; n = n.parentElement) {
    if (n.scrollWidth > n.clientWidth + 1 && /(auto|scroll)/.test(getComputedStyle(n).overflowX)) return true;
  }
  return false;
};
const sameBox = (a, b) => a === b || (!!a && !!b && ['top', 'left', 'width', 'height'].every(k => Math.abs(a[k] - b[k]) < 0.5));

/** Progress line segmented by tour stage; the current stage fills in proportion to the steps seen in it. */
function StageProgress({ index }) {
  const step = TOUR_STEPS[index];
  const current = stageIndexOf(step.page);
  return <div className="nico-tour-stages" aria-hidden="true">
    {TOUR_STAGES.map((stage, i) => {
      const inStage = TOUR_STEPS.map((s, j) => [s, j]).filter(([s]) => s.page === stage.page);
      const done = inStage.filter(([, j]) => j <= index).length;
      const fill = i < current ? 1 : i > current ? 0 : done / inStage.length;
      return <span key={stage.page} className={i === current ? 'current' : ''} title={stage.label}><i style={{ transform: `scaleX(${fill})` }}/></span>;
    })}
  </div>;
}

/** Spotlight + narration panel for one tour step. Handles page changes, waiting for targets and live geometry. */
export default function NicoTourOverlay({ index, page, go, onNext, onBack, onSkip }) {
  const step = TOUR_STEPS[index];
  const [target, setTarget] = useState(null); // DOM element or null (centred step / not found)
  const [box, setBox] = useState(null);
  const [searching, setSearching] = useState(true);
  const [live, setLive] = useState({ status: null, title: null });
  const [size, setSize] = useState({ w: 380, h: 260 });
  const [sheet, setSheet] = useState(isSheet);
  const panelRef = useRef(null);
  const nextRef = useRef(null);
  const pageRef = useRef(page); pageRef.current = page;
  const goRef = useRef(go); goRef.current = go;

  // 1. Move to the step's page if needed, wait for its target to mount, scroll it into view.
  useEffect(() => {
    let cancelled = false, raf = 0, recheck = 0, nudged = false;
    setSearching(true);
    setLive({ status: step.status || null, title: null }); // never show the previous step's live text
    if (pageRef.current !== step.page) { setTarget(null); setBox(null); goRef.current(step.page); }
    const started = performance.now();
    const find = () => {
      if (cancelled) return;
      const el = step.target ? document.querySelector(step.target) : null;
      const er = el?.getBoundingClientRect();
      if (el && !nudged && er.width > 1 && (er.left < 0 || er.right > window.innerWidth) && inScroller(el)) {
        // Off to the side inside a horizontally scrolling row (e.g. the pipeline on a phone): bring it in.
        nudged = true;
        el.scrollIntoView({ block: 'nearest', inline: 'center', behavior: 'auto' });
      }
      if (el && visibleRect(el)) {
        const h = panelRef.current?.offsetHeight || 0;
        const opts = isSheet() ? { sheetHeight: h } : { panelHeight: h };
        scrollTargetIntoView(el, opts);
        // A smooth scroll can be interrupted (e.g. by the previous step's scroll); make sure the target ended up in view.
        recheck = setTimeout(() => { // re-measure: the panel may have grown once the step's status line rendered
          if (cancelled || !document.contains(el)) return;
          const h2 = panelRef.current?.offsetHeight || 0;
          scrollTargetIntoView(el, { ...(isSheet() ? { sheetHeight: h2 } : { panelHeight: h2 }), instant: true }); // no-op when already placed
        }, 700);
        const status = step.statusFrom ? el.querySelector(step.statusFrom)?.textContent?.trim() : null;
        const title = step.titleFrom ? el.querySelector(step.titleFrom)?.textContent?.trim() : null;
        setLive({ status: status || step.status || null, title });
        setTarget(el); setSearching(false);
        return;
      }
      if (!step.target || performance.now() - started > FIND_TIMEOUT_MS) {
        // No target (welcome) or not visible on this layout (e.g. the off-canvas sidebar on a phone): centred panel.
        setLive({ status: step.status || null, title: null });
        setTarget(null); setBox(null); setSearching(false);
        return;
      }
      raf = requestAnimationFrame(find);
    };
    raf = requestAnimationFrame(find);
    return () => { cancelled = true; cancelAnimationFrame(raf); clearTimeout(recheck); };
  }, [step]);

  // 2. Follow the target while scrolling, resizing and animating (one cheap rect read per frame).
  useEffect(() => {
    if (!target) return undefined;
    let raf = 0;
    const tick = () => {
      const r = document.contains(target) ? visibleRect(target) : null;
      const b = spotlightBox(r);
      setBox(prev => (sameBox(prev, b) ? prev : b));
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [target]);

  // 3. Panel size and layout mode.
  useLayoutEffect(() => {
    const el = panelRef.current;
    if (!el) return undefined;
    const measure = () => { setSize({ w: el.offsetWidth, h: el.offsetHeight }); setSheet(isSheet()); };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    window.addEventListener('resize', measure);
    return () => { ro.disconnect(); window.removeEventListener('resize', measure); };
  }, []);

  // While the bottom sheet is shown, pad the page so targets at the very end can still scroll above it.
  useEffect(() => {
    document.documentElement.classList.toggle('nico-tour-sheet-pad', sheet);
    return () => document.documentElement.classList.remove('nico-tour-sheet-pad');
  }, [sheet]);

  // 4. Keep keyboard focus on the primary control of each step, without scrolling the page.
  useEffect(() => { if (!searching) nextRef.current?.focus({ preventScroll: true }); }, [index, searching]);

  const last = index === TOTAL_STEPS - 1;
  const pos = sheet ? null : panelPosition(box, size.w, size.h);
  const title = step.titleFrom ? live.title || step.title || '' : step.title;
  const stage = TOUR_STAGES[stageIndexOf(step.page)];

  return <div className="nico-tour-root" data-searching={searching || undefined}>
    <div className="nico-tour-blocker" onClick={e => e.stopPropagation()} aria-hidden="true"/>
    <div className={`nico-tour-spotlight ${box ? '' : 'is-empty'}`} aria-hidden="true"
      style={box ? { top: box.top, left: box.left, width: box.width, height: box.height } : undefined}/>
    <section ref={panelRef} className={`nico-tour-panel ${sheet ? 'is-sheet' : `is-${pos.placement}`}`}
      style={pos ? { top: pos.top, left: pos.left } : undefined}
      role="dialog" aria-modal="true" aria-labelledby="nico-tour-title" aria-describedby="nico-tour-text">
      <div className="nico-tour-progress">
        <span className="nico-tour-count">Step {index + 1} of {TOTAL_STEPS}</span>
        <span className="nico-tour-stage-name">{stage?.label}</span>
      </div>
      <StageProgress index={index}/>
      <div className="nico-tour-body">
        <div className="nico-tour-avatar" data-nico-anchor>
          <Nico key={step.id} size="small" expression={step.expression} tablet={step.expression !== 'success'} label={`Nico is ${step.expression}`}/>
        </div>
        <div className="nico-tour-copy" aria-live="polite">
          <h2 id="nico-tour-title">{title}</h2>
          {live.status && <span className="nico-tour-status"><CircleDot size={11}/> Status shown on this page: <b>{live.status}</b></span>}
          <p id="nico-tour-text">{step.text}</p>
          {step.list && <ul className="nico-tour-list">{step.list.map(([item, kind]) =>
            <li key={item} className={`is-${kind}`}><span>{kind === 'available' ? 'Available' : 'Only if supported'}</span>{item}</li>)}</ul>}
          {step.substep && <div className="nico-tour-substeps" aria-label={`Part ${step.substep[0]} of ${step.substep[1]}`}>
            {Array.from({ length: step.substep[1] }, (_, i) => <i key={i} className={i < step.substep[0] ? 'on' : ''}/>)}
          </div>}
        </div>
      </div>
      <div className="nico-tour-controls">
        <button type="button" className="nico-tour-skip" onClick={onSkip}><X size={14}/> Skip tour</button>
        <span className="nico-tour-nav">
          <button type="button" className="nico-tour-back" onClick={onBack} disabled={index === 0} aria-label="Previous step"><ArrowLeft size={15}/> Back</button>
          <button type="button" ref={nextRef} className="nico-tour-next" onClick={onNext} aria-label={last ? 'Finish tour' : 'Next step'}>
            {last ? <>Finish tour <Check size={15}/></> : <>Next <ArrowRight size={15}/></>}
          </button>
        </span>
      </div>
      <p className="nico-tour-keys" aria-hidden="true">← → to move · Esc to leave</p>
    </section>
  </div>;
}
