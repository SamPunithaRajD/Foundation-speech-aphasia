import React, { useId, useRef } from 'react';
import './Nico.css';

const EXPRESSIONS = new Set(['idle', 'happy', 'curious', 'thinking', 'listening', 'processing', 'success', 'error', 'goodbye']);

/** Original, reusable SVG character. Expressions are presentation states only; callers own app state. */
export default function Nico({ expression = 'idle', size = 'medium', className = '', label = 'Nico, the FoundationSpeech-Aphasia research mascot', tablet = true, interactive = false, onClick }) {
  const svgRef = useRef(null);
  const uid = useId().replace(/:/g, '');
  const id = name => `nico-${name}-${uid}`;
  const state = EXPRESSIONS.has(expression) ? expression : 'idle';
  const trackEyes = event => {
    if (!svgRef.current || window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    const box = svgRef.current.getBoundingClientRect();
    svgRef.current.style.setProperty('--nico-eye-x', `${Math.max(-1.5, Math.min(1.5, (event.clientX - box.left - box.width * .48) / box.width * 2.8))}px`);
    svgRef.current.style.setProperty('--nico-eye-y', `${Math.max(-1, Math.min(1, (event.clientY - box.top - box.height * .4) / box.height * 2))}px`);
  };
  const clearEyes = () => {
    svgRef.current?.style.setProperty('--nico-eye-x', '0px');
    svgRef.current?.style.setProperty('--nico-eye-y', '0px');
  };
  const art = <svg ref={svgRef} className={`nico-svg nico-${state}`} viewBox="0 0 300 300" role="img" aria-label={label} onPointerMove={trackEyes} onPointerLeave={clearEyes}>
    <title>{label}</title>
    <defs>
      <linearGradient id={id('fur')} x1="0" y1="0" x2="1" y2="1"><stop stopColor="#d88a4b"/><stop offset=".58" stopColor="#a9582b"/><stop offset="1" stopColor="#71391f"/></linearGradient>
      <linearGradient id={id('tail')} x1="0" y1="0" x2=".9" y2="1"><stop stopColor="#f2b36f"/><stop offset=".42" stopColor="#bd6a37"/><stop offset="1" stopColor="#814323"/></linearGradient>
      <linearGradient id={id('mint')} x1="0" y1="0" x2="1" y2="1"><stop stopColor="#8debd2"/><stop offset="1" stopColor="#168f7c"/></linearGradient>
      <filter id={id('shadow')} x="-30%" y="-30%" width="160%" height="180%"><feGaussianBlur stdDeviation="5"/></filter>
    </defs>
    <ellipse cx="148" cy="278" rx="91" ry="11" fill="#000" opacity=".26" filter={`url(#${id('shadow')})`}/>
    <g className="nico-tail">
      <path d="M89 226C28 240 7 204 21 155 37 99 85 65 119 86c28 17 16 51-12 59-24 7-41 27-28 44 10 14 35 8 48-8 5 22-10 39-38 45Z" fill={`url(#${id('tail')})`} stroke="#452519" strokeWidth="7" strokeLinejoin="round"/>
      <path d="M75 221c-25-2-37-18-32-39 4-19 19-34 40-38-12 14-13 26-4 35 11 11 29 8 43-3-4 24-21 40-47 45Z" fill="#f6d7a4" stroke="#d7955d" strokeWidth="4" strokeLinejoin="round"/>
      <path d="M32 151c10-29 31-48 54-54" fill="none" stroke="#f5c388" strokeWidth="5" strokeLinecap="round" opacity=".8"/>
    </g>
    <g className="nico-body">
      <path d="M102 190c-8 24-5 59 11 76 13 14 44 15 70 8 28-8 42-26 32-50l-18-45Z" fill={`url(#${id('fur')})`} stroke="#452519" strokeWidth="7" strokeLinejoin="round"/>
      <path d="M124 214c-3 19 2 39 13 52 13 4 29 3 42-2 2-16-5-34-14-51Z" fill="#ffe6c3"/>
      <path d="M113 267c-18 0-26 5-28 13 17 9 43 7 54 0l-4-12Zm84-1c14-3 27 1 31 10-13 11-38 9-51 3l4-11Z" fill="#9d532d" stroke="#452519" strokeWidth="6" strokeLinejoin="round"/>
    </g>
    <g className="nico-head">
      <path d="M87 105 72 42c-3-14 10-21 22-13l45 33Zm113-42 29-34c10-11 23-5 23 9l-1 65Z" fill={`url(#${id('fur')})`} stroke="#452519" strokeWidth="7" strokeLinejoin="round"/>
      <path d="m88 48 30 20-25 20Zm129-8-20 28 31 3Z" fill="#f28d7b" stroke="#8f482a" strokeWidth="4" strokeLinejoin="round"/>
      <path d="M79 128c0-48 35-78 79-78 48 0 81 31 81 77 0 44-28 77-79 78-48 1-81-31-81-77Z" fill={`url(#${id('fur')})`} stroke="#452519" strokeWidth="7"/>
      <path d="M102 143c1-22 19-38 42-35 17 2 29 13 31 30 3-20 20-34 39-30 15 3 23 16 20 32-4 26-22 43-48 48-29 6-56-4-73-20-8-7-12-15-11-25Z" fill="#ffe6c6"/>
      <ellipse cx="115" cy="158" rx="18" ry="11" fill="#f5a18e" opacity=".62"/><ellipse cx="213" cy="158" rx="17" ry="11" fill="#f5a18e" opacity=".62"/>
      <g className="nico-eyes"><ellipse cx="133" cy="117" rx="17" ry="23" fill="#fff"/><ellipse cx="199" cy="117" rx="17" ry="23" fill="#fff"/><ellipse cx="137" cy="120" rx="9" ry="14" fill="#402315"/><ellipse cx="195" cy="120" rx="9" ry="14" fill="#402315"/><circle cx="140" cy="114" r="4" fill="#fff"/><circle cx="198" cy="114" r="4" fill="#fff"/></g><path className="nico-eyes-closed" d="M116 120q16 13 31 0m36 0q16 13 31 0" fill="none" stroke="#402315" strokeWidth="5" strokeLinecap="round"/>
      <g className="nico-glasses" fill="none" stroke="#30241d" strokeWidth="5"><circle cx="133" cy="118" r="27"/><circle cx="199" cy="118" r="27"/><path d="M160 115c4-5 8-5 12 0M106 111l-12-4m132 4 12-4" strokeLinecap="round"/></g>
      <path d="M157 146c-1-8 6-12 14-12s15 4 14 12c-7 8-21 8-28 0Z" fill="#402315"/><path className="nico-mouth" d="M171 150v9m0 0c-7 14-19 11-21 1m21-1c7 14 19 11 21 1" fill="#e87967" stroke="#563020" strokeWidth="4" strokeLinecap="round"/><path className="nico-mouth-neutral" d="M160 158q11 5 22 0" fill="none" stroke="#563020" strokeWidth="4" strokeLinecap="round"/><path className="nico-mouth-thinking" d="M161 158h20" fill="none" stroke="#563020" strokeWidth="4" strokeLinecap="round"/><path className="nico-mouth-error" d="M160 163q11-10 22 0" fill="none" stroke="#563020" strokeWidth="4" strokeLinecap="round"/>
      <g className="nico-listen-lines" fill="none" stroke="#91ead0" strokeWidth="4" strokeLinecap="round"><path d="M49 117q-12 15 0 30m-10-39q-18 23 0 48M250 117q12 15 0 30m10-39q18 23 0 48"/></g>
      <g className="nico-curious-mark" fill="#ffc857"><text x="253" y="73" fontFamily="sans-serif" fontSize="34" fontWeight="800">?</text></g>
      <g className="nico-thinking-mark" fill="#ffc857"><circle cx="250" cy="52" r="4"/><circle cx="262" cy="43" r="5"/><circle cx="276" cy="34" r="6"/></g>
      <g className="nico-error-mark"><path d="m264 48-6 19m-1 10h.1" stroke="#f18483" strokeWidth="7" strokeLinecap="round"/></g>
    </g>
    <g className="nico-headphones">
      <path d="M78 122V99c0-43 34-72 79-72 46 0 78 29 78 72v23" fill="none" stroke="#124b43" strokeWidth="16" strokeLinecap="round"/>
      <path d="M79 121V99c0-42 34-68 78-68 45 0 77 27 77 68v22" fill="none" stroke={`url(#${id('mint')})`} strokeWidth="7" strokeLinecap="round"/>
      <g className="nico-earcup"><rect x="59" y="105" width="33" height="55" rx="14" fill="#126456" stroke="#102d2b" strokeWidth="6"/><rect x="63" y="110" width="25" height="45" rx="11" fill={`url(#${id('mint')})`}/><path d="M68 133h5l3-8 4 17 4-10h3" fill="none" stroke="#c9fff1" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"/></g>
      <g className="nico-earcup"><rect x="222" y="105" width="33" height="55" rx="14" fill="#126456" stroke="#102d2b" strokeWidth="6"/><rect x="226" y="110" width="25" height="45" rx="11" fill={`url(#${id('mint')})`}/><path d="M231 133h5l3-8 4 17 4-10h3" fill="none" stroke="#c9fff1" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"/></g>
    </g>
    <g className="nico-arms"><path d="M117 207c-14 2-22 16-13 26 8 10 29 9 39-1m62-24c15 0 23 14 14 24-8 9-26 9-37 0" fill="none" stroke="#884720" strokeWidth="17" strokeLinecap="round"/><circle cx="143" cy="230" r="10" fill="#d8894b"/><circle cx="185" cy="230" r="10" fill="#d8894b"/></g>
    {tablet && <g className="nico-tablet"><path d="m128 191 54-5 8 58-55 6Z" fill="#0b3431" stroke="#173b37" strokeWidth="5" strokeLinejoin="round"/><path d="m140 223 10-1 4-10 5 24 6-17 4 6 11-1" fill="none" stroke="#62e4c4" strokeWidth="4" strokeLinecap="round" strokeLinejoin="round"/><circle cx="177" cy="193" r="2" fill="#78af9e"/></g>}
    <g className="nico-laptop"><rect x="116" y="174" width="88" height="57" rx="7" fill="#0c2929" stroke="#164c43" strokeWidth="5"/><rect x="123" y="181" width="74" height="42" rx="3" fill="#123d38"/><path d="M133 204h11l5-11 6 19 6-14 5 6h17" fill="none" stroke="#70e9c8" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round"/><path d="m105 231 111 0-13 12h-86Z" fill="#70bba8" stroke="#173b37" strokeWidth="4" strokeLinejoin="round"/><path d="M130 234h12m5 0h12m5 0h12m5 0h8" stroke="#143f39" strokeWidth="2" strokeLinecap="round"/></g>
    <g className="nico-typing-hands"><path d="M126 215q-12 5-5 14 6 7 16 0m43-2q12 7 18-1 5-8-7-12" fill="#d8894b" stroke="#824322" strokeWidth="4" strokeLinecap="round"/><path d="M133 222v-5m8 8 2-5m38 4-2-5m8 5v-5" stroke="#f2bb80" strokeWidth="2.5" strokeLinecap="round"/></g>
    <g className="nico-thumbs-up"><path d="M205 222q10-5 16-17l5-15q2-5 7-3l1 15q13-5 19 1l-4 21q-9 13-27 15l-15-4Z" fill="#d8894b" stroke="#71391f" strokeWidth="5" strokeLinejoin="round"/><path d="m229 190 3-11q2-6 7-3 3 2 1 7l-2 10" fill="#e49a5a" stroke="#71391f" strokeWidth="4" strokeLinejoin="round"/></g>
    <g className="nico-wave-paw"><path d="M206 212q14-10 24-34" fill="none" stroke="#884720" strokeWidth="16" strokeLinecap="round"/><circle cx="231" cy="172" r="13" fill="#d8894b" stroke="#71391f" strokeWidth="4"/><path d="M224 162l-2-7m9 5v-8m8 10 3-6" stroke="#71391f" strokeWidth="3" strokeLinecap="round"/></g>
    <g className="nico-success-mark" fill="none" stroke="#ffbf4d" strokeWidth="5" strokeLinecap="round"><path d="m72 47 8-14m6 20 15-13m-1 25 17-3"/></g>
    <g className="nico-goodbye-mark" fill="none" stroke="#8fe4d0" strokeWidth="4" strokeLinecap="round"><path d="M265 77q15 10 0 20m8-28q22 17 0 36"/></g>
    <g className="nico-sparkles" fill="#69dfbf"><circle cx="43" cy="183" r="3"/><circle cx="259" cy="185" r="3"/><path d="M48 173v7m-3-3h7m204 17v7m-3-3h7" stroke="#69dfbf" strokeWidth="2"/></g>
  </svg>;
  return interactive
    ? <button type="button" className={`nico-button nico-size-${size} ${className}`} aria-label={label} onClick={onClick} onPointerMove={trackEyes} onPointerLeave={clearEyes}>{art}</button>
    : <span className={`nico-wrap nico-size-${size} ${className}`}>{art}</span>;
}
