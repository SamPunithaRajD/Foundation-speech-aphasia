import React from 'react';
import Nico from './Nico';

const expressions = [
  ['idle', 'Idle', 'At rest'],
  ['happy', 'Happy', 'Bright and cheerful'],
  ['curious', 'Curious', 'Ready to explore'],
  ['thinking', 'Thinking', 'Considering the next step'],
  ['listening', 'Listening', 'Taking in the speech sample'],
  ['processing', 'Processing', 'Working through analysis'],
  ['success', 'Success', 'Workflow completed'],
  ['error', 'Error', 'A step needs attention'],
  ['goodbye', 'Goodbye', 'Closing the introduction'],
];

export default function NicoExpressionGallery() {
  return <section className="nico-expression-gallery" aria-labelledby="nico-expression-title">
    <div className="nico-expression-heading">
      <h3 id="nico-expression-title">Nico’s expression set</h3>
      <p>Each expression reflects an interface moment; it does not represent a clinical interpretation.</p>
    </div>
    <div className="nico-expression-grid">
      {expressions.map(([expression, title, note]) => <div className="nico-expression-item" key={expression}>
        <Nico size="small" expression={expression} label={`Nico expression: ${title}`} />
        <b>{title}</b>
        <small>{note}</small>
      </div>)}
    </div>
  </section>;
}
