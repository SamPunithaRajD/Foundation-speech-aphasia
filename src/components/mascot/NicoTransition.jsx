import React from 'react';
import Nico from './Nico';

export default function NicoTransition() {
  return <div className="nico-transition" role="status" aria-live="polite" aria-label="Analysis ready">
    <div className="nico-transition-character">
      <Nico size="large" expression="success" label="Nico giving a thumbs-up as the analysis opens" />
      <span>Analysis ready</span>
    </div>
  </div>;
}
