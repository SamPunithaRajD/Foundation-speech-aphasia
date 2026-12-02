import { Activity, X } from 'lucide-react';

export default function AppLayout({pageKey,sidebar,menuOpen,onCloseMenu,header,children,toast,toastNote='Outputs are simulated for research demonstration.',onDismiss}) {
  return <div className="app-shell"><a className="skip-link" href="#main">Skip to content</a>{sidebar}{menuOpen&&<button className="menu-scrim" aria-label="Close navigation" onClick={onCloseMenu}/>}<div className="app-main">{header}<main id="main" tabIndex={-1} key={pageKey} className="main-content">{children}</main></div>{toast&&<div className="toast" role="status"><span className="toast-icon"><Activity size={15}/></span><div><b>{toast}</b><small>{toastNote}</small></div><button aria-label="Dismiss notification" onClick={onDismiss}><X size={15}/></button></div>}</div>;
}
