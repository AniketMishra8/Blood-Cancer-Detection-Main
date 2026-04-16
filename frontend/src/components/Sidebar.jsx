import { NavLink } from 'react-router-dom';
import { useEffect, useState } from 'react';
import { getModelStatus } from '../api/client';

const navItems = [
  { path: '/', icon: '\ud83d\udcca', label: 'Dashboard' },
  { path: '/analysis', icon: '\ud83d\udd2c', label: 'New Analysis' },
  { path: '/patients', icon: '\ud83d\udc65', label: 'Patient Profiles' },
  { path: '/history', icon: '\ud83d\udccb', label: 'Analysis History' },
  { path: '/transparency', icon: '\ud83d\udd0d', label: 'Model Transparency' },
  { path: '/about', icon: '\u2139\ufe0f', label: 'About' },
];

export default function Sidebar({ isOpen, onClose }) {
  const [modelReady, setModelReady] = useState(false);

  useEffect(() => {
    getModelStatus()
      .then((info) => setModelReady(info.model_available ?? false))
      .catch(() => setModelReady(false));
  }, []);

  return (
    <>
      <aside className={`sidebar ${isOpen ? 'open' : ''}`}>
        <div className="sidebar-brand">
          <span className="brand-icon">{'\ud83e\ude78'}</span>
          <h2>BloodScan AI</h2>
        </div>

        <nav className="sidebar-nav">
          {navItems.map((item) => (
            <NavLink
              key={item.path}
              to={item.path}
              end={item.path === '/'}
              className={({ isActive }) => `nav-item ${isActive ? 'active' : ''}`}
              onClick={onClose}
            >
              <span className="nav-icon">{item.icon}</span>
              <span>{item.label}</span>
            </NavLink>
          ))}
        </nav>

        <div className="sidebar-footer">
          <div className="model-status">
            <span className={`status-dot ${modelReady ? 'active' : ''}`}></span>
            <span>Model: {modelReady ? 'Ready' : 'Not Trained'}</span>
          </div>
        </div>
      </aside>
    </>
  );
}
