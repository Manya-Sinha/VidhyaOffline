import React from 'react';
import { NavLink } from 'react-router-dom';

const navItems = [
  { name: 'Dashboard', path: '/dashboard', icon: 'D' },
  { name: 'AI Tutor', path: '/ai-tutor', icon: 'AI' },
  { name: 'My Books', path: '/my-books', icon: 'B' },
  { name: 'Summarizer', path: '/summarizer', icon: 'S' },
  { name: 'Quiz Generator', path: '/quiz-generator', icon: 'Q' },
  { name: 'Flashcards', path: '/flashcards', icon: 'F' },
  { name: 'Mind Maps', path: '/mind-maps', icon: '◈' },
  { name: 'Exam Revision', path: '/exam-revision', icon: '⏱' },
  { name: 'Progress', path: '/progress', icon: '↗' },
  { name: 'Saved Materials', path: '/saved-materials', icon: '★' },
  { name: 'Student Profile', path: '/profile', icon: 'P' },
  { name: 'Language Settings', path: '/language-settings', icon: 'L' },
  { name: 'Settings', path: '/settings', icon: '⚙' },
];

function Sidebar({ isOpen, onNavigate }) {
  return (
    <aside className={`sidebar ${isOpen ? 'is-open' : ''}`}>
      <div className="brand-lockup">
        <span className="brand-mark" aria-hidden="true">V</span>
        <div>
          <p className="brand-name">VIDHYA OFFLINE</p>
          <p className="brand-caption">Learn at your own pace</p>
        </div>
      </div>
      <p className="nav-label">Workspace</p>
      <nav aria-label="Main navigation">
        <ul>
          {navItems.map((item) => (
            <li key={item.path}>
              <NavLink
                to={item.path}
                onClick={onNavigate}
                className={({ isActive }) => isActive ? 'active' : ''}
              >
                <span className="nav-icon" aria-hidden="true">{item.icon}</span>
                <span>{item.name}</span>
              </NavLink>
            </li>
          ))}
        </ul>
      </nav>
      <div className="sidebar-footer">
        <span className="online-dot" />
        <span>Your learning stays on this device</span>
      </div>
    </aside>
  );
}

export default Sidebar;
