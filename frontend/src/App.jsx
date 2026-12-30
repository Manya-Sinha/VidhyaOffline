import { useEffect, useState } from 'react';
import { BrowserRouter as Router, Routes, Route, Navigate, useLocation } from 'react-router-dom';
import Sidebar from './components/Sidebar';
import { StudyProvider } from './context/StudyContext';
import Dashboard from './pages/Dashboard';
import AITutor from './pages/AITutor';
import MyBooks from './pages/MyBooks';
import Summarizer from './pages/Summarizer';
import QuizGenerator from './pages/QuizGenerator';
import Flashcards from './pages/Flashcards';
import MindMaps from './pages/MindMaps';
import ExamRevision from './pages/ExamRevision';
import Progress from './pages/Progress';
import SavedMaterials from './pages/SavedMaterials';
import StudentProfile from './pages/StudentProfile';
import LanguageSettings from './pages/LanguageSettings';
import Settings from './pages/Settings';
import './App.css';

const TEXT_SIZES = ['small', 'medium', 'large', 'xlarge'];

const pageTitles = {
  '/dashboard': 'Dashboard',
  '/ai-tutor': 'AI Tutor',
  '/my-books': 'My Books',
  '/summarizer': 'Summarizer',
  '/quiz-generator': 'Quiz Generator',
  '/flashcards': 'Flashcards',
  '/mind-maps': 'Mind Maps',
  '/exam-revision': 'Exam Revision',
  '/progress': 'Progress & Weak Topics',
  '/saved-materials': 'Saved Materials',
  '/profile': 'Student Profile',
  '/language-settings': 'Language Settings',
  '/settings': 'Settings',
};

function AppShell() {
  const location = useLocation();
  const [menuOpen, setMenuOpen] = useState(false);
  const [theme, setTheme] = useState(
    () => localStorage.getItem('vidhya-theme') || 'light'
  );
  const [textSize, setTextSize] = useState(() => {
    const saved = localStorage.getItem('vidhya-text-size');
    return TEXT_SIZES.includes(saved) ? saved : 'medium';
  });
  const pageTitle = pageTitles[location.pathname] || 'VIDHYA OFFLINE';

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem('vidhya-theme', theme);
  }, [theme]);

  useEffect(() => {
    document.documentElement.dataset.textSize = textSize;
    localStorage.setItem('vidhya-text-size', textSize);
  }, [textSize]);

  useEffect(() => {
    document.title = `${pageTitle} · VIDHYA OFFLINE`;
  }, [pageTitle]);

  useEffect(() => {
    setMenuOpen(false);
  }, [location.pathname]);

  useEffect(() => {
    if (!menuOpen) return undefined;
    function onKeyDown(e) {
      if (e.key === 'Escape') setMenuOpen(false);
    }
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [menuOpen]);

  function updateTheme(nextTheme) {
    document.documentElement.dataset.theme = nextTheme;
    setTheme(nextTheme);
  }

  function updateTextSize(nextSize) {
    if (TEXT_SIZES.includes(nextSize)) {
      document.documentElement.dataset.textSize = nextSize;
      setTextSize(nextSize);
    }
  }

  const sizeIdx = TEXT_SIZES.indexOf(textSize);

  return (
    <div className="app-container">
      <a className="skip-link" href="#main-content">Skip to main content</a>
      <button
        className={`backdrop ${menuOpen ? 'is-visible' : ''}`}
        type="button"
        aria-label="Close navigation menu"
        onClick={() => setMenuOpen(false)}
      />
      <Sidebar isOpen={menuOpen} onNavigate={() => setMenuOpen(false)} />
      <main id="main-content" tabIndex={-1} className="main-content">
        <header className="topbar">
          <button
            className="menu-toggle"
            type="button"
            aria-label={menuOpen ? 'Close navigation menu' : 'Open navigation menu'}
            aria-expanded={menuOpen}
            onClick={() => setMenuOpen((open) => !open)}
          >
            <span aria-hidden="true">{menuOpen ? '×' : '☰'}</span>
          </button>
          <div>
            <p className="topbar-kicker">Your learning space</p>
            <h1 className="topbar-title">{pageTitle}</h1>
          </div>
          <span className="topbar-spacer" />
          <div className="topbar-tools">
            <div className="text-size-topbar" role="group" aria-label="Text size">
              <button
                type="button"
                className="topbar-text-btn"
                aria-label="Decrease text size"
                title="Smaller text"
                disabled={sizeIdx <= 0}
                onClick={() => updateTextSize(TEXT_SIZES[Math.max(0, sizeIdx - 1)])}
              >
                A-
              </button>
              <button
                type="button"
                className="topbar-text-btn"
                aria-label="Increase text size"
                title="Larger text"
                disabled={sizeIdx >= TEXT_SIZES.length - 1}
                onClick={() => updateTextSize(TEXT_SIZES[Math.min(TEXT_SIZES.length - 1, sizeIdx + 1)])}
              >
                A+
              </button>
            </div>
            <span className="local-badge"><span className="online-dot" /> Works offline</span>
          </div>
        </header>
        <div className="page-content">
          <Routes>
            <Route path="/" element={<Navigate to="/dashboard" replace />} />
            <Route path="/dashboard" element={<Dashboard />} />
            <Route path="/ai-tutor" element={<AITutor />} />
            <Route path="/my-books" element={<MyBooks />} />
            <Route path="/summarizer" element={<Summarizer />} />
            <Route path="/quiz-generator" element={<QuizGenerator />} />
            <Route path="/flashcards" element={<Flashcards />} />
            <Route path="/mind-maps" element={<MindMaps />} />
            <Route path="/exam-revision" element={<ExamRevision />} />
            <Route path="/progress" element={<Progress />} />
            <Route path="/saved-materials" element={<SavedMaterials />} />
            <Route path="/profile" element={<StudentProfile />} />
            <Route path="/language-settings" element={<LanguageSettings />} />
            <Route
              path="/settings"
              element={
                <Settings
                  theme={theme}
                  onThemeChange={updateTheme}
                  textSize={textSize}
                  onTextSizeChange={updateTextSize}
                />
              }
            />
          </Routes>
        </div>
      </main>
    </div>
  );
}

function App() {
  return (
    <Router>
      <StudyProvider>
        <AppShell />
      </StudyProvider>
    </Router>
  );
}

export default App;
