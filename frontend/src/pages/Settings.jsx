import { useState } from 'react';
import { deleteAllDocuments } from '../api/documents';
import { clearActivity, clearPreferences } from '../api/preferences';
import { useStudy } from '../context/StudyContext';

const TEXT_SIZE_OPTIONS = [
  { key: 'small', label: 'Small' },
  { key: 'medium', label: 'Medium (Default)' },
  { key: 'large', label: 'Large' },
  { key: 'xlarge', label: 'Extra Large' },
];

function Settings({ theme, onThemeChange, textSize = 'medium', onTextSizeChange }) {
  const { clearAllStudyState, refreshBooks } = useStudy();
  const [confirmingDelete, setConfirmingDelete] = useState(false);
  const [confirmingClearActivity, setConfirmingClearActivity] = useState(false);
  const [isDeleting, setIsDeleting] = useState(false);
  const [message, setMessage] = useState('');
  const [error, setError] = useState('');

  async function deleteData() {
    setIsDeleting(true);
    setError('');
    setMessage('');
    try {
      const result = await deleteAllDocuments();
      clearPreferences();
      await clearAllStudyState();
      await refreshBooks();
      localStorage.removeItem('vidhya-theme');
      localStorage.removeItem('vidhya-text-size');
      onThemeChange('light');
      onTextSizeChange?.('medium');
      setConfirmingDelete(false);
      setMessage(`Deleted ${result.deleted} ${result.deleted === 1 ? 'book' : 'books'} and cleared local study history, generated items, and preferences.`);
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setIsDeleting(false);
    }
  }

  function clearRecentActivity() {
    clearActivity();
    setConfirmingClearActivity(false);
    setMessage('Recent activity was cleared.');
    setError('');
  }

  return (
    <div className="page">
      <header className="page-header">
        <p className="eyebrow">Your preferences</p>
        <h1>Settings</h1>
        <p>Adjust how Vidhya looks and manage the learning data stored on this device.</p>
      </header>

      <section className="panel settings-panel">
        <h2 className="panel-title">Appearance</h2>
        <div className="settings-row">
          <div>
            <strong>Dark theme</strong>
            <p>Use a darker palette for your study space.</p>
          </div>
          <input
            className="switch"
            type="checkbox"
            role="switch"
            aria-label="Enable dark theme"
            checked={theme === 'dark'}
            onChange={(event) => onThemeChange(event.target.checked ? 'dark' : 'light')}
          />
        </div>
        <div className="settings-row">
          <div>
            <strong>Text size</strong>
            <p>Adjust reading size across lessons, flashcards, quizzes, and chat.</p>
          </div>
          <div className="text-size-options" role="radiogroup" aria-label="Text size">
            {TEXT_SIZE_OPTIONS.map((opt) => (
              <button
                key={opt.key}
                type="button"
                role="radio"
                aria-checked={textSize === opt.key}
                className={`text-size-pill ${textSize === opt.key ? 'is-selected' : ''}`}
                onClick={() => onTextSizeChange?.(opt.key)}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>
      </section>

      <section className="panel settings-panel danger-panel">
        <h2 className="panel-title">Data controls</h2>
        <div className="settings-row">
          <div>
            <strong>Clear recent activity</strong>
            <p>Remove the study activity list saved in this browser.</p>
          </div>
          {!confirmingClearActivity && (
            <button
              className="button button-secondary"
              type="button"
              onClick={() => {
                setMessage('');
                setError('');
                setConfirmingClearActivity(true);
              }}
            >
              Clear activity
            </button>
          )}
        </div>
        {confirmingClearActivity && (
          <div className="confirm-panel" role="alert">
            <p>This clears your local activity list but keeps your uploaded books and preferences.</p>
            <div className="confirm-actions">
              <button
                className="button button-secondary"
                type="button"
                onClick={() => setConfirmingClearActivity(false)}
              >
                Cancel
              </button>
              <button className="button" type="button" onClick={clearRecentActivity}>
                Clear activity
              </button>
            </div>
          </div>
        )}
        <div className="settings-row">
          <div>
            <strong>Delete all app data</strong>
            <p>Permanently remove uploaded PDFs, recent activity, and saved preferences from this device.</p>
          </div>
          {!confirmingDelete && (
            <button
              className="button button-danger"
              type="button"
              onClick={() => {
                setMessage('');
                setError('');
                setConfirmingDelete(true);
              }}
            >
              Delete all data
            </button>
          )}
        </div>
        {confirmingDelete && (
          <div className="confirm-panel" role="alert">
            <p>This cannot be undone. Your uploaded books and local study history will be deleted.</p>
            <div className="confirm-actions">
              <button
                className="button button-secondary"
                type="button"
                disabled={isDeleting}
                onClick={() => setConfirmingDelete(false)}
              >
                Keep my data
              </button>
              <button
                className="button button-danger"
                type="button"
                disabled={isDeleting}
                onClick={deleteData}
              >
                {isDeleting ? 'Deleting…' : 'Yes, delete everything'}
              </button>
            </div>
          </div>
        )}
        {message && <p className="status-message" role="status">{message}</p>}
        {error && <p className="error-message" role="alert">{error}</p>}
      </section>
    </div>
  );
}

export default Settings;
