import { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { downloadMaterialPdf } from '../api/materials';
import { useStudy } from '../context/StudyContext';

const KIND_LABELS = {
  summary: 'Summary',
  quiz: 'Quiz',
  flashcards: 'Flashcards',
  mindmap: 'Mind Map',
  exam: 'Exam Prep',
  tutor: 'AI Tutor',
};

const FILTERS = [
  { key: 'all', label: 'All' },
  { key: 'summary', label: 'Summaries' },
  { key: 'quiz', label: 'Quizzes' },
  { key: 'flashcards', label: 'Flashcards' },
  { key: 'mindmap', label: 'Mind Maps' },
  { key: 'exam', label: 'Exam Prep' },
  { key: 'tutor', label: 'AI Tutor' },
];

function SavedMaterials() {
  const navigate = useNavigate();
  const {
    savedMaterials,
    isLoadingMaterials,
    deleteSavedMaterial,
    openSavedMaterial,
  } = useStudy();
  const [filter, setFilter] = useState('all');
  const [deletingId, setDeletingId] = useState(null);
  const [downloadingId, setDownloadingId] = useState(null);
  const [error, setError] = useState('');

  const visibleItems = filter === 'all'
    ? savedMaterials
    : savedMaterials.filter((item) => item.kind === filter);

  function handleOpen(item) {
    const targetPath = openSavedMaterial(item);
    navigate(targetPath);
  }

  async function handleDownload(item, includeAnswers = true) {
    setError('');
    setDownloadingId(`${item.id}-${includeAnswers}`);
    try {
      await downloadMaterialPdf({
        kind: item.kind,
        title: item.title,
        sourceBook: item.sourceBook,
        topic: item.topic,
        data: item.data,
        includeAnswers,
      });
    } catch (err) {
      setError(err.message);
    } finally {
      setDownloadingId(null);
    }
  }

  async function handleDelete(item) {
    setError('');
    setDeletingId(item.id);
    try {
      await deleteSavedMaterial(item.id);
    } catch (err) {
      setError(err.message);
    } finally {
      setDeletingId(null);
    }
  }

  return (
    <div className="page">
      <header className="page-header">
        <p className="eyebrow">Your offline library</p>
        <h1>Saved Materials</h1>
        <p>Open, download as PDF, or remove saved summaries, quizzes, flashcard decks, and AI Tutor chats.</p>
      </header>

      <div className="mode-toggle" role="tablist" aria-label="Filter saved materials" style={{ marginBottom: '16px' }}>
        {FILTERS.map((f) => (
          <button
            key={f.key}
            type="button"
            role="tab"
            aria-selected={filter === f.key}
            className={`mode-tab ${filter === f.key ? 'is-active' : ''}`}
            onClick={() => setFilter(f.key)}
          >
            {f.label}
          </button>
        ))}
      </div>

      {error && <p className="error-message" role="alert" style={{ marginBottom: '12px' }}>{error}</p>}

      {isLoadingMaterials ? (
        <p className="status-message" role="status">Loading saved materials…</p>
      ) : visibleItems.length === 0 ? (
        <section className="panel">
          <div className="empty-prompt">
            No saved materials yet. Use the <strong>Save</strong> button in Summarizer, Quiz Generator, Flashcards, Mind Maps, or AI Tutor to store items here.
          </div>
        </section>
      ) : (
        <div className="saved-grid">
          {visibleItems.map((item) => (
            <article className="panel saved-card" key={item.id}>
              <div className="saved-card-head">
                <span className="mode-pill">{KIND_LABELS[item.kind] || item.kind}</span>
                <time dateTime={item.createdAt} className="result-meta">
                  {new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'short' })
                    .format(new Date(item.createdAt))}
                </time>
              </div>
              <h2 className="saved-card-title">{item.title}</h2>
              <p className="result-meta">
                Source: <strong>{item.sourceBook || 'General study'}</strong>
                {item.topic ? ` · Topic: ${item.topic}` : ''}
              </p>
              <div className="result-actions" style={{ marginTop: '14px' }}>
                <button
                  type="button"
                  className="button refresh-button"
                  onClick={() => handleOpen(item)}
                >
                  Open
                </button>
                {(item.kind === 'quiz' || item.kind === 'exam') ? (
                  <>
                    <button
                      type="button"
                      className="button button-secondary refresh-button"
                      disabled={downloadingId === `${item.id}-false`}
                      onClick={() => handleDownload(item, false)}
                    >
                      {downloadingId === `${item.id}-false` ? 'Exporting…' : 'PDF (Questions)'}
                    </button>
                    <button
                      type="button"
                      className="button button-secondary refresh-button"
                      disabled={downloadingId === `${item.id}-true`}
                      onClick={() => handleDownload(item, true)}
                    >
                      {downloadingId === `${item.id}-true` ? 'Exporting…' : 'PDF (Answers)'}
                    </button>
                  </>
                ) : (
                  <button
                    type="button"
                    className="button button-secondary refresh-button"
                    disabled={downloadingId === `${item.id}-true`}
                    onClick={() => handleDownload(item, true)}
                  >
                    {downloadingId === `${item.id}-true` ? 'Exporting…' : 'Download PDF'}
                  </button>
                )}
                <button
                  type="button"
                  className="button button-secondary refresh-button"
                  disabled={deletingId === item.id}
                  onClick={() => handleDelete(item)}
                >
                  {deletingId === item.id ? 'Deleting…' : 'Delete'}
                </button>
              </div>
            </article>
          ))}
        </div>
      )}
    </div>
  );
}

export default SavedMaterials;
