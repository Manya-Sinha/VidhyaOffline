import { useState } from 'react';
import { Link } from 'react-router-dom';
import { downloadMaterialPdf } from '../api/materials';
import { useStudy } from '../context/StudyContext';

const TOOL_KIND_MAP = {
  summarizer: 'summary',
  quiz: 'quiz',
  flashcards: 'flashcards',
  exam: 'exam',
};

function StudyGenerator({
  toolKey,
  title,
  description,
  actionLabel,
  activity,
  activityKind,
  aiMode = 'general',
  endpoint = null,
  promptBuilder,
  parseResult,
  renderResult,
  resultTitle,
  countLabel,
  countMaximum = 10,
  showTopicInput = true,
  topicLabel = 'Chapter or topic focus (optional)',
  topicPlaceholder = 'e.g., Chapter 2, Photosynthesis, Domestic animals',
  extraControls = null,
  extraBanner = null,
}) {
  const {
    documents,
    isLoadingBooks,
    booksError,
    tools,
    generatingTools,
    setToolField,
    clearToolResult,
    generateStudyTool,
    saveCurrentMaterial,
  } = useStudy();

  const [saveFeedback, setSaveFeedback] = useState('');
  const [actionError, setActionError] = useState('');
  const [isSaving, setIsSaving] = useState(false);
  const [isDownloading, setIsDownloading] = useState(false);

  const toolState = tools[toolKey];
  const isGenerating = generatingTools[toolKey];
  const {
    selectedFilename,
    count,
    topic = '',
    viewMode = 'form',
    result,
    sourceNote,
    generatedFrom,
    error,
    updatedAt,
  } = toolState;

  const controlId = title.toLowerCase().replace(/[^a-z0-9]+/g, '-');
  const showFullResult = Boolean(result) && viewMode === 'result' && !isGenerating;
  const materialKind = TOOL_KIND_MAP[toolKey] || 'summary';

  function buildMaterialTitle() {
    if (toolKey === 'summarizer' && result?.title) {
      return result.title;
    }
    const base = toolKey === 'quiz'
      ? 'Practice Quiz'
      : toolKey === 'flashcards'
        ? 'Flashcard Deck'
        : toolKey === 'exam'
          ? 'Exam Revision Pack'
          : 'Study Summary';
    if (topic?.trim()) return `${base}: ${topic.trim()}`;
    if (generatedFrom) return `${base} — ${generatedFrom.replace(/\.pdf$/i, '')}`;
    return base;
  }

  async function handleSave() {
    if (!result || isSaving) return;
    setIsSaving(true);
    setActionError('');
    setSaveFeedback('');
    try {
      await saveCurrentMaterial({
        kind: materialKind,
        title: buildMaterialTitle(),
        sourceBook: generatedFrom || selectedFilename || '',
        topic: topic || '',
        data: result,
      });
      setSaveFeedback('Saved to Saved Materials.');
    } catch (err) {
      setActionError(err.message);
    } finally {
      setIsSaving(false);
    }
  }

  async function handleDownload(includeAnswers = true) {
    if (!result || isDownloading) return;
    setIsDownloading(true);
    setActionError('');
    try {
      await downloadMaterialPdf({
        kind: materialKind,
        title: buildMaterialTitle(),
        sourceBook: generatedFrom || selectedFilename || '',
        topic: topic || '',
        data: result,
        includeAnswers,
      });
    } catch (err) {
      setActionError(err.message);
    } finally {
      setIsDownloading(false);
    }
  }

  function generate(event) {
    event.preventDefault();
    if (isGenerating) return;
    setSaveFeedback('');
    setActionError('');
    generateStudyTool(toolKey, {
      endpoint,
      promptBuilder,
      activity,
      activityKind,
      aiMode,
      parseResult,
    });
  }

  const noBooks = !isLoadingBooks && !booksError && documents.length === 0;

  return (
    <div className="page">
      <header className="page-header">
        <p className="eyebrow">Study tools</p>
        <div className="page-header-row">
          <div>
            <h1>{title}</h1>
            <p>{description}</p>
          </div>
          {showFullResult && (
            <button
              className="button button-secondary"
              type="button"
              onClick={() => setToolField(toolKey, 'viewMode', 'form')}
            >
              ← Back to generator
            </button>
          )}
        </div>
      </header>

      {extraBanner}

      {showFullResult ? (
        <section className="panel result-panel-full" aria-live="polite">
          <div className="result-header">
            <div>
              <h2>{resultTitle}</h2>
              {generatedFrom && (
                <p className="result-meta">
                  From <strong>{generatedFrom}</strong>
                  {topic ? ` · Topic: ${topic}` : ''}
                  {updatedAt
                    ? ` · ${new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'short' }).format(new Date(updatedAt))}`
                    : ''}
                </p>
              )}
              {sourceNote && <p className="status-message" role="status">{sourceNote}</p>}
              {saveFeedback && (
                <p className="status-message" role="status">
                  {saveFeedback} <Link to="/saved-materials">View Saved Materials →</Link>
                </p>
              )}
              {actionError && <p className="error-message" role="alert">{actionError}</p>}
            </div>
            <div className="result-actions">
              <button
                className="button refresh-button"
                type="button"
                disabled={isSaving}
                onClick={handleSave}
              >
                {isSaving ? 'Saving…' : 'Save'}
              </button>
              {(toolKey === 'quiz' || toolKey === 'exam') ? (
                <>
                  <button
                    className="button button-secondary refresh-button"
                    type="button"
                    disabled={isDownloading}
                    onClick={() => handleDownload(false)}
                  >
                    {isDownloading ? 'Exporting…' : 'Download PDF (Questions)'}
                  </button>
                  <button
                    className="button button-secondary refresh-button"
                    type="button"
                    disabled={isDownloading}
                    onClick={() => handleDownload(true)}
                  >
                    {isDownloading ? 'Exporting…' : 'Download PDF (With answers)'}
                  </button>
                </>
              ) : (
                <button
                  className="button button-secondary refresh-button"
                  type="button"
                  disabled={isDownloading}
                  onClick={() => handleDownload(true)}
                >
                  {isDownloading ? 'Exporting…' : 'Download PDF'}
                </button>
              )}
              <button
                className="button button-secondary refresh-button"
                type="button"
                onClick={() => setToolField(toolKey, 'viewMode', 'form')}
              >
                ← Back
              </button>
              <button
                className="button button-secondary refresh-button"
                type="button"
                onClick={() => {
                  setSaveFeedback('');
                  setActionError('');
                  clearToolResult(toolKey);
                }}
              >
                Clear
              </button>
            </div>
          </div>
          <div className="result-body-full">
            {renderResult ? renderResult(result) : <pre className="generated-content">{result}</pre>}
          </div>
        </section>
      ) : (
        <div className="tool-layout-single">
          <form className="tool-panel" onSubmit={generate}>
            <div className="result-header">
              <div>
                <h2 className="panel-title">Choose your study material</h2>
                <p className="panel-copy">Select a PDF from My Books. Text-based PDFs work best.</p>
              </div>
              {result && !isGenerating && (
                <button
                  className="button button-secondary refresh-button"
                  type="button"
                  onClick={() => setToolField(toolKey, 'viewMode', 'result')}
                >
                  View saved {toolKey === 'quiz' ? 'quiz' : toolKey === 'flashcards' ? 'deck' : toolKey === 'exam' ? 'exam pack' : 'summary'} →
                </button>
              )}
            </div>
            {isLoadingBooks ? (
              <p className="status-message" role="status">Loading your books…</p>
            ) : noBooks ? (
              <div className="empty-prompt">
                <span>
                  No books yet. <Link to="/my-books">Upload a PDF in My Books</Link> to get started.
                </span>
              </div>
            ) : (
              <div className="field">
                <label htmlFor={`${controlId}-book`}>Book</label>
                <select
                  id={`${controlId}-book`}
                  value={selectedFilename}
                  onChange={(event) => setToolField(toolKey, 'selectedFilename', event.target.value)}
                  required
                >
                  {documents.map((book) => (
                    <option value={book.filename} key={book.filename}>{book.filename}</option>
                  ))}
                </select>
              </div>
            )}
            {showTopicInput && (
              <div className="field">
                <label htmlFor={`${controlId}-topic`}>{topicLabel}</label>
                <input
                  id={`${controlId}-topic`}
                  type="text"
                  placeholder={topicPlaceholder}
                  value={topic}
                  onChange={(event) => setToolField(toolKey, 'topic', event.target.value)}
                />
                <small>Leave blank to cover key material across the book, or enter a topic/chapter.</small>
              </div>
            )}
            {extraControls && extraControls({ toolState, setToolField: (field, val) => setToolField(toolKey, field, val), controlId })}
            {countLabel && (
              <div className="field">
                <label htmlFor={`${controlId}-count`}>{countLabel}</label>
                <input
                  id={`${controlId}-count`}
                  type="number"
                  min="1"
                  max={countMaximum}
                  value={count}
                  onChange={(event) => setToolField(toolKey, 'count', Number(event.target.value))}
                  required
                />
              </div>
            )}
            {booksError && <p className="error-message" role="alert">{booksError}</p>}
            {error && <p className="error-message" role="alert">{error}</p>}
            {isGenerating && (
              <p className="status-message" role="status">
                Retrieving relevant pages from {selectedFilename} and generating locally with Ollama…
              </p>
            )}
            <div className="confirm-actions">
              <button
                className="button"
                type="submit"
                disabled={isLoadingBooks || noBooks || !selectedFilename || isGenerating}
              >
                {isGenerating
                  ? 'Working…'
                  : result
                    ? `Generate new ${toolKey === 'quiz' ? 'quiz' : toolKey === 'flashcards' ? 'deck' : toolKey === 'exam' ? 'exam pack' : 'summary'}`
                    : actionLabel}
              </button>
              {result && !isGenerating && (
                <button
                  className="button button-secondary"
                  type="button"
                  onClick={() => setToolField(toolKey, 'viewMode', 'result')}
                >
                  Open previous result →
                </button>
              )}
            </div>
          </form>
        </div>
      )}
    </div>
  );
}

export default StudyGenerator;
