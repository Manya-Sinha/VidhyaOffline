import { useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { getBookSections } from '../api/documents';
import { downloadMaterialPdf } from '../api/materials';
import MindMapView from '../components/MindMapView';
import { useStudy } from '../context/StudyContext';

function MindMaps() {
  const {
    documents,
    isLoadingBooks,
    booksError,
    profile,
    tools,
    generatingTools,
    setToolField,
    clearToolResult,
    generateStudyTool,
    saveCurrentMaterial,
    updateMindMapNodeDetail,
  } = useStudy();

  const toolState = tools.mindmap;
  const isGenerating = generatingTools.mindmap;
  const {
    selectedFilename,
    topic = '',
    viewMode = 'form',
    result,
    sourceNote,
    generatedFrom,
    error,
    updatedAt,
  } = toolState;

  const [sections, setSections] = useState([]);
  const [saveFeedback, setSaveFeedback] = useState('');
  const [actionError, setActionError] = useState('');
  const [isSaving, setIsSaving] = useState(false);
  const [isExportingPdf, setIsExportingPdf] = useState(false);
  const [isExportingPng, setIsExportingPng] = useState(false);
  const pngExportRef = useRef(null);

  const effectiveBook = selectedFilename && selectedFilename !== '__none__' ? selectedFilename : '';
  const showFullResult = Boolean(result) && viewMode === 'result' && !isGenerating;

  useEffect(() => {
    let active = true;
    if (!effectiveBook) {
      setSections([]);
      return undefined;
    }
    getBookSections(effectiveBook)
      .then((list) => {
        if (active) setSections(list);
      })
      .catch(() => {
        if (active) setSections([]);
      });
    return () => {
      active = false;
    };
  }, [effectiveBook]);

  function buildTitle() {
    if (result?.title) return result.title;
    if (topic?.trim()) return `Mind Map: ${topic.trim()}`;
    if (generatedFrom) return `Mind Map — ${generatedFrom.replace(/\.pdf$/i, '')}`;
    return 'Study Mind Map';
  }

  function handleGenerate(event) {
    event.preventDefault();
    if (isGenerating) return;
    setSaveFeedback('');
    setActionError('');
    generateStudyTool('mindmap', {
      endpoint: '/api/study/mindmap',
      activity: 'Mind map created',
      activityKind: 'study',
      allowEmptyFilename: true,
    });
  }

  async function handleSave() {
    if (!result || isSaving) return;
    setIsSaving(true);
    setActionError('');
    setSaveFeedback('');
    try {
      await saveCurrentMaterial({
        kind: 'mindmap',
        title: buildTitle(),
        sourceBook: generatedFrom || effectiveBook || '',
        topic: topic || result?.topic || '',
        data: result,
      });
      setSaveFeedback('Saved to Saved Materials.');
    } catch (err) {
      setActionError(err.message);
    } finally {
      setIsSaving(false);
    }
  }

  async function handleDownloadPdf() {
    if (!result || isExportingPdf) return;
    setIsExportingPdf(true);
    setActionError('');
    try {
      await downloadMaterialPdf({
        kind: 'mindmap',
        title: buildTitle(),
        sourceBook: generatedFrom || effectiveBook || '',
        topic: topic || result?.topic || '',
        data: result,
        includeAnswers: true,
      });
    } catch (err) {
      setActionError(err.message);
    } finally {
      setIsExportingPdf(false);
    }
  }

  async function handleDownloadPng() {
    if (!pngExportRef.current || isExportingPng) return;
    setIsExportingPng(true);
    setActionError('');
    try {
      await pngExportRef.current();
    } catch (err) {
      setActionError(err.message);
    } finally {
      setIsExportingPng(false);
    }
  }

  return (
    <div className="page">
      <header className="page-header">
        <p className="eyebrow">Visual concept maps · Class {profile.grade} · {profile.language}</p>
        <div className="page-header-row">
          <div>
            <h1>Mind Maps</h1>
            <p>Turn a chapter or topic into an interactive map. Expand branches, tap any node for an explanation, or export as PNG/PDF.</p>
          </div>
          {showFullResult && (
            <button
              className="button button-secondary"
              type="button"
              onClick={() => setToolField('mindmap', 'viewMode', 'form')}
            >
              ← Back to generator
            </button>
          )}
        </div>
      </header>

      {showFullResult ? (
        <section className="panel result-panel-full" aria-live="polite">
          <div className="result-header">
            <div>
              <h2>{result.title || 'Interactive mind map'}</h2>
              <p className="result-meta">
                {generatedFrom ? <>From <strong>{generatedFrom}</strong></> : <>Custom topic</>}
                {topic ? ` · Topic: ${topic}` : ''}
                {updatedAt
                  ? ` · ${new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'short' }).format(new Date(updatedAt))}`
                  : ''}
              </p>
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
              <button
                className="button button-secondary refresh-button"
                type="button"
                disabled={isExportingPng}
                onClick={handleDownloadPng}
              >
                {isExportingPng ? 'Exporting PNG…' : 'Export PNG'}
              </button>
              <button
                className="button button-secondary refresh-button"
                type="button"
                disabled={isExportingPdf}
                onClick={handleDownloadPdf}
              >
                {isExportingPdf ? 'Exporting PDF…' : 'Download PDF'}
              </button>
              <button
                className="button button-secondary refresh-button"
                type="button"
                onClick={() => setToolField('mindmap', 'viewMode', 'form')}
              >
                ← Back
              </button>
              <button
                className="button button-secondary refresh-button"
                type="button"
                onClick={() => {
                  setSaveFeedback('');
                  setActionError('');
                  clearToolResult('mindmap');
                }}
              >
                New map
              </button>
            </div>
          </div>

          <div className="result-body-full">
            <MindMapView
              result={result}
              filename={generatedFrom || effectiveBook}
              profile={profile}
              onUpdateNodeDetail={updateMindMapNodeDetail}
              onRegisterPngExporter={(fn) => {
                pngExportRef.current = fn;
              }}
            />
          </div>
        </section>
      ) : (
        <div className="tool-layout-single">
          <form className="panel stack" onSubmit={handleGenerate}>
            <div className="field">
              <label htmlFor="mindmap-book-select">Choose a textbook (or build from any topic)</label>
              <select
                id="mindmap-book-select"
                value={selectedFilename}
                onChange={(e) => setToolField('mindmap', 'selectedFilename', e.target.value)}
                disabled={isLoadingBooks}
              >
                {documents.map((doc) => (
                  <option key={doc.filename} value={doc.filename}>
                    {doc.filename} ({doc.sizeLabel})
                  </option>
                ))}
                <option value="__none__">No textbook — generate from custom topic</option>
              </select>
              {!isLoadingBooks && !booksError && documents.length === 0 && (
                <small>
                  No PDFs uploaded yet — you can enter a topic below or{' '}
                  <Link to="/my-books">upload a textbook in My Books</Link>.
                </small>
              )}
              {booksError && <small className="error-message">{booksError}</small>}
            </div>

            <div className="field">
              <label htmlFor="mindmap-topic">
                Chapter or topic {effectiveBook ? '(optional — defaults to chapter overview)' : '(required)'}
              </label>
              <input
                id="mindmap-topic"
                type="text"
                value={topic}
                onChange={(e) => setToolField('mindmap', 'topic', e.target.value)}
                placeholder="e.g., Chapter 2: Acids & Bases, प्रकाश संश्लेषण, Fractions"
              />
              {sections.length > 0 && (
                <div className="mindmap-chip-row" aria-label="Quick sections from textbook">
                  {sections.slice(0, 5).map((sec, idx) => (
                    <button
                      key={`${sec.page}-${idx}`}
                      type="button"
                      className="topic-chip"
                      onClick={() => setToolField('mindmap', 'topic', sec.title || `Page ${sec.page}`)}
                    >
                      {sec.title || `Page ${sec.page}`} (p.{sec.page})
                    </button>
                  ))}
                </div>
              )}
            </div>

            {result && !isGenerating && (
              <div className="saved-banner">
                <span>A mind map is ready for <strong>{result.title || generatedFrom || topic}</strong>.</span>
                <button
                  className="button button-secondary refresh-button"
                  type="button"
                  onClick={() => setToolField('mindmap', 'viewMode', 'result')}
                >
                  View map
                </button>
              </div>
            )}

            <button className="button" type="submit" disabled={isGenerating}>
              {isGenerating ? 'Generating mind map…' : 'Create mind map'}
            </button>

            {isGenerating && (
              <p className="status-message" role="status">
                Organizing textbook concepts into an interactive mind map in {profile.language}…
              </p>
            )}
            {error && <p className="error-message" role="alert">{error}</p>}
          </form>
        </div>
      )}
    </div>
  );
}

export default MindMaps;
