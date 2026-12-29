import { useEffect, useState } from 'react';
import { deleteDocument, uploadDocument } from '../api/documents';
import { useStudy } from '../context/StudyContext';

function formatBytes(bytes) {
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatIndexStatus(book) {
  if (book.indexStatus === 'indexing') {
    const prog = book.indexProgress;
    if (prog?.totalPages > 0) {
      return ` · Indexing (${prog.currentPage}/${prog.totalPages} pages)…`;
    }
    return ` · ${prog?.message || 'Indexing in background…'}`;
  }
  if (book.indexed) {
    const ocrNote = book.ocrPages > 0 ? `, ${book.ocrPages} OCR` : '';
    return ` · Indexed (${book.pageCount} pages, ${book.chunkCount} chunks${ocrNote})`;
  }
  if (book.indexStatus === 'error') {
    return ` · Index error: ${book.indexError}`;
  }
  return ' · Ready to index';
}

function MyBooks() {
  const {
    documents: books,
    isLoadingBooks: isLoading,
    booksError,
    refreshBooks,
  } = useStudy();
  const [file, setFile] = useState(null);
  const [isUploading, setIsUploading] = useState(false);
  const [deletingFilename, setDeletingFilename] = useState('');
  const [message, setMessage] = useState('');
  const [error, setError] = useState('');
  const [inputKey, setInputKey] = useState(0);

  const hasIndexing = books.some((book) => book.indexStatus === 'indexing');

  useEffect(() => {
    if (!hasIndexing) return undefined;
    const timer = setInterval(() => {
      refreshBooks({ silent: true });
    }, 1500);
    return () => clearInterval(timer);
  }, [hasIndexing, refreshBooks]);

  function chooseFile(event) {
    const selected = event.target.files?.[0] || null;
    setMessage('');
    setError('');
    if (selected && !selected.name.toLowerCase().endsWith('.pdf')) {
      setFile(null);
      setError('Please choose a PDF file.');
      return;
    }
    setFile(selected);
  }

  async function handleUpload(event) {
    event.preventDefault();
    if (!file || isUploading) return;

    setIsUploading(true);
    setError('');
    setMessage('');
    try {
      const result = await uploadDocument(file);
      setMessage(result.message || `${result.filename} was added to My Books.`);
      setFile(null);
      setInputKey((key) => key + 1);
      await refreshBooks({ silent: true });
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setIsUploading(false);
    }
  }

  async function handleDelete(filename) {
    if (!window.confirm(`Delete "${filename}" from My Books?`)) return;
    setDeletingFilename(filename);
    setMessage('');
    setError('');
    try {
      await deleteDocument(filename);
      setMessage(`${filename} was deleted.`);
      await refreshBooks({ silent: true });
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setDeletingFilename('');
    }
  }

  const displayError = error || booksError;

  return (
    <div className="page">
      <header className="page-header">
        <p className="eyebrow">Your library</p>
        <h1>My Books</h1>
        <p>Keep your PDF textbooks here. Both selectable-text PDFs and scanned English, Hindi, and Kannada PDFs are indexed offline.</p>
      </header>

      <div className="tool-layout">
        <section className="tool-panel" aria-labelledby="upload-heading">
          <h2 className="panel-title" id="upload-heading">Add a textbook</h2>
          <p className="panel-copy">PDF files are saved to this computer and stay available offline.</p>
          <form onSubmit={handleUpload}>
            <label className="upload-zone">
              <input
                key={inputKey}
                type="file"
                accept="application/pdf,.pdf"
                onChange={chooseFile}
                aria-label="Choose a PDF textbook"
              />
              <span>
                <span className="upload-icon" aria-hidden="true">↑</span>
                <strong>{file ? file.name : 'Choose a PDF to upload'}</strong>
                <span>{file ? formatBytes(file.size) : 'Select a file from your device'}</span>
              </span>
            </label>
            {displayError && <p className="error-message" role="alert">{displayError}</p>}
            {message && <p className="status-message" role="status">{message}</p>}
            <button className="button upload-button" type="submit" disabled={!file || isUploading}>
              {isUploading ? 'Uploading & preparing…' : 'Add to My Books'}
            </button>
          </form>
        </section>

        <section className="tool-panel" aria-labelledby="books-heading">
          <div className="section-heading books-heading">
            <div>
              <h2 id="books-heading">Your library</h2>
              <p>{books.length} {books.length === 1 ? 'book' : 'books'}</p>
            </div>
            <button className="button button-secondary refresh-button" type="button" onClick={() => refreshBooks()}>
              Refresh
            </button>
          </div>
          {isLoading ? (
            <p className="status-message" role="status">Loading your library…</p>
          ) : books.length ? (
            <ul className="book-list">
              {books.map((book) => (
                <li className="book-item" key={book.filename}>
                  <span className="book-item-icon" aria-hidden="true">PDF</span>
                  <span className="book-item-main">
                    <strong title={book.filename}>{book.filename}</strong>
                    <span>
                      {formatBytes(book.size)}
                      {formatIndexStatus(book)}
                    </span>
                  </span>
                  <button
                    className="icon-button"
                    type="button"
                    aria-label={`Delete ${book.filename}`}
                    title="Delete book"
                    disabled={deletingFilename === book.filename}
                    onClick={() => handleDelete(book.filename)}
                  >
                    {deletingFilename === book.filename ? '…' : '×'}
                  </button>
                </li>
              ))}
            </ul>
          ) : (
            <div className="empty-prompt">Your library is empty. Add a PDF to start studying.</div>
          )}
        </section>
      </div>
    </div>
  );
}

export default MyBooks;
