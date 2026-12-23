import { useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { downloadMaterialPdf } from '../api/materials';
import {
  convertAudioBlobToWav,
  describeMicError,
  getSpeechCapabilities,
  synthesizeSpeech,
  transcribeAudio,
} from '../api/speech';
import { useStudy } from '../context/StudyContext';

const generalSuggestions = [
  'What are insects?',
  'Explain a difficult idea simply',
  'Help me study for a test',
];

const textbookSuggestions = [
  'What are the main ideas in this chapter?',
  'Summarize the key terms from this book',
  'Explain this topic with examples from the book',
];

function formatUniqueSources(sources) {
  if (!Array.isArray(sources) || !sources.length) return [];
  const byBook = new Map();
  for (const src of sources) {
    if (!src?.filename) continue;
    if (!byBook.has(src.filename)) byBook.set(src.filename, new Set());
    if (src.page) byBook.get(src.filename).add(src.page);
  }
  return Array.from(byBook.entries()).map(([filename, pagesSet]) => ({
    filename,
    pages: Array.from(pagesSet).sort((a, b) => a - b),
  }));
}

function AITutor() {
  const {
    documents,
    isLoadingBooks,
    tutor,
    profile,
    isSendingTutor,
    tutorError,
    setTutorField,
    sendTutorMessage,
    clearTutorChat,
    saveCurrentMaterial,
  } = useStudy();
  const { mode, selectedFilename, messages, draft } = tutor;
  const messagesEndRef = useRef(null);
  const [saveMessage, setSaveMessage] = useState('');
  const [actionError, setActionError] = useState('');
  const [isSaving, setIsSaving] = useState(false);
  const [isDownloading, setIsDownloading] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [isTranscribing, setIsTranscribing] = useState(false);
  const [voiceStatus, setVoiceStatus] = useState('');
  const [voiceError, setVoiceError] = useState('');
  const [speechCaps, setSpeechCaps] = useState(null);
  const [speakingIndex, setSpeakingIndex] = useState(null);
  const mediaRecorderRef = useRef(null);
  const streamRef = useRef(null);
  const chunksRef = useRef([]);
  const audioRef = useRef(null);

  useEffect(() => {
    getSpeechCapabilities()
      .then((caps) => setSpeechCaps(caps))
      .catch(() => {});
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
      }
      if (audioRef.current) {
        audioRef.current.pause();
      }
    };
  }, []);

  const langSupport = speechCaps?.languages?.[profile.language];
  const ttsSupportedForLang = !speechCaps || (speechCaps.ttsLanguages || []).includes(profile.language);

  async function toggleRecording() {
    setVoiceError('');
    setVoiceStatus('');

    if (isRecording) {
      try {
        mediaRecorderRef.current?.stop();
      } catch {
        setIsRecording(false);
      }
      return;
    }

    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
      setVoiceError('Microphone recording is not supported in this browser.');
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;
      chunksRef.current = [];
      const recorder = new MediaRecorder(stream);
      mediaRecorderRef.current = recorder;

      recorder.ondataavailable = (event) => {
        if (event.data && event.data.size > 0) {
          chunksRef.current.push(event.data);
        }
      };

      recorder.onstop = async () => {
        setIsRecording(false);
        stream.getTracks().forEach((track) => track.stop());
        streamRef.current = null;

        const recordedBlob = new Blob(chunksRef.current, { type: recorder.mimeType || 'audio/webm' });
        chunksRef.current = [];
        if (recordedBlob.size < 200) {
          setVoiceError('Recording was too short. Please try speaking again.');
          return;
        }

        setIsTranscribing(true);
        setVoiceStatus(`Transcribing offline (${profile.language})…`);
        try {
          const wavBlob = await convertAudioBlobToWav(recordedBlob);
          const result = await transcribeAudio(wavBlob, profile.language);
          if (result.text) {
            setTutorField('draft', draft ? `${draft.trim()} ${result.text}` : result.text);
            setVoiceStatus(result.warning || 'Speech converted to text. You can edit it before sending.');
          } else {
            setVoiceStatus('');
            setVoiceError(result.warning || 'No speech detected.');
          }
        } catch (err) {
          setVoiceStatus('');
          setVoiceError(err.message);
        } finally {
          setIsTranscribing(false);
        }
      };

      recorder.start();
      setIsRecording(true);
      setVoiceStatus(`Recording in ${profile.language}… Click Stop when done.`);
    } catch (err) {
      setVoiceError(describeMicError(err));
      setIsRecording(false);
    }
  }

  async function toggleSpeakMessage(index, text) {
    setVoiceError('');
    if (speakingIndex === index) {
      audioRef.current?.pause();
      setSpeakingIndex(null);
      return;
    }
    if (audioRef.current) {
      audioRef.current.pause();
    }
    setSpeakingIndex(index);
    try {
      const wavBlob = await synthesizeSpeech(text, profile.language);
      const url = URL.createObjectURL(wavBlob);
      const audio = new Audio(url);
      audioRef.current = audio;
      audio.onended = () => {
        URL.revokeObjectURL(url);
        setSpeakingIndex(null);
      };
      audio.onerror = () => {
        URL.revokeObjectURL(url);
        setSpeakingIndex(null);
      };
      await audio.play();
    } catch (err) {
      setSpeakingIndex(null);
      setVoiceError(err.message);
    }
  }

  async function handleSaveChat() {
    if (!messages.length || isSaving) return;
    setIsSaving(true);
    setSaveMessage('');
    setActionError('');
    try {
      const firstQuestion = messages.find((m) => m.role === 'user')?.content || 'AI Tutor Conversation';
      const title = firstQuestion.length > 60 ? `${firstQuestion.slice(0, 57)}...` : firstQuestion;
      await saveCurrentMaterial({
        kind: 'tutor',
        title,
        sourceBook: mode === 'textbook' ? (selectedFilename || 'Textbook Mode') : 'General Tutor',
        topic: mode === 'textbook' ? 'Textbook Q&A' : 'General Q&A',
        data: { mode, selectedFilename, messages },
      });
      setSaveMessage('Conversation saved to Saved Materials.');
    } catch (err) {
      setActionError(err.message);
    } finally {
      setIsSaving(false);
    }
  }

  async function handleDownloadChat() {
    if (!messages.length || isDownloading) return;
    setIsDownloading(true);
    setActionError('');
    try {
      const firstQuestion = messages.find((m) => m.role === 'user')?.content || 'AI Tutor Conversation';
      const title = firstQuestion.length > 60 ? `${firstQuestion.slice(0, 57)}...` : firstQuestion;
      await downloadMaterialPdf({
        kind: 'tutor',
        title,
        sourceBook: mode === 'textbook' ? (selectedFilename || 'Textbook Mode') : 'General Tutor',
        topic: mode === 'textbook' ? 'Textbook Q&A' : 'General Q&A',
        data: { mode, selectedFilename, messages },
        includeAnswers: true,
      });
    } catch (err) {
      setActionError(err.message);
    } finally {
      setIsDownloading(false);
    }
  }

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }, [messages, isSendingTutor]);

  function handleSend(event) {
    event.preventDefault();
    sendTutorMessage(draft);
  }

  const activeSuggestions = mode === 'textbook' ? textbookSuggestions : generalSuggestions;
  const selectedBook = documents.find((book) => book.filename === selectedFilename);

  return (
    <div className="page">
      <header className="page-header">
        <p className="eyebrow">Learn by asking · Class {profile.grade} · {profile.language}</p>
        <div className="page-header-row">
          <div>
            <h1>AI Tutor</h1>
            <p>
              Switch between General Tutor and Textbook Mode tailored for Class {profile.grade}.{' '}
              <Link to="/profile">Change profile</Link>
            </p>
          </div>
          {messages.length > 0 && (
            <div className="result-actions">
              <button
                className="button refresh-button"
                type="button"
                disabled={isSendingTutor || isSaving}
                onClick={handleSaveChat}
              >
                {isSaving ? 'Saving…' : 'Save'}
              </button>
              <button
                className="button button-secondary refresh-button"
                type="button"
                disabled={isSendingTutor || isDownloading}
                onClick={handleDownloadChat}
              >
                {isDownloading ? 'Exporting…' : 'Download PDF'}
              </button>
              <button
                className="button button-secondary refresh-button"
                type="button"
                disabled={isSendingTutor}
                onClick={() => {
                  setSaveMessage('');
                  setActionError('');
                  clearTutorChat();
                }}
              >
                Clear chat
              </button>
            </div>
          )}
        </div>
      </header>

      <section className="panel tutor-controls" aria-label="Tutor mode and textbook selection">
        <div className="mode-toggle" role="tablist" aria-label="AI Tutor mode">
          <button
            type="button"
            role="tab"
            aria-selected={mode === 'general'}
            className={`mode-tab ${mode === 'general' ? 'is-active' : ''}`}
            onClick={() => setTutorField('mode', 'general')}
          >
            General Tutor
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={mode === 'textbook'}
            className={`mode-tab ${mode === 'textbook' ? 'is-active' : ''}`}
            onClick={() => setTutorField('mode', 'textbook')}
          >
            Textbook Mode (RAG)
          </button>
        </div>

        {mode === 'textbook' ? (
          <div className="tutor-book-bar">
            {isLoadingBooks ? (
              <p className="status-message" role="status">Loading your textbooks…</p>
            ) : documents.length === 0 ? (
              <p className="panel-copy">
                No textbooks uploaded yet. <Link to="/my-books">Upload a PDF in My Books</Link> to use Textbook Mode.
              </p>
            ) : (
              <div className="field" style={{ marginBottom: 0 }}>
                <label htmlFor="tutor-book-select">Textbook</label>
                <select
                  id="tutor-book-select"
                  value={selectedFilename || documents[0]?.filename || ''}
                  onChange={(event) => setTutorField('selectedFilename', event.target.value)}
                >
                  {documents.map((book) => (
                    <option key={book.filename} value={book.filename}>
                      {book.filename} {book.indexed ? `(${book.pageCount} pages indexed)` : ''}
                    </option>
                  ))}
                  <option value="all">Search all uploaded textbooks</option>
                </select>
                {selectedBook?.indexStatus === 'error' && (
                  <small className="error-message">{selectedBook.indexError}</small>
                )}
              </div>
            )}
          </div>
        ) : (
          <p className="panel-copy" style={{ marginTop: '8px' }}>
            General mode answers school questions freely at Class {profile.grade} level without restricting to one book.
          </p>
        )}
      </section>

      <section className="chat-box" aria-label="AI Tutor chat">
        <div className="messages" role="log" aria-live="polite" aria-relevant="additions">
          {!messages.length && !isSendingTutor && (
            <div className="chat-welcome">
              <span className="feature-icon" aria-hidden="true">✦</span>
              <strong>
                {mode === 'textbook'
                  ? 'Ask a question from your selected textbook'
                  : 'What would you like to learn?'}
              </strong>
              <span>
                {mode === 'textbook'
                  ? 'Answers are grounded in your textbook with book and page references.'
                  : 'Pick a suggestion or write your own question below.'}
              </span>
            </div>
          )}
          {messages.map((entry, index) => {
            const groupedSources = formatUniqueSources(entry.sources);
            const isTextbookReply = entry.mode === 'textbook';
            return (
              <div className={`chat-message ${entry.role}`} key={`${entry.role}-${index}`}>
                <div className="chat-message-meta">
                  <strong>{entry.role === 'user' ? 'You' : 'Tutor'}</strong>
                  {entry.mode && (
                    <span className="mode-pill">
                      {isTextbookReply ? 'Textbook' : 'General'}
                    </span>
                  )}
                  {entry.role === 'assistant' && ttsSupportedForLang && (
                    <button
                      type="button"
                      className="listen-button"
                      onClick={() => toggleSpeakMessage(index, entry.content)}
                      aria-label={speakingIndex === index ? 'Stop reading aloud' : 'Listen to answer'}
                    >
                      {speakingIndex === index ? '■ Stop' : '🔊 Listen'}
                    </button>
                  )}
                </div>
                <div className="chat-message-body">{entry.content}</div>
                {entry.role === 'assistant' && groupedSources.length > 0 && (
                  <div className="source-refs" aria-label="Textbook references">
                    {groupedSources.map((src) => (
                      <span className="source-chip" key={src.filename}>
                        {src.filename} · {src.pages.length === 1 ? `Page ${src.pages[0]}` : `Pages ${src.pages.join(', ')}`}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            );
          })}
          {isSendingTutor && (
            <p className="chat-status" role="status">
              {mode === 'textbook'
                ? 'Searching your textbook and preparing an answer…'
                : 'Thinking through your question…'}
            </p>
          )}
          <div ref={messagesEndRef} />
        </div>
        {tutorError && <p className="error-message" role="alert">{tutorError}</p>}
        {actionError && <p className="error-message" role="alert">{actionError}</p>}
        {voiceError && <p className="error-message" role="alert">{voiceError}</p>}
        {voiceStatus && <p className="status-message" role="status">{voiceStatus}</p>}
        {!voiceStatus && langSupport?.note && (
          <p className="result-meta" style={{ marginTop: 0 }}>{langSupport.note}</p>
        )}
        {saveMessage && (
          <p className="status-message" role="status">
            {saveMessage} <Link to="/saved-materials">View Saved Materials →</Link>
          </p>
        )}
        {!messages.length && (
          <div className="prompt-suggestions" aria-label="Suggested questions">
            {activeSuggestions.map((suggestion) => (
              <button
                className="prompt-chip"
                key={suggestion}
                type="button"
                onClick={() => setTutorField('draft', suggestion)}
              >
                {suggestion}
              </button>
            ))}
          </div>
        )}
        <form className="chat-form" onSubmit={handleSend}>
          <input
            type="text"
            placeholder={mode === 'textbook' ? 'Ask a question from your textbook…' : 'Ask your tutor a question…'}
            className="chat-input"
            value={draft}
            onChange={(event) => setTutorField('draft', event.target.value)}
            disabled={isSendingTutor || isRecording || isTranscribing}
            aria-label="Ask the AI tutor"
          />
          <button
            type="button"
            className={`button button-secondary mic-button ${isRecording ? 'is-recording' : ''}`}
            disabled={isSendingTutor || isTranscribing || (speechCaps && !speechCaps.sttAvailable)}
            onClick={toggleRecording}
            aria-pressed={isRecording}
            title={`Voice input (${profile.language})`}
          >
            {isRecording ? '■ Stop' : isTranscribing ? '…' : '🎤 Speak'}
          </button>
          <button
            className="button"
            type="submit"
            disabled={isSendingTutor || isRecording || isTranscribing || !draft.trim() || (mode === 'textbook' && documents.length === 0)}
          >
            {isSendingTutor ? 'Sending…' : 'Send'}
          </button>
        </form>
        <p className="privacy-note">All retrieval and AI answers run locally offline on this computer.</p>
      </section>
    </div>
  );
}

export default AITutor;
