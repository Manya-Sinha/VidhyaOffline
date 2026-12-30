import { useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { downloadMaterialPdf } from '../api/materials';
import {
  describeMicError,
  getSpeechCapabilities,
  pickRecorderMimeType,
  prepareAudioForTranscription,
  requestMicStream,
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

const defaultSpeechLanguages = [
  'English',
  'Hindi',
  'Hinglish',
  'Kannada',
  'Tamil',
  'Telugu',
  'Malayalam',
];

function formatUniqueSources(sources) {
  if (!Array.isArray(sources) || !sources.length) return [];
  const byBook = new Map();
  for (const src of sources) {
    if (!src?.filename) continue;
    if (!byBook.has(src.filename)) byBook.set(src.filename, []);
    const list = byBook.get(src.filename);
    const existing = list.find((item) => item.page === (src.page || 0));
    if (!existing) {
      list.push({
        page: src.page || 0,
        snippet: src.snippet || '',
        score: src.score,
      });
    }
  }
  return Array.from(byBook.entries()).map(([filename, entries]) => ({
    filename,
    entries: entries.sort((a, b) => a.page - b.page),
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
    stopTutorStream,
    clearTutorChat,
    saveCurrentMaterial,
  } = useStudy();
  const { mode, selectedFilename, messages, draft } = tutor;
  const messagesEndRef = useRef(null);
  const draftInputRef = useRef(null);
  const [saveMessage, setSaveMessage] = useState('');
  const [actionError, setActionError] = useState('');
  const [isSaving, setIsSaving] = useState(false);
  const [isDownloading, setIsDownloading] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [isFinalizingRecording, setIsFinalizingRecording] = useState(false);
  const [isTranscribing, setIsTranscribing] = useState(false);
  const [speechLanguage, setSpeechLanguage] = useState(profile.language || 'English');
  const [transcriptNeedsReview, setTranscriptNeedsReview] = useState(false);
  const [voiceEngineTag, setVoiceEngineTag] = useState('');
  const [voiceStatus, setVoiceStatus] = useState('');
  const [voiceError, setVoiceError] = useState('');
  const [speechCaps, setSpeechCaps] = useState(null);
  const [speakingIndex, setSpeakingIndex] = useState(null);
  const [expandedCitation, setExpandedCitation] = useState(null);
  const mediaRecorderRef = useRef(null);
  const streamRef = useRef(null);
  const chunksRef = useRef([]);
  const stopDelayTimerRef = useRef(null);
  const audioRef = useRef(null);
  const audioUrlRef = useRef('');
  const draftRef = useRef(draft);
  const speechLanguageRef = useRef(speechLanguage);

  useEffect(() => {
    draftRef.current = draft;
  }, [draft]);

  useEffect(() => {
    speechLanguageRef.current = speechLanguage;
  }, [speechLanguage]);

  useEffect(() => {
    if (audioRef.current) {
      audioRef.current.pause();
      setSpeakingIndex(null);
    }
    if (audioUrlRef.current) {
      URL.revokeObjectURL(audioUrlRef.current);
      audioUrlRef.current = '';
    }
  }, [profile.language]);

  useEffect(() => {
    if (profile.language) {
      setSpeechLanguage(profile.language);
    }
  }, [profile.language]);

  useEffect(() => {
    getSpeechCapabilities()
      .then((caps) => setSpeechCaps(caps))
      .catch(() => {});
    return () => {
      if (stopDelayTimerRef.current) {
        clearTimeout(stopDelayTimerRef.current);
      }
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
      }
      if (audioRef.current) {
        audioRef.current.pause();
      }
      if (audioUrlRef.current) {
        URL.revokeObjectURL(audioUrlRef.current);
      }
    };
  }, []);

  const speechOptions = speechCaps?.languages
    ? Object.keys(speechCaps.languages)
    : defaultSpeechLanguages;
  const langSupport = speechCaps?.languages?.[speechLanguage];
  const ttsSupportedForLang = Boolean(
    speechCaps && (speechCaps.ttsLanguages || []).includes(profile.language)
  );

  async function toggleRecording() {
    setVoiceError('');
    setVoiceStatus('');

    if (isRecording) {
      if (isFinalizingRecording) return;
      setIsFinalizingRecording(true);
      setVoiceStatus('Finishing last word…');
      stopDelayTimerRef.current = setTimeout(() => {
        try {
          if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
            mediaRecorderRef.current.stop();
          } else {
            setIsRecording(false);
            setIsFinalizingRecording(false);
          }
        } catch {
          setIsRecording(false);
          setIsFinalizingRecording(false);
        }
      }, 280);
      return;
    }

    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
      setVoiceError('Microphone recording is not supported in this browser.');
      return;
    }

    const activeSpeechLang = speechLanguageRef.current;

    try {
      const stream = await requestMicStream();
      streamRef.current = stream;
      chunksRef.current = [];
      const preferredMime = pickRecorderMimeType();
      const recorder = preferredMime
        ? new MediaRecorder(stream, { mimeType: preferredMime })
        : new MediaRecorder(stream);
      mediaRecorderRef.current = recorder;

      recorder.ondataavailable = (event) => {
        if (event.data && event.data.size > 0) {
          chunksRef.current.push(event.data);
        }
      };

      recorder.onstop = async () => {
        setIsRecording(false);
        setIsFinalizingRecording(false);
        stream.getTracks().forEach((track) => track.stop());
        streamRef.current = null;

        const recordedBlob = new Blob(chunksRef.current, { type: recorder.mimeType || 'audio/webm' });
        chunksRef.current = [];
        if (recordedBlob.size < 200) {
          setVoiceError('Recording was too short. Please try speaking again.');
          return;
        }

        setIsTranscribing(true);
        setVoiceStatus(`Transcribing offline (${activeSpeechLang})…`);
        try {
          const { wavBlob, audioStats } = await prepareAudioForTranscription(recordedBlob);
          if (audioStats.durationSec < 0.25) {
            setVoiceStatus('');
            setVoiceError('Recording was too short. Hold and speak a full phrase before stopping.');
            return;
          }

          const startedAt = performance.now();
          const result = await transcribeAudio(wavBlob, activeSpeechLang);
          const elapsedSec = ((performance.now() - startedAt) / 1000).toFixed(1);

          if (result.text) {
            const existingDraft = draftRef.current.trim();
            const mergedDraft = existingDraft ? `${existingDraft} ${result.text}` : result.text;
            setTutorField('draft', mergedDraft);
            setTranscriptNeedsReview(true);
            setVoiceEngineTag(
              result.engine ? `${result.engine} · ${elapsedSec}s` : `${elapsedSec}s`
            );
            setVoiceStatus(
              result.warning || 'Transcript ready. Review or edit your question below, then click Send.'
            );
            requestAnimationFrame(() => draftInputRef.current?.focus());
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

      recorder.start(250);
      setIsRecording(true);
      setVoiceEngineTag('');
      setVoiceStatus(`Listening in ${activeSpeechLang}… Speak clearly, then click Stop.`);
    } catch (err) {
      setVoiceError(describeMicError(err));
      setIsRecording(false);
      setIsFinalizingRecording(false);
    }
  }

  async function toggleSpeakMessage(index, text) {
    setVoiceError('');
    if (speakingIndex === index) {
      audioRef.current?.pause();
      if (audioUrlRef.current) {
        URL.revokeObjectURL(audioUrlRef.current);
        audioUrlRef.current = '';
      }
      setSpeakingIndex(null);
      return;
    }
    if (audioRef.current) {
      audioRef.current.pause();
    }
    if (audioUrlRef.current) {
      URL.revokeObjectURL(audioUrlRef.current);
      audioUrlRef.current = '';
    }
    setSpeakingIndex(index);
    try {
      const wavBlob = await synthesizeSpeech(text, profile.language);
      const url = URL.createObjectURL(wavBlob);
      audioUrlRef.current = url;
      const audio = new Audio(url);
      audioRef.current = audio;
      audio.onended = () => {
        if (audioUrlRef.current === url) {
          URL.revokeObjectURL(url);
          audioUrlRef.current = '';
        }
        setSpeakingIndex(null);
      };
      audio.onerror = () => {
        if (audioUrlRef.current === url) {
          URL.revokeObjectURL(url);
          audioUrlRef.current = '';
        }
        setSpeakingIndex(null);
      };
      await audio.play();
    } catch (err) {
      setSpeakingIndex(null);
      setVoiceError(err.message);
    }
  }

  function handleQuickFollowUp(index, entry, action) {
    if (isSendingTutor || isRecording || isTranscribing) return;
    let priorUserMsg = '';
    for (let i = index - 1; i >= 0; i -= 1) {
      if (messages[i]?.role === 'user' && messages[i]?.content) {
        priorUserMsg = messages[i].content;
        break;
      }
    }
    const replyExcerpt = (entry.content || '').replace(/\s+/g, ' ').trim().slice(0, 240);
    const label = action === 'simpler' ? 'Explain simpler' : 'Give an example';
    const promptMsg = action === 'simpler'
      ? `Please explain this more simply for me: ${priorUserMsg || replyExcerpt}`
      : `Please give a concrete example to help me understand: ${priorUserMsg || replyExcerpt}`;
    const retrievalQuery = [priorUserMsg, replyExcerpt.slice(0, 120)].filter(Boolean).join(' ').trim();
    const contextPair = [
      ...(priorUserMsg ? [{ role: 'user', content: priorUserMsg }] : []),
      ...(entry.content ? [{ role: 'assistant', content: entry.content }] : []),
    ];
    const targetMode = entry.mode === 'textbook' && documents.length > 0 ? 'textbook' : 'general';
    sendTutorMessage(promptMsg, {
      action,
      retrievalQuery,
      displayMessage: priorUserMsg ? `${label}: ${priorUserMsg.slice(0, 70)}` : label,
      mode: targetMode,
      filename: targetMode === 'textbook' ? (entry.filename || selectedFilename) : null,
      context: contextPair,
    });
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
    if (!draft.trim()) return;
    setTranscriptNeedsReview(false);
    setVoiceStatus('');
    setVoiceEngineTag('');
    sendTutorMessage(draft);
  }

  function handleDraftKeyDown(event) {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      if (!isSendingTutor && !isRecording && !isTranscribing && draft.trim() && !(mode === 'textbook' && documents.length === 0)) {
        handleSend(event);
      }
    }
  }

  const activeSuggestions = mode === 'textbook' ? textbookSuggestions : generalSuggestions;
  const selectedBook = documents.find((book) => book.filename === selectedFilename);

  return (
    <div className="page">
      <header className="page-header">
        <p className="eyebrow">
          Learn by asking · Class {profile.grade} · {profile.language}
          {profile.model ? ` · ${profile.model}` : ''}
        </p>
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
            const isThinking = entry.isStreaming && !entry.content;
            return (
              <div className={`chat-message ${entry.role}`} key={`${entry.role}-${index}`}>
                <div className="chat-message-meta">
                  <strong>{entry.role === 'user' ? 'You' : 'Tutor'}</strong>
                  {entry.mode && (
                    <span className="mode-pill">
                      {isTextbookReply ? 'Textbook' : 'General'}
                    </span>
                  )}
                  {entry.role === 'assistant' && !entry.isStreaming && entry.content && ttsSupportedForLang && (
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
                <div className="chat-message-body">
                  {isThinking
                    ? (isTextbookReply
                      ? 'Searching your textbook and starting reply…'
                      : 'Thinking…')
                    : entry.content}
                  {entry.isStreaming && entry.content && <span className="stream-cursor" aria-hidden="true">▍</span>}
                </div>
                {entry.role === 'assistant' && groupedSources.length > 0 && (
                  <div className="source-refs" aria-label="Textbook references">
                    {groupedSources.map((src) =>
                      src.entries.map((refItem) => {
                        const citeKey = `${index}:${src.filename}:${refItem.page}`;
                        const isOpen = expandedCitation === citeKey;
                        return (
                          <div className="source-chip-group" key={citeKey}>
                            <button
                              type="button"
                              className={`source-chip source-chip-button ${isOpen ? 'is-open' : ''}`}
                              aria-expanded={isOpen}
                              onClick={() => setExpandedCitation(isOpen ? null : citeKey)}
                              title="Click to inspect cited textbook excerpt"
                            >
                              {src.filename} · Page {refItem.page}
                            </button>
                            {isOpen && refItem.snippet && (
                              <div className="source-snippet-popover">
                                <strong>{src.filename} (Page {refItem.page}):</strong>
                                <p>{refItem.snippet}…</p>
                              </div>
                            )}
                          </div>
                        );
                      })
                    )}
                  </div>
                )}
                {entry.role === 'assistant' && !entry.isStreaming && entry.content && (
                  <div className="tutor-followup-actions" role="group" aria-label="Follow-up actions">
                    <button
                      type="button"
                      className="followup-chip"
                      disabled={isSendingTutor || isRecording || isTranscribing}
                      onClick={() => handleQuickFollowUp(index, entry, 'simpler')}
                    >
                      Explain simpler
                    </button>
                    <button
                      type="button"
                      className="followup-chip"
                      disabled={isSendingTutor || isRecording || isTranscribing}
                      onClick={() => handleQuickFollowUp(index, entry, 'example')}
                    >
                      Give an example
                    </button>
                  </div>
                )}
              </div>
            );
          })}
          <div ref={messagesEndRef} />
        </div>
        {tutorError && <p className="error-message" role="alert">{tutorError}</p>}
        {actionError && <p className="error-message" role="alert">{actionError}</p>}
        {voiceError && <p className="error-message" role="alert">{voiceError}</p>}
        {voiceStatus && <p className="status-message" role="status">{voiceStatus}</p>}
        {!voiceStatus && langSupport?.note && (
          <p className="result-meta" style={{ marginTop: 0 }}>{langSupport.note}</p>
        )}
        {speechCaps && !ttsSupportedForLang && (
          <p className="result-meta" style={{ marginTop: 0 }}>
            Text-only mode: no offline read-aloud voice pack is installed for {profile.language} (voice packs are optional).
          </p>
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
        {transcriptNeedsReview && draft.trim() && (
          <div className="transcript-review-bar" role="status">
            <span>
              <strong>Voice transcript ready</strong> — review or edit below before sending
              {voiceEngineTag ? ` (${voiceEngineTag})` : ''}.
            </span>
            <div className="transcript-review-actions">
              <button
                type="button"
                className="button button-secondary refresh-button"
                disabled={isRecording || isTranscribing}
                onClick={() => {
                  setTutorField('draft', '');
                  setTranscriptNeedsReview(false);
                  setVoiceStatus('');
                  setVoiceEngineTag('');
                  toggleRecording();
                }}
              >
                Re-record
              </button>
              <button
                type="button"
                className="button button-secondary refresh-button"
                disabled={isRecording || isTranscribing}
                onClick={() => {
                  setTutorField('draft', '');
                  setTranscriptNeedsReview(false);
                  setVoiceStatus('');
                  setVoiceEngineTag('');
                }}
              >
                Clear
              </button>
            </div>
          </div>
        )}
        <form className="chat-form" onSubmit={handleSend}>
          <textarea
            ref={draftInputRef}
            rows={transcriptNeedsReview ? 3 : 2}
            placeholder={mode === 'textbook' ? 'Ask a question from your textbook…' : 'Ask your tutor a question… (Enter to send, Shift+Enter for new line)'}
            className={`chat-input chat-textarea ${transcriptNeedsReview ? 'is-voice-review' : ''}`}
            value={draft}
            onChange={(event) => {
              setTutorField('draft', event.target.value);
              if (!event.target.value.trim()) {
                setTranscriptNeedsReview(false);
              }
            }}
            onKeyDown={handleDraftKeyDown}
            disabled={isSendingTutor || isRecording || isTranscribing}
            aria-label="Ask the AI tutor (editable before sending)"
          />
          <div className="chat-form-actions">
            <select
              className="speech-lang-select"
              value={speechLanguage}
              onChange={(event) => setSpeechLanguage(event.target.value)}
              disabled={isRecording || isTranscribing}
              aria-label="Voice input language"
              title="Voice input language"
            >
              {speechOptions.map((lang) => (
                <option key={lang} value={lang}>
                  Mic: {lang}
                </option>
              ))}
            </select>
            <button
              type="button"
              className={`button button-secondary mic-button ${isRecording ? 'is-recording' : ''}`}
              disabled={isSendingTutor || isTranscribing || isFinalizingRecording || (speechCaps && !speechCaps.sttAvailable)}
              onClick={toggleRecording}
              aria-pressed={isRecording}
              title={`Voice input (${speechLanguage})`}
            >
              {isFinalizingRecording
                ? 'Saving…'
                : isRecording
                  ? '■ Stop'
                  : isTranscribing
                    ? 'Transcribing…'
                    : '🎤 Speak'}
            </button>
            {isSendingTutor ? (
              <button
                className="button button-danger"
                type="button"
                onClick={stopTutorStream}
              >
                ■ Stop AI
              </button>
            ) : (
              <button
                className="button"
                type="submit"
                disabled={isRecording || isTranscribing || !draft.trim() || (mode === 'textbook' && documents.length === 0)}
              >
                Send
              </button>
            )}
          </div>
        </form>
        <p className="privacy-note">All retrieval and AI answers run locally offline on this computer.</p>
      </section>
    </div>
  );
}

export default AITutor;
