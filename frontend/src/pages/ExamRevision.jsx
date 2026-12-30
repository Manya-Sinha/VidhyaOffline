import { useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import StudyGenerator from '../components/StudyGenerator';
import { useStudy } from '../context/StudyContext';

function formatClock(totalSeconds) {
  const safe = Math.max(0, Math.floor(Number(totalSeconds) || 0));
  const mins = Math.floor(safe / 60);
  const secs = safe % 60;
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

function ExamRevisionWorkspace({ result }) {
  const navigate = useNavigate();
  const {
    tools,
    documents,
    examUi,
    updateExamUi,
    submitExamTest,
    retryExamTest,
    sendTutorMessage,
  } = useStudy();

  const keyPoints = Array.isArray(result.key_points) ? result.key_points : [];
  const likelyQuestions = Array.isArray(result.likely_questions) ? result.likely_questions : [];
  const timedTest = Array.isArray(result.timed_test) ? result.timed_test : [];
  const activeTab = examUi.activeTab || 'key_points';
  const sourceBook = tools.exam?.generatedFrom || tools.exam?.selectedFilename || '';

  // Countdown tick when the timed test clock is actively running.
  useEffect(() => {
    if (examUi.timerStatus !== 'running' || examUi.submitted) return undefined;
    const id = setInterval(() => {
      updateExamUi((prev) => {
        if (prev.timerStatus !== 'running' || prev.submitted) return prev;
        const nextSec = Math.max(0, (prev.remainingSeconds || 0) - 1);
        return { ...prev, remainingSeconds: nextSec };
      }, { sync: false });
    }, 1000);
    return () => clearInterval(id);
  }, [examUi.timerStatus, examUi.submitted, updateExamUi]);

  // Auto-submit once remainingSeconds reaches zero during a running exam.
  useEffect(() => {
    if (examUi.timerStatus === 'running' && !examUi.submitted && examUi.remainingSeconds <= 0) {
      submitExamTest({ timedOut: true });
    }
  }, [examUi.remainingSeconds, examUi.submitted, examUi.timerStatus, submitExamTest]);

  function openFollowUpInTutor(questionText, explanationText, action) {
    const useTextbook = Boolean(sourceBook && documents.some((d) => d.filename === sourceBook));
    const label = action === 'simpler' ? 'Explain simpler' : 'Give an example';
    sendTutorMessage(
      action === 'simpler'
        ? `Explain this exam topic more simply: ${questionText}`
        : `Give a concrete example for this exam topic: ${questionText}`,
      {
        action,
        retrievalQuery: questionText,
        displayMessage: `${label}: ${questionText.slice(0, 70)}`,
        mode: useTextbook ? 'textbook' : 'general',
        filename: useTextbook ? sourceBook : null,
        context: explanationText ? [{ role: 'assistant', content: explanationText }] : [],
      }
    );
    navigate('/ai-tutor');
  }

  function toggleRevealAnswer(idx) {
    updateExamUi((prev) => ({
      ...prev,
      revealedAnswers: {
        ...(prev.revealedAnswers || {}),
        [idx]: !prev.revealedAnswers?.[idx],
      },
    }));
  }

  const answeredCount = timedTest.reduce(
    (acc, _, idx) => acc + (examUi.answers?.[idx] !== undefined ? 1 : 0),
    0
  );
  const score = typeof examUi.score === 'number'
    ? examUi.score
    : timedTest.reduce((acc, q, idx) => acc + (examUi.answers?.[idx] === q.answer ? 1 : 0), 0);
  const pct = timedTest.length ? Math.round((score / timedTest.length) * 100) : 0;
  const isUrgentTime = examUi.timerStatus === 'running' && examUi.remainingSeconds <= 60;

  return (
    <div className="exam-workspace">
      <div className="exam-tablist" role="tablist" aria-label="Exam revision sections">
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'key_points'}
          className={`mode-tab ${activeTab === 'key_points' ? 'is-active' : ''}`}
          onClick={() => updateExamUi({ activeTab: 'key_points' })}
        >
          Key Points ({keyPoints.length})
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'likely_questions'}
          className={`mode-tab ${activeTab === 'likely_questions' ? 'is-active' : ''}`}
          onClick={() => updateExamUi({ activeTab: 'likely_questions' })}
        >
          Likely Questions ({likelyQuestions.length})
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'timed_test'}
          className={`mode-tab ${activeTab === 'timed_test' ? 'is-active' : ''}`}
          onClick={() => updateExamUi({ activeTab: 'timed_test' })}
        >
          Timed Test ({timedTest.length} MCQs)
        </button>
      </div>

      {activeTab === 'key_points' && (
        <section className="summary-section" aria-label="High-yield exam key points">
          {keyPoints.length === 0 ? (
            <p className="panel-copy">No key points generated for this revision pack.</p>
          ) : (
            <ul className="summary-list">
              {keyPoints.map((item, idx) => (
                <li key={idx}>
                  <div style={{ flex: 1 }}>
                    <span>{item.point}</span>
                    <div className="tutor-followup-actions">
                      <button
                        type="button"
                        className="followup-chip"
                        onClick={() => openFollowUpInTutor(item.point, item.point, 'simpler')}
                      >
                        Explain simpler
                      </button>
                      <button
                        type="button"
                        className="followup-chip"
                        onClick={() => openFollowUpInTutor(item.point, item.point, 'example')}
                      >
                        Give an example
                      </button>
                    </div>
                  </div>
                  {item.page > 0 && <span className="summary-page-badge">Page {item.page}</span>}
                </li>
              ))}
            </ul>
          )}
        </section>
      )}

      {activeTab === 'likely_questions' && (
        <section className="summary-topics" aria-label="Likely exam questions">
          {likelyQuestions.length === 0 ? (
            <p className="panel-copy">No likely exam questions generated for this revision pack.</p>
          ) : (
            likelyQuestions.map((q, idx) => {
              const isRevealed = Boolean(examUi.revealedAnswers?.[idx]);
              return (
                <article className="exam-question-card" key={idx}>
                  <div className="summary-topic-head">
                    <strong>Q{idx + 1}. {q.question}</strong>
                    <div className="flashcard-status-row">
                      <span className="srs-pill srs-pill-new">{q.marks} Marks · {q.question_type}</span>
                      {q.page > 0 && <span className="summary-page-badge">Page {q.page}</span>}
                    </div>
                  </div>
                  <div className="confirm-actions">
                    <button
                      type="button"
                      className="button button-secondary refresh-button"
                      aria-expanded={isRevealed}
                      onClick={() => toggleRevealAnswer(idx)}
                    >
                      {isRevealed ? 'Hide model answer' : 'Show model answer'}
                    </button>
                    <button
                      type="button"
                      className="followup-chip"
                      onClick={() => openFollowUpInTutor(q.question, q.model_answer, 'simpler')}
                    >
                      Explain simpler
                    </button>
                    <button
                      type="button"
                      className="followup-chip"
                      onClick={() => openFollowUpInTutor(q.question, q.model_answer, 'example')}
                    >
                      Give an example
                    </button>
                  </div>
                  {isRevealed && (
                    <div className="quiz-explanation">
                      <strong>Model Answer:</strong>
                      <p style={{ margin: '4px 0 0' }}>{q.model_answer}</p>
                    </div>
                  )}
                </article>
              );
            })
          )}
        </section>
      )}

      {activeTab === 'timed_test' && (
        <section className="exam-timed-section" aria-label="Timed practice test">
          <div className="exam-timer-bar">
            <div className="exam-timer-status">
              <span
                className={`exam-clock ${isUrgentTime ? 'is-urgent' : ''}`}
                role="timer"
                aria-label={`Time remaining ${formatClock(examUi.remainingSeconds)}`}
              >
                ⏱ {formatClock(examUi.remainingSeconds)}
              </span>
              <span className="result-meta" style={{ margin: 0 }}>
                Answered {answeredCount}/{timedTest.length}
                {examUi.timerStatus === 'idle' && ' · Click Start Timed Test when ready'}
                {examUi.timerStatus === 'paused' && ' · Timer paused'}
                {examUi.submitted && (examUi.timedOut ? ' · Time expired (auto-submitted)' : ' · Submitted')}
              </span>
            </div>

            <div className="confirm-actions">
              {!examUi.submitted && examUi.timerStatus === 'idle' && (
                <button
                  type="button"
                  className="button"
                  onClick={() => updateExamUi({ timerStatus: 'running', error: '' })}
                >
                  Start Timed Test
                </button>
              )}
              {!examUi.submitted && examUi.timerStatus === 'running' && (
                <button
                  type="button"
                  className="button button-secondary refresh-button"
                  onClick={() => updateExamUi({ timerStatus: 'paused' })}
                >
                  Pause timer
                </button>
              )}
              {!examUi.submitted && examUi.timerStatus === 'paused' && (
                <button
                  type="button"
                  className="button refresh-button"
                  onClick={() => updateExamUi({ timerStatus: 'running' })}
                >
                  Resume timer
                </button>
              )}
              {!examUi.submitted && (
                <button
                  type="button"
                  className="button"
                  onClick={() => submitExamTest({ timedOut: false })}
                >
                  Submit Test
                </button>
              )}
              {examUi.submitted && (
                <button
                  type="button"
                  className="button button-secondary"
                  onClick={retryExamTest}
                >
                  Retake Timed Test
                </button>
              )}
            </div>
          </div>

          {examUi.submitted && (
            <div className="score-banner" role="status" style={{ marginBottom: '12px' }}>
              Exam Score: {score} out of {timedTest.length} ({pct}%) — saved to Progress &amp; Weak Topics
            </div>
          )}

          {timedTest.map((q, qIdx) => (
            <fieldset className="quiz-question" key={`${q.question}-${qIdx}`}>
              <legend>{qIdx + 1}. {q.question}</legend>
              <div className="quiz-options">
                {q.options.map((opt, optIdx) => {
                  const isSelected = examUi.answers?.[qIdx] === optIdx;
                  const isCorrect = examUi.submitted && optIdx === q.answer;
                  const isWrong = examUi.submitted && isSelected && optIdx !== q.answer;
                  return (
                    <label
                      key={optIdx}
                      className={`quiz-option ${isCorrect ? 'is-correct' : ''} ${isWrong ? 'is-incorrect' : ''}`}
                    >
                      <input
                        type="radio"
                        name={`exam-q-${qIdx}`}
                        value={optIdx}
                        checked={isSelected}
                        disabled={examUi.submitted}
                        onChange={() => {
                          updateExamUi((prev) => ({
                            ...prev,
                            timerStatus: prev.timerStatus === 'idle' ? 'running' : prev.timerStatus,
                            answers: { ...(prev.answers || {}), [qIdx]: optIdx },
                            error: '',
                          }));
                        }}
                      />
                      <span>{opt}</span>
                      {isCorrect && <strong>✓ Correct answer</strong>}
                      {isWrong && <strong className="wrong-tag">✗ Your answer</strong>}
                    </label>
                  );
                })}
              </div>
              {examUi.submitted && (
                <div className="quiz-explanation">
                  {q.explanation && <p style={{ margin: 0 }}>{q.explanation}</p>}
                  {q.source_reference && (
                    <p style={{ margin: '4px 0 0' }}><strong>Source:</strong> {q.source_reference}</p>
                  )}
                  <div className="tutor-followup-actions">
                    <button
                      type="button"
                      className="followup-chip"
                      onClick={() => openFollowUpInTutor(`${q.question} (${q.options?.[q.answer] || ''})`, q.explanation, 'simpler')}
                    >
                      Explain simpler
                    </button>
                    <button
                      type="button"
                      className="followup-chip"
                      onClick={() => openFollowUpInTutor(`${q.question} (${q.options?.[q.answer] || ''})`, q.explanation, 'example')}
                    >
                      Give an example
                    </button>
                  </div>
                </div>
              )}
            </fieldset>
          ))}
          {examUi.error && <p className="error-message" role="alert">{examUi.error}</p>}
        </section>
      )}
    </div>
  );
}

function ExamRevision() {
  return (
    <StudyGenerator
      toolKey="exam"
      title="Exam Revision Mode"
      description="Prepare for tests with key points, likely short and long exam questions with model answers, and a timed MCQ practice test."
      actionLabel="Build Exam Revision Pack"
      activity="Exam revision pack created"
      activityKind="study"
      endpoint="/api/study/exam-revision"
      resultTitle="Exam Revision Pack"
      countLabel="Number of timed-test MCQs"
      countMaximum={10}
      topicLabel="Chapter, unit, or exam topic (optional)"
      topicPlaceholder="e.g., Chapter 3, Refraction of Light, Indian Constitution"
      extraControls={({ toolState, setToolField, controlId }) => (
        <div className="field">
          <label htmlFor={`${controlId}-duration`}>Timed test duration (minutes)</label>
          <input
            id={`${controlId}-duration`}
            type="number"
            min="2"
            max="45"
            value={toolState.durationMinutes || 10}
            onChange={(event) => setToolField('durationMinutes', Number(event.target.value))}
            required
          />
          <small>The test auto-submits when the countdown reaches 00:00 and updates your Progress dashboard.</small>
        </div>
      )}
      renderResult={(result) => <ExamRevisionWorkspace result={result} />}
    />
  );
}

export default ExamRevision;
