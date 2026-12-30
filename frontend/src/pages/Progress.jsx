import { useCallback, useEffect, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { getLearningProgress } from '../api/progress';
import { useStudy } from '../context/StudyContext';

function Progress() {
  const navigate = useNavigate();
  const { setToolField, setTutorField, profile } = useStudy();
  const [progress, setProgress] = useState(null);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState('');

  const loadProgress = useCallback(async () => {
    setIsLoading(true);
    setError('');
    try {
      const data = await getLearningProgress();
      setProgress(data);
    } catch (err) {
      setError(err.message || 'Could not load learning progress.');
    } finally {
      setIsLoading(false);
    }
  }, []);

  useEffect(() => {
    loadProgress();
  }, [loadProgress]);

  function practiceTopicInQuiz(filename, topic) {
    if (filename) setToolField('quiz', 'selectedFilename', filename);
    setToolField('quiz', 'topic', topic || '');
    setToolField('quiz', 'viewMode', 'form');
    navigate('/quiz-generator');
  }

  function reviewTopicWithTutor(topicRow) {
    if (topicRow.filename) {
      setTutorField('mode', 'textbook');
      setTutorField('selectedFilename', topicRow.filename);
    }
    const missedQ = topicRow.missedExamples?.[0]?.question;
    const promptText = missedQ
      ? `Help me understand "${topicRow.topic}" (${topicRow.filename}). I missed this question: ${missedQ}`
      : `Explain the key concepts of "${topicRow.topic}" simply so I can improve my quiz score.`;
    setTutorField('draft', promptText);
    navigate('/ai-tutor');
  }

  const quizSummary = progress?.quizSummary || {
    attemptCount: 0,
    totalQuestions: 0,
    totalCorrect: 0,
    averageScorePct: 0,
    bestScorePct: 0,
    recentTrend: [],
  };
  const weakTopics = progress?.weakTopics || [];
  const strongTopics = progress?.strongTopics || [];
  const bookMastery = progress?.bookMastery || [];
  const flashStats = progress?.flashcardStats || {
    totalCards: 0,
    dueCount: 0,
    masteredCount: 0,
  };

  return (
    <div className="page progress-page">
      <header className="page-header">
        <p className="eyebrow">Class {profile.grade} · Study Analytics</p>
        <div className="page-header-row">
          <div>
            <h1>Progress &amp; Weak Topics</h1>
            <p>Track quiz accuracy over time, spot topics that need revision, and jump straight into focused practice.</p>
          </div>
          <button type="button" className="button button-secondary" onClick={loadProgress} disabled={isLoading}>
            {isLoading ? 'Refreshing…' : 'Refresh stats'}
          </button>
        </div>
      </header>

      {error && <p className="error-message" role="alert">{error}</p>}

      {isLoading && !progress ? (
        <section className="panel">
          <p className="status-message" role="status">Analyzing your quiz attempts and flashcard reviews…</p>
        </section>
      ) : (
        <>
          <section className="stats-grid" aria-label="Overall progress metrics">
            <div className="stat-card">
              <span className="stat-label">Quizzes completed</span>
              <strong>{quizSummary.attemptCount}</strong>
            </div>
            <div className="stat-card">
              <span className="stat-label">Average quiz score</span>
              <strong>{quizSummary.attemptCount > 0 ? `${quizSummary.averageScorePct}%` : '—'}</strong>
            </div>
            <div className="stat-card">
              <span className="stat-label">Weak topics</span>
              <strong>{weakTopics.length}</strong>
            </div>
            <div className="stat-card">
              <span className="stat-label">Flashcards mastered</span>
              <strong>{flashStats.masteredCount}/{flashStats.totalCards}</strong>
            </div>
          </section>

          {quizSummary.recentTrend.length > 0 && (
            <section className="panel" aria-labelledby="trend-heading">
              <div className="section-heading">
                <div>
                  <h2 className="panel-title" id="trend-heading">Recent Quiz Accuracy</h2>
                  <p className="panel-copy">Best score: {quizSummary.bestScorePct}% · Total answered: {quizSummary.totalQuestions}</p>
                </div>
                <Link className="button button-secondary refresh-button" to="/quiz-generator">Take another quiz</Link>
              </div>
              <div className="trend-chart" role="img" aria-label="Bar chart of recent quiz scores">
                {quizSummary.recentTrend.map((item) => (
                  <div className="trend-bar-col" key={item.quizId || `${item.createdAt}-${item.index}`}>
                    <span className="trend-pct">{item.pct}%</span>
                    <div className="trend-track">
                      <div
                        className={`trend-fill ${item.pct >= 80 ? 'is-strong' : item.pct >= 60 ? 'is-mid' : 'is-weak'}`}
                        style={{ height: `${Math.max(8, item.pct)}%` }}
                        title={`${item.filename}${item.topic ? ` (${item.topic})` : ''}: ${item.score}/${item.total} (${item.pct}%)`}
                      />
                    </div>
                    <span className="trend-label" title={item.label}>{item.label}</span>
                  </div>
                ))}
              </div>
            </section>
          )}

          <section className="panel" aria-labelledby="weak-topics-heading">
            <div className="section-heading">
              <div>
                <h2 className="panel-title" id="weak-topics-heading">Weak Topics to Focus On</h2>
                <p className="panel-copy">Topics scoring below 80% across your saved quiz attempts.</p>
              </div>
            </div>

            {weakTopics.length === 0 ? (
              <div className="empty-prompt">
                {quizSummary.attemptCount === 0 ? (
                  <span>
                    Complete your first practice quiz in <Link to="/quiz-generator">Quiz Generator</Link> to identify weak topics automatically.
                  </span>
                ) : (
                  <span>
                    Great work — you have no topics below 80% accuracy right now! Keep challenging yourself with new chapters.
                  </span>
                )}
              </div>
            ) : (
              <div className="weak-topics-grid">
                {weakTopics.map((topic) => (
                  <article className="weak-topic-card" key={topic.key}>
                    <div className="weak-topic-head">
                      <div>
                        <h3>{topic.topic}</h3>
                        <p className="result-meta">
                          {topic.filename} · {topic.correct}/{topic.total} correct ({topic.accuracy}%) · {topic.attempts} attempt{topic.attempts === 1 ? '' : 's'}
                        </p>
                      </div>
                      <span className="srs-pill srs-pill-learning">{topic.accuracy}% accuracy</span>
                    </div>

                    <div className="accuracy-bar" aria-hidden="true">
                      <div className="accuracy-bar-fill is-weak" style={{ width: `${Math.max(6, topic.accuracy)}%` }} />
                    </div>

                    {topic.missedExamples?.length > 0 && (
                      <ul className="missed-sample-list">
                        {topic.missedExamples.map((m, idx) => (
                          <li key={idx}>
                            <strong>Missed:</strong> {m.question}
                            {m.correctAnswer && <span> · Answer: <em>{m.correctAnswer}</em></span>}
                            {m.sourceReference && <span className="summary-page-badge">{m.sourceReference}</span>}
                          </li>
                        ))}
                      </ul>
                    )}

                    <div className="confirm-actions">
                      <button
                        type="button"
                        className="button"
                        onClick={() => practiceTopicInQuiz(topic.filename, topic.topic)}
                      >
                        Practice Quiz on Topic
                      </button>
                      <button
                        type="button"
                        className="button button-secondary"
                        onClick={() => reviewTopicWithTutor(topic)}
                      >
                        Ask AI Tutor to Explain
                      </button>
                    </div>
                  </article>
                ))}
              </div>
            )}
          </section>

          <div className="dashboard-split">
            <section className="panel" aria-labelledby="strong-heading">
              <h2 className="panel-title" id="strong-heading">Strong Topics (&ge; 80%)</h2>
              {strongTopics.length === 0 ? (
                <p className="panel-copy">Score 80% or higher on a quiz topic to earn mastery here.</p>
              ) : (
                <ul className="activity-list">
                  {strongTopics.map((topic) => (
                    <li key={topic.key}>
                      <span className="activity-dot" aria-hidden="true" />
                      <span>
                        <strong>{topic.topic}</strong> ({topic.filename})
                      </span>
                      <span className="srs-pill srs-pill-mastered">{topic.accuracy}% ({topic.correct}/{topic.total})</span>
                    </li>
                  ))}
                </ul>
              )}
            </section>

            <section className="panel" aria-labelledby="books-mastery-heading">
              <h2 className="panel-title" id="books-mastery-heading">Progress by Textbook</h2>
              {bookMastery.length === 0 ? (
                <p className="panel-copy">Upload a book and practice quizzes or flashcards to track per-book mastery.</p>
              ) : (
                <ul className="activity-list">
                  {bookMastery.map((b) => (
                    <li key={b.filename}>
                      <span className="activity-dot" aria-hidden="true" />
                      <span>
                        <strong>{b.filename}</strong>
                        {' · '}
                        {b.attempts} quiz{b.attempts === 1 ? '' : 'zes'}
                        {b.averageScorePct !== null ? ` (${b.averageScorePct}% avg)` : ''}
                      </span>
                      <span className="panel-copy" style={{ margin: 0 }}>
                        {b.flashcardsMastered}/{b.flashcardsTotal} cards mastered
                      </span>
                    </li>
                  ))}
                </ul>
              )}
            </section>
          </div>
        </>
      )}
    </div>
  );
}

export default Progress;
