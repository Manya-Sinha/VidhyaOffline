import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { getActivity } from '../api/preferences';
import { getLearningProgress } from '../api/progress';
import { useStudy } from '../context/StudyContext';

const studyTools = [
  { title: 'AI Tutor', description: 'Ask a question and learn step by step.', path: '/ai-tutor', icon: '✦' },
  { title: 'My Books', description: 'Upload and organize your PDF textbooks.', path: '/my-books', icon: '▤' },
  { title: 'Summarizer', description: 'Turn a textbook into clear key points.', path: '/summarizer', icon: '≡' },
  { title: 'Quiz Generator', description: 'Practice with questions from your books.', path: '/quiz-generator', icon: '?' },
  { title: 'Flashcards', description: 'Review important ideas with quick cards.', path: '/flashcards', icon: '▣' },
  { title: 'Mind Maps', description: 'Explore interactive concept maps with explanations.', path: '/mind-maps', icon: '◈' },
  { title: 'Exam Revision', description: 'Key points, likely exam questions, and a timed test.', path: '/exam-revision', icon: '⏱' },
  { title: 'Progress', description: 'Track quiz scores and revise weak topics.', path: '/progress', icon: '↗' },
  { title: 'Preferences', description: 'Choose your AI response language and theme.', path: '/settings', icon: '⚙' },
];

function Dashboard() {
  const { documents, isLoadingBooks, booksError: error, profile, srsStats, quizAttempts } = useStudy();
  const bookCount = isLoadingBooks ? null : documents.length;
  const activity = getActivity();
  const questionCount = activity.filter((item) => item.kind === 'question').length;
  const quizCount = Math.max(quizAttempts.length, activity.filter((item) => item.kind === 'quiz').length);
  const [weakTopics, setWeakTopics] = useState([]);

  useEffect(() => {
    let active = true;
    getLearningProgress()
      .then((res) => {
        if (active && Array.isArray(res?.weakTopics)) {
          setWeakTopics(res.weakTopics.slice(0, 3));
        }
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, [quizAttempts.length]);

  return (
    <div className="page dashboard">
      <section className="welcome-panel">
        <p className="eyebrow">Class {profile.grade} · {profile.language}</p>
        <h1>Your learning space, ready when you are.</h1>
        <p>Keep your books close, ask questions, and turn what you learn into practice — even offline.</p>
        <div className="confirm-actions">
          <Link className="button" to="/ai-tutor">Start with the AI Tutor <span aria-hidden="true">→</span></Link>
          <Link className="button button-secondary" to="/profile">Edit Student Profile</Link>
        </div>
      </section>

      <section aria-labelledby="progress-heading">
        <div className="section-heading">
          <div>
            <h2 id="progress-heading">Your study snapshot</h2>
            <p>Activity saved on this device.</p>
          </div>
        </div>
        <div className="stats-grid">
          <div className="stat-card">
            <span className="stat-label">Books uploaded</span>
            <strong>{bookCount === null ? '—' : bookCount}</strong>
          </div>
          <div className="stat-card">
            <span className="stat-label">AI questions</span>
            <strong>{questionCount}</strong>
          </div>
          <div className="stat-card">
            <span className="stat-label">Quizzes generated</span>
            <strong>{quizCount}</strong>
          </div>
          <div className="stat-card">
            <span className="stat-label">Cards due for review</span>
            <strong>
              {srsStats?.totalCards > 0 ? (
                <Link className="stat-link" to="/flashcards?mode=review">{srsStats.dueCount}</Link>
              ) : 0}
            </strong>
          </div>
          <div className="stat-card">
            <span className="stat-label">Recent study actions</span>
            <strong>{activity.length}</strong>
          </div>
        </div>
        {error && <p className="error-message" role="status">{error}</p>}
      </section>

      {weakTopics.length > 0 && (
        <section className="panel" aria-labelledby="dash-weak-heading">
          <div className="section-heading">
            <div>
              <h2 className="panel-title" id="dash-weak-heading">Topics to revise</h2>
              <p className="panel-copy">Based on your saved quiz attempts.</p>
            </div>
            <Link className="button button-secondary refresh-button" to="/progress">View Progress Dashboard →</Link>
          </div>
          <ul className="activity-list">
            {weakTopics.map((topic) => (
              <li key={topic.key}>
                <span className="activity-dot" aria-hidden="true" />
                <span>
                  <strong>{topic.topic}</strong> ({topic.filename}) · {topic.correct}/{topic.total} correct
                </span>
                <span className="srs-pill srs-pill-learning">{topic.accuracy}% accuracy</span>
              </li>
            ))}
          </ul>
        </section>
      )}

      <section aria-labelledby="tools-heading">
        <div className="section-heading">
          <div>
            <h2 id="tools-heading">Pick up where you need help</h2>
            <p>Choose a tool to start your next study session.</p>
          </div>
        </div>
        <div className="feature-grid">
          {studyTools.map((tool) => (
            <Link className="feature-card" to={tool.path} key={tool.path}>
              <span className="feature-icon" aria-hidden="true">{tool.icon}</span>
              <h3>{tool.title}</h3>
              <p>{tool.description}</p>
              <span className="feature-open">Open tool <span aria-hidden="true">→</span></span>
            </Link>
          ))}
        </div>
      </section>

      <section className="panel recent-panel" aria-labelledby="recent-heading">
        <h2 className="panel-title" id="recent-heading">Recent activity</h2>
        {activity.length ? (
          <ul className="activity-list">
            {activity.slice(0, 5).map((item, index) => (
              <li key={`${item.createdAt}-${index}`}>
                <span className="activity-dot" aria-hidden="true" />
                <span>{item.label}</span>
                <time dateTime={item.createdAt}>
                  {new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'short' })
                    .format(new Date(item.createdAt))}
                </time>
              </li>
            ))}
          </ul>
        ) : (
          <p className="panel-copy">Your study activity will show here after your first session.</p>
        )}
      </section>
    </div>
  );
}

export default Dashboard;
