import { useNavigate } from 'react-router-dom';
import StudyGenerator from '../components/StudyGenerator';
import { useStudy } from '../context/StudyContext';

function buildImprovementTopics(questions, answers) {
  const missed = [];
  questions.forEach((question, index) => {
    if (answers[index] !== question.answer) {
      missed.push({
        number: index + 1,
        question: question.question,
        correctOption: question.options?.[question.answer] || '',
        source: question.source_reference || '',
      });
    }
  });
  return missed;
}

function QuizResult({ questions }) {
  const navigate = useNavigate();
  const {
    tools,
    documents,
    quizUi,
    quizAttempts,
    selectQuizAnswer,
    submitQuiz,
    retryQuiz,
    openQuizAttempt,
    sendTutorMessage,
  } = useStudy();
  const sourceBook = tools.quiz?.generatedFrom || tools.quiz?.selectedFilename || '';

  function openQuestionInTutor(question, action) {
    const useTextbook = Boolean(sourceBook && documents.some((d) => d.filename === sourceBook));
    const label = action === 'simpler' ? 'Explain simpler' : 'Give an example';
    const correctAns = question.options?.[question.answer] || '';
    sendTutorMessage(
      action === 'simpler'
        ? `Please explain this quiz question and its answer simply: ${question.question} (Correct answer: ${correctAns})`
        : `Please give a clear example for this quiz concept: ${question.question} (Correct answer: ${correctAns})`,
      {
        action,
        retrievalQuery: `${question.question} ${correctAns}`.trim(),
        displayMessage: `${label}: ${question.question.slice(0, 70)}`,
        mode: useTextbook ? 'textbook' : 'general',
        filename: useTextbook ? sourceBook : null,
        context: question.explanation ? [{ role: 'assistant', content: question.explanation }] : [],
      }
    );
    navigate('/ai-tutor');
  }
  const { answers, submitted, error } = quizUi;
  const score = typeof quizUi.score === 'number'
    ? quizUi.score
    : questions.reduce(
      (total, question, index) => total + (answers[index] === question.answer ? 1 : 0),
      0
    );
  const percentage = questions.length ? Math.round((score / questions.length) * 100) : 0;
  const missedConcepts = submitted ? buildImprovementTopics(questions, answers) : [];

  return (
    <div className="quiz-result">
      {submitted && (
        <div className="review-summary">
          <div className="score-banner" role="status">
            Score: {score} out of {questions.length} correct ({percentage}%)
          </div>
          <div className="improvement-panel">
            <h3>{missedConcepts.length === 0 ? 'Great work!' : 'Concepts to review'}</h3>
            {missedConcepts.length === 0 ? (
              <p className="panel-copy" style={{ marginTop: '4px' }}>
                You answered every question correctly. You have a strong grasp of these textbook concepts.
              </p>
            ) : (
              <ul className="improvement-list">
                {missedConcepts.map((item) => (
                  <li key={item.number}>
                    <span>
                      <strong>Q{item.number}:</strong> {item.question}{' '}
                      <em>(Correct: {item.correctOption})</em>
                    </span>
                    {item.source && <span className="summary-page-badge">{item.source}</span>}
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>
      )}

      {questions.map((question, questionIndex) => (
        <fieldset className="quiz-question" key={`${question.question}-${questionIndex}`}>
          <legend>{questionIndex + 1}. {question.question}</legend>
          <div className="quiz-options">
            {question.options.map((option, optionIndex) => {
              const isSelected = answers[questionIndex] === optionIndex;
              const isCorrect = submitted && optionIndex === question.answer;
              const isIncorrect = submitted && isSelected && optionIndex !== question.answer;
              return (
                <label
                  className={`quiz-option ${isCorrect ? 'is-correct' : ''} ${isIncorrect ? 'is-incorrect' : ''}`}
                  key={`${questionIndex}-${optionIndex}-${option}`}
                >
                  <input
                    type="radio"
                    name={`question-${questionIndex}`}
                    value={optionIndex}
                    checked={isSelected}
                    disabled={submitted}
                    onChange={() => selectQuizAnswer(questionIndex, optionIndex)}
                  />
                  <span>{option}</span>
                  {isCorrect && <strong>✓ Correct answer</strong>}
                  {isIncorrect && <strong className="wrong-tag">✗ Your answer</strong>}
                </label>
              );
            })}
          </div>
          {submitted && (
            <div className="quiz-explanation">
              {question.explanation && <p style={{ margin: 0 }}>{question.explanation}</p>}
              {question.source_reference && (
                <p style={{ margin: '4px 0 0' }}>
                  <strong>Source:</strong> {question.source_reference}
                </p>
              )}
              <div className="tutor-followup-actions">
                <button
                  type="button"
                  className="followup-chip"
                  onClick={() => openQuestionInTutor(question, 'simpler')}
                >
                  Explain simpler
                </button>
                <button
                  type="button"
                  className="followup-chip"
                  onClick={() => openQuestionInTutor(question, 'example')}
                >
                  Give an example
                </button>
              </div>
            </div>
          )}
        </fieldset>
      ))}
      {error && <p className="error-message" role="alert">{error}</p>}
      <div className="confirm-actions">
        {submitted ? (
          <button className="button button-secondary" type="button" onClick={retryQuiz}>Try again</button>
        ) : (
          <button className="button" type="button" onClick={submitQuiz}>Check my answers</button>
        )}
      </div>
      {quizAttempts.length > 0 && (
        <div className="saved-attempts">
          <h3>Saved quiz attempts</h3>
          <ul className="activity-list">
            {quizAttempts.slice(0, 8).map((attempt, idx) => {
              const pct = attempt.total ? Math.round((attempt.score / attempt.total) * 100) : 0;
              const canReview = Array.isArray(attempt.questions) && attempt.questions.length > 0;
              return (
                <li key={attempt.id || `${attempt.createdAt}-${idx}`}>
                  <span className="activity-dot" aria-hidden="true" />
                  <span>
                    {attempt.filename}
                    {attempt.topic ? ` (${attempt.topic})` : ''}:{' '}
                    <strong>{attempt.score}/{attempt.total} ({pct}%)</strong>
                  </span>
                  <time dateTime={attempt.createdAt}>
                    {new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'short' })
                      .format(new Date(attempt.createdAt))}
                  </time>
                  {canReview && (
                    <button
                      type="button"
                      className="button button-secondary refresh-button"
                      onClick={() => openQuizAttempt(attempt)}
                    >
                      Review
                    </button>
                  )}
                </li>
              );
            })}
          </ul>
        </div>
      )}
    </div>
  );
}

function QuizGenerator() {
  return (
    <StudyGenerator
      toolKey="quiz"
      title="Quiz Generator"
      description="Create a multiple-choice quiz from one of your books, then answer it here."
      actionLabel="Generate quiz"
      activity="Quiz generated"
      activityKind="quiz"
      endpoint="/api/study/quiz"
      resultTitle="Your quiz"
      countLabel="Number of questions"
      renderResult={(result) => <QuizResult questions={result.questions || []} />}
    />
  );
}

export default QuizGenerator;
