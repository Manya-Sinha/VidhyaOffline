import { useCallback, useEffect, useMemo, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import StudyGenerator from '../components/StudyGenerator';
import { enrollSrsCards, getSrsDecks, submitSrsReview } from '../api/srs';
import { useStudy } from '../context/StudyContext';

const RATING_OPTIONS = [
  { key: 'again', label: 'Again', shortcut: '1', tone: 'again' },
  { key: 'hard', label: 'Hard', shortcut: '2', tone: 'hard' },
  { key: 'good', label: 'Good', shortcut: '3', tone: 'good' },
  { key: 'easy', label: 'Easy', shortcut: '4', tone: 'easy' },
];

const STATUS_LABELS = {
  new: 'New',
  learning: 'Learning',
  mastered: 'Mastered',
};

function SrsStatusBadge({ srsCard }) {
  if (!srsCard) return <span className="srs-pill srs-pill-new">New</span>;
  const label = STATUS_LABELS[srsCard.status] || 'New';
  const intervalSuffix = srsCard.lastReviewedAt && srsCard.intervalLabel ? ` · ${srsCard.intervalLabel}` : '';
  return (
    <span className={`srs-pill srs-pill-${srsCard.status || 'new'}`}>
      {label}{intervalSuffix}
      {srsCard.isDue && srsCard.lastReviewedAt ? ' · Due' : ''}
    </span>
  );
}

function FlashcardDeck({ cards, sourceBook = '' }) {
  const { flashcardUi, updateFlashcardUi, setSrsStats } = useStudy();
  const safeIndex = Math.min(Math.max(0, flashcardUi.index || 0), Math.max(0, cards.length - 1));
  const showAnswer = Boolean(flashcardUi.showAnswer);
  const card = cards[safeIndex];

  const [srsByCardKey, setSrsByCardKey] = useState({});
  const [srsFeedback, setSrsFeedback] = useState('');
  const [isRating, setIsRating] = useState(false);

  const inferredBook = sourceBook || card?.sourceBook || '';

  useEffect(() => {
    if (!cards.length) return undefined;
    let active = true;
    enrollSrsCards(cards, inferredBook)
      .then((res) => {
        if (!active || !Array.isArray(res?.enrolled)) return;
        const map = {};
        for (let i = 0; i < res.enrolled.length; i += 1) {
          const item = res.enrolled[i];
          map[item.cardKey] = item;
        }
        setSrsByCardKey(map);
        if (res.stats) setSrsStats(res.stats);
      })
      .catch(() => {
        // Non-fatal: deck browsing keeps working offline even if enrollment call fails.
      });
    return () => {
      active = false;
    };
  }, [cards, inferredBook, setSrsStats]);

  const activeSrs = useMemo(() => {
    if (!card) return null;
    if (card.cardKey && srsByCardKey[card.cardKey]) {
      return srsByCardKey[card.cardKey];
    }
    return Object.values(srsByCardKey).find(
      (item) => item.front === card.front && item.back === card.back
    ) || null;
  }, [card, srsByCardKey]);

  const moveTo = useCallback((nextIndex) => {
    setSrsFeedback('');
    updateFlashcardUi({ index: nextIndex, showAnswer: false });
  }, [updateFlashcardUi]);

  const handleRate = useCallback(async (ratingKey) => {
    if (!card || isRating) return;
    setIsRating(true);
    setSrsFeedback('');
    try {
      const res = await submitSrsReview({
        cardKey: activeSrs?.cardKey || card.cardKey || '',
        rating: ratingKey,
        front: card.front,
        back: card.back,
        cardType: card.card_type || 'Concept',
        sourceBook: card.sourceBook || inferredBook,
        sourceReference: card.source_reference || '',
        page: card.page || 0,
      });
      if (res?.card) {
        setSrsByCardKey((prev) => ({ ...prev, [res.card.cardKey]: res.card }));
        setSrsFeedback(`Next review in ${res.card.intervalLabel}`);
      }
      if (res?.stats) setSrsStats(res.stats);
      if (safeIndex < cards.length - 1) {
        setTimeout(() => {
          updateFlashcardUi({ index: safeIndex + 1, showAnswer: false });
          setSrsFeedback('');
        }, 350);
      }
    } catch (err) {
      setSrsFeedback(err.message || 'Could not save review.');
    } finally {
      setIsRating(false);
    }
  }, [activeSrs, card, cards.length, inferredBook, isRating, safeIndex, setSrsStats, updateFlashcardUi]);

  useEffect(() => {
    function onKeyDown(event) {
      const tag = event.target?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      if (event.code === 'Space') {
        event.preventDefault();
        updateFlashcardUi((current) => ({ ...current, showAnswer: !current.showAnswer }));
      } else if (event.key === 'ArrowLeft' && safeIndex > 0) {
        moveTo(safeIndex - 1);
      } else if (event.key === 'ArrowRight' && safeIndex < cards.length - 1) {
        moveTo(safeIndex + 1);
      } else if (showAnswer) {
        const match = RATING_OPTIONS.find((opt) => opt.shortcut === event.key);
        if (match) {
          event.preventDefault();
          handleRate(match.key);
        }
      }
    }
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [cards.length, handleRate, moveTo, safeIndex, showAnswer, updateFlashcardUi]);

  if (!card) return null;

  const intervals = activeSrs?.nextIntervals || {
    again: '10m',
    hard: '12h',
    good: '1d',
    easy: '4d',
  };

  return (
    <div className="flashcard-deck">
      <div className="flashcard-progress">
        <span>Card {safeIndex + 1} of {cards.length}</span>
        <div className="flashcard-status-row">
          <SrsStatusBadge srsCard={activeSrs} />
          <span>
            {card.card_type ? `${card.card_type} · ` : ''}
            {showAnswer ? 'Answer' : 'Question'}
          </span>
        </div>
      </div>

      <button
        className={`flashcard-face ${showAnswer ? 'show-answer' : ''}`}
        type="button"
        aria-label={showAnswer ? 'Show question' : 'Show answer'}
        onClick={() => updateFlashcardUi((current) => ({ ...current, showAnswer: !current.showAnswer }))}
      >
        <span className="flashcard-hint">
          {showAnswer ? 'ANSWER (PRESS 1–4 TO RATE)' : 'TAP OR PRESS SPACE TO REVEAL'}
        </span>
        <strong>{showAnswer ? card.back : card.front}</strong>
        {card.source_reference && (
          <span className="flashcard-source">Source: {card.source_reference}</span>
        )}
      </button>

      {showAnswer && (
        <div className="srs-rating-panel" role="group" aria-label="Rate how well you remembered">
          <p className="srs-rating-prompt">How well did you remember this? (Keys 1–4)</p>
          <div className="srs-rating-grid">
            {RATING_OPTIONS.map((opt) => (
              <button
                key={opt.key}
                type="button"
                disabled={isRating}
                className={`srs-rate-btn srs-rate-${opt.tone}`}
                onClick={() => handleRate(opt.key)}
              >
                <span className="srs-rate-label">
                  <kbd className="srs-kbd">{opt.shortcut}</kbd> {opt.label}
                </span>
                <span className="srs-rate-interval">{intervals[opt.key]}</span>
              </button>
            ))}
          </div>
          {srsFeedback && (
            <p className="status-message srs-feedback" role="status">{srsFeedback}</p>
          )}
        </div>
      )}

      <div className="flashcard-controls">
        <button
          className="button button-secondary"
          type="button"
          disabled={safeIndex === 0}
          onClick={() => moveTo(safeIndex - 1)}
        >
          Previous
        </button>
        <button
          className="button"
          type="button"
          disabled={safeIndex === cards.length - 1}
          onClick={() => moveTo(safeIndex + 1)}
        >
          Next card
        </button>
      </div>
    </div>
  );
}

function SpacedRepetitionSession({ onExit }) {
  const { setSrsStats } = useStudy();
  const [selectedBook, setSelectedBook] = useState('all');
  const [queueFilter, setQueueFilter] = useState('due'); // 'due' | 'all'
  const [books, setBooks] = useState([]);
  const [stats, setLocalStats] = useState({ totalCards: 0, dueCount: 0, masteredCount: 0, reviewedToday: 0 });
  const [queue, setQueue] = useState([]);
  const [reviewedCount, setReviewedCount] = useState(0);
  const [showAnswer, setShowAnswer] = useState(false);
  const [isLoading, setIsLoading] = useState(true);
  const [isRating, setIsRating] = useState(false);
  const [error, setError] = useState('');
  const [lastScheduledNote, setLastScheduledNote] = useState('');

  const loadQueue = useCallback(async (bookVal = selectedBook, filterVal = queueFilter) => {
    setIsLoading(true);
    setError('');
    try {
      const data = await getSrsDecks({
        book: bookVal,
        dueOnly: filterVal === 'due',
      });
      setBooks(data.books || []);
      if (data.stats) {
        setLocalStats(data.stats);
      }
      setQueue(Array.isArray(data.cards) ? data.cards : []);
      setShowAnswer(false);
      setLastScheduledNote('');
    } catch (err) {
      setError(err.message || 'Could not load spaced-repetition cards.');
    } finally {
      setIsLoading(false);
    }
  }, [queueFilter, selectedBook]);

  useEffect(() => {
    loadQueue(selectedBook, queueFilter);
  }, [loadQueue, queueFilter, selectedBook]);

  useEffect(() => {
    getSrsDecks({ dueOnly: false })
      .then((res) => {
        if (res?.stats) setSrsStats(res.stats);
      })
      .catch(() => {});
  }, [setSrsStats]);

  const currentCard = queue[0] || null;

  const handleRate = useCallback(async (ratingKey) => {
    if (!currentCard || isRating) return;
    setIsRating(true);
    setError('');
    try {
      const res = await submitSrsReview({
        cardKey: currentCard.cardKey,
        rating: ratingKey,
      });
      const updatedCard = res?.card || currentCard;
      if (res?.stats) {
        setSrsStats(res.stats);
        setLocalStats((prev) => ({
          ...prev,
          masteredCount: res.stats.masteredCount,
          reviewedToday: res.stats.reviewedToday,
          dueCount: Math.max(0, prev.dueCount - (ratingKey === 'again' ? 0 : 1)),
        }));
      }
      setReviewedCount((c) => c + 1);
      setShowAnswer(false);
      setLastScheduledNote(
        ratingKey === 'again'
          ? 'Marked Again — placed back in this session queue (due in 10m).'
          : `Scheduled "${updatedCard.front.slice(0, 40)}" for review in ${updatedCard.intervalLabel}.`
      );
      setQueue((prev) => {
        const rest = prev.slice(1);
        if (ratingKey === 'again') {
          return [...rest, updatedCard];
        }
        return rest;
      });
    } catch (err) {
      setError(err.message || 'Failed to save card rating.');
    } finally {
      setIsRating(false);
    }
  }, [currentCard, isRating, setSrsStats]);

  useEffect(() => {
    function onKeyDown(event) {
      const tag = event.target?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || !currentCard) return;
      if (event.code === 'Space') {
        event.preventDefault();
        setShowAnswer((prev) => !prev);
      } else if (showAnswer) {
        const match = RATING_OPTIONS.find((opt) => opt.shortcut === event.key);
        if (match) {
          event.preventDefault();
          handleRate(match.key);
        }
      }
    }
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [currentCard, handleRate, showAnswer]);

  return (
    <div className="page">
      <header className="page-header">
        <p className="eyebrow">Spaced repetition (SM-2)</p>
        <div className="page-header-row">
          <div>
            <h1>Daily Flashcard Review</h1>
            <p>Rate your recall honestly — Vidhya schedules each card right before you forget it.</p>
          </div>
          <button className="button button-secondary" type="button" onClick={onExit}>
            ← Back to generator
          </button>
        </div>
      </header>

      <section className="panel result-panel-full">
        <div className="srs-toolbar">
          <div className="srs-stats-pills" aria-label="Review progress">
            <span className="srs-stat-chip">
              <strong>{queue.length}</strong> left in queue
            </span>
            <span className="srs-stat-chip">
              <strong>{reviewedCount}</strong> reviewed this session
            </span>
            <span className="srs-stat-chip">
              <strong>{stats.masteredCount}</strong> mastered
            </span>
          </div>
          <div className="srs-filter-controls">
            <label htmlFor="srs-book-filter" className="sr-only">Filter by book</label>
            <select
              id="srs-book-filter"
              className="srs-select"
              value={selectedBook}
              onChange={(e) => setSelectedBook(e.target.value)}
            >
              <option value="all">All books</option>
              {books.map((book) => (
                <option key={book} value={book}>{book}</option>
              ))}
            </select>
            <div className="srs-toggle-group" role="group" aria-label="Queue filter">
              <button
                type="button"
                className={`button button-secondary refresh-button ${queueFilter === 'due' ? 'is-active-filter' : ''}`}
                onClick={() => setQueueFilter('due')}
              >
                Due now
              </button>
              <button
                type="button"
                className={`button button-secondary refresh-button ${queueFilter === 'all' ? 'is-active-filter' : ''}`}
                onClick={() => setQueueFilter('all')}
              >
                All cards
              </button>
            </div>
          </div>
        </div>

        {error && <p className="error-message" role="alert">{error}</p>}
        {lastScheduledNote && <p className="status-message" role="status">{lastScheduledNote}</p>}

        {isLoading ? (
          <p className="status-message" role="status">Loading your spaced-repetition queue…</p>
        ) : currentCard ? (
          <div className="flashcard-deck srs-session-deck">
            <div className="flashcard-progress">
              <span>{currentCard.sourceBook || 'Textbook deck'}</span>
              <div className="flashcard-status-row">
                <SrsStatusBadge srsCard={currentCard} />
                <span>{currentCard.cardType} · Reps: {currentCard.repetitions}</span>
              </div>
            </div>

            <button
              className={`flashcard-face ${showAnswer ? 'show-answer' : ''}`}
              type="button"
              aria-label={showAnswer ? 'Show question' : 'Show answer'}
              onClick={() => setShowAnswer((prev) => !prev)}
            >
              <span className="flashcard-hint">
                {showAnswer ? 'ANSWER (PRESS 1–4 TO RATE)' : 'TAP OR PRESS SPACE TO REVEAL'}
              </span>
              <strong>{showAnswer ? currentCard.back : currentCard.front}</strong>
              {currentCard.sourceReference && (
                <span className="flashcard-source">Source: {currentCard.sourceReference}</span>
              )}
            </button>

            {showAnswer && (
              <div className="srs-rating-panel" role="group" aria-label="Rate how well you remembered">
                <p className="srs-rating-prompt">How well did you remember this? (Keys 1–4)</p>
                <div className="srs-rating-grid">
                  {RATING_OPTIONS.map((opt) => (
                    <button
                      key={opt.key}
                      type="button"
                      disabled={isRating}
                      className={`srs-rate-btn srs-rate-${opt.tone}`}
                      onClick={() => handleRate(opt.key)}
                    >
                      <span className="srs-rate-label">
                        <kbd className="srs-kbd">{opt.shortcut}</kbd> {opt.label}
                      </span>
                      <span className="srs-rate-interval">{currentCard.nextIntervals?.[opt.key] || '1d'}</span>
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>
        ) : (
          <div className="srs-complete-box">
            <h3>
              {reviewedCount > 0
                ? 'All caught up for now!'
                : queueFilter === 'due'
                  ? 'No cards are due right now.'
                  : 'No flashcards enrolled yet.'}
            </h3>
            <p>
              {stats.totalCards > 0
                ? `You have ${stats.totalCards} card${stats.totalCards === 1 ? '' : 's'} tracked (${stats.masteredCount} mastered).`
                : 'Generate a flashcard deck from any textbook to begin spaced-repetition practice.'}
            </p>
            <div className="confirm-actions">
              {stats.totalCards > 0 && queueFilter === 'due' && (
                <button
                  type="button"
                  className="button button-secondary"
                  onClick={() => setQueueFilter('all')}
                >
                  Practice all {stats.totalCards} cards anyway
                </button>
              )}
              <button type="button" className="button" onClick={onExit}>
                Generate new flashcards
              </button>
            </div>
          </div>
        )}
      </section>
    </div>
  );
}

function Flashcards() {
  const [searchParams, setSearchParams] = useSearchParams();
  const { srsStats, refreshSrsStats, tools } = useStudy();
  const [reviewMode, setReviewMode] = useState(() => searchParams.get('mode') === 'review');

  useEffect(() => {
    refreshSrsStats();
  }, [refreshSrsStats]);

  useEffect(() => {
    if (searchParams.get('mode') === 'review') {
      setReviewMode(true);
    }
  }, [searchParams]);

  function openReviewQueue() {
    setReviewMode(true);
    setSearchParams({ mode: 'review' }, { replace: true });
  }

  function closeReviewQueue() {
    setReviewMode(false);
    setSearchParams({}, { replace: true });
    refreshSrsStats();
  }

  if (reviewMode) {
    return <SpacedRepetitionSession onExit={closeReviewQueue} />;
  }

  return (
    <StudyGenerator
      toolKey="flashcards"
      title="Flashcards"
      description="Make a quick revision deck from your textbooks and schedule daily spaced-repetition reviews (SM-2)."
      actionLabel="Create flashcards"
      activity="Flashcard deck created"
      activityKind="study"
      endpoint="/api/study/flashcards"
      resultTitle="Your flashcards"
      countLabel="Number of cards"
      countMaximum={12}
      extraBanner={
        <div className="srs-banner" role="region" aria-label="Spaced repetition summary">
          <div>
            <strong>Spaced-Repetition Queue</strong>
            <p className="srs-banner-meta">
              {srsStats.totalCards === 0
                ? 'Generate your first deck to unlock automatic SM-2 review scheduling.'
                : `${srsStats.dueCount} due now · ${srsStats.masteredCount} mastered · ${srsStats.totalCards} total cards`}
            </p>
          </div>
          {srsStats.totalCards > 0 && (
            <button
              type="button"
              className="button"
              onClick={openReviewQueue}
            >
              {srsStats.dueCount > 0
                ? `Review Due Cards (${srsStats.dueCount})`
                : `Practice All Cards (${srsStats.totalCards})`}
            </button>
          )}
        </div>
      }
      renderResult={(result) => (
        <FlashcardDeck
          cards={result.cards || []}
          sourceBook={tools.flashcards?.generatedFrom || tools.flashcards?.selectedFilename || ''}
        />
      )}
    />
  );
}

export default Flashcards;
