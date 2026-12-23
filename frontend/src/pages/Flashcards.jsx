import StudyGenerator from '../components/StudyGenerator';
import { useStudy } from '../context/StudyContext';

function FlashcardDeck({ cards }) {
  const { flashcardUi, updateFlashcardUi } = useStudy();
  const safeIndex = Math.min(Math.max(0, flashcardUi.index || 0), Math.max(0, cards.length - 1));
  const showAnswer = Boolean(flashcardUi.showAnswer);
  const card = cards[safeIndex];

  if (!card) return null;

  function moveTo(nextIndex) {
    updateFlashcardUi({ index: nextIndex, showAnswer: false });
  }

  return (
    <div className="flashcard-deck">
      <div className="flashcard-progress">
        <span>Card {safeIndex + 1} of {cards.length}</span>
        <span>
          {card.card_type ? `${card.card_type} · ` : ''}
          {showAnswer ? 'Answer' : 'Question'}
        </span>
      </div>
      <button
        className={`flashcard-face ${showAnswer ? 'show-answer' : ''}`}
        type="button"
        aria-label={showAnswer ? 'Show question' : 'Show answer'}
        onClick={() => updateFlashcardUi((current) => ({ ...current, showAnswer: !current.showAnswer }))}
      >
        <span className="flashcard-hint">{showAnswer ? 'ANSWER' : 'TAP TO REVEAL'}</span>
        <strong>{showAnswer ? card.back : card.front}</strong>
        {card.source_reference && (
          <span className="flashcard-source">Source: {card.source_reference}</span>
        )}
      </button>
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

function Flashcards() {
  return (
    <StudyGenerator
      toolKey="flashcards"
      title="Flashcards"
      description="Make a quick revision deck from your textbooks. Tap a card to reveal its answer."
      actionLabel="Create flashcards"
      activity="Flashcard deck created"
      activityKind="study"
      endpoint="/api/study/flashcards"
      resultTitle="Your flashcards"
      countLabel="Number of cards"
      countMaximum={12}
      renderResult={(result) => <FlashcardDeck cards={result.cards || []} />}
    />
  );
}

export default Flashcards;
