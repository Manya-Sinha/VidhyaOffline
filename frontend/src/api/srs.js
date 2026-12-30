import { requestJson } from './http';

export async function getSrsDecks({ book = '', dueOnly = false } = {}) {
  const params = new URLSearchParams();
  if (book && book !== 'all') params.set('book', book);
  if (dueOnly) params.set('due_only', 'true');
  const query = params.toString();
  return requestJson(`/api/flashcards/srs${query ? `?${query}` : ''}`);
}

export async function enrollSrsCards(cards, sourceBook = '') {
  return requestJson('/api/flashcards/srs/enroll', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ cards, sourceBook }),
  });
}

export async function submitSrsReview({
  cardKey = '',
  rating,
  front = '',
  back = '',
  cardType = 'Concept',
  sourceBook = '',
  sourceReference = '',
  page = 0,
}) {
  return requestJson('/api/flashcards/srs/review', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      cardKey,
      rating,
      front,
      back,
      cardType,
      sourceBook,
      sourceReference,
      page,
    }),
  });
}
