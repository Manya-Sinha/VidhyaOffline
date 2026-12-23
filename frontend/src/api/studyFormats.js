const stopWords = new Set([
  'about', 'after', 'also', 'been', 'being', 'between', 'from', 'have', 'into',
  'more', 'most', 'other', 'over', 'that', 'their', 'there', 'these', 'they',
  'this', 'those', 'through', 'under', 'very', 'were', 'which', 'while', 'with',
]);

function normalizeText(value) {
  return value.toLocaleLowerCase().replace(/\s+/g, ' ').trim();
}

function parseJsonList(response) {
  const start = response.indexOf('[');
  const end = response.lastIndexOf(']');
  if (start < 0 || end <= start) return null;

  try {
    const parsed = JSON.parse(response.slice(start, end + 1));
    return Array.isArray(parsed) ? parsed : null;
  } catch {
    return null;
  }
}

function createClozeItems(sourceText, count) {
  const normalized = sourceText.replace(/\s+/g, ' ').trim();
  const sentences = normalized.match(/[^.!?。！？।]+[.!?。！？।]?/g) || [];
  const sourceTerms = [
    ...new Map(
      [...normalized.matchAll(/[\p{L}][\p{L}\p{M}'-]{3,}/gu)]
        .map((match) => [match[0].toLocaleLowerCase(), match[0]])
    ).values(),
  ];
  const usedAnswers = new Set();
  const items = [];

  for (const sentence of sentences) {
    const words = [...sentence.matchAll(/[\p{L}][\p{L}\p{M}'-]{3,}/gu)];
    const answerMatch = words.reverse().find(
      (match) => !stopWords.has(match[0].toLocaleLowerCase())
    );
    if (!answerMatch || usedAnswers.has(answerMatch[0].toLocaleLowerCase())) continue;

    const answer = answerMatch[0];
    usedAnswers.add(answer.toLocaleLowerCase());
    const distractors = sourceTerms.filter(
      (term) => term.toLocaleLowerCase() !== answer.toLocaleLowerCase()
    );
    const choices = [];
    for (let offset = 0; offset < distractors.length && choices.length < 3; offset += 1) {
      const distractor = distractors[(items.length * 3 + offset) % distractors.length];
      if (!choices.some((choice) => choice.toLocaleLowerCase() === distractor.toLocaleLowerCase())) {
        choices.push(distractor);
      }
    }
    if (choices.length < 2) choices.push('Not stated in the text');
    const answerIndex = items.length % (choices.length + 1);
    choices.splice(answerIndex, 0, answer);
    const cloze = `${sentence.slice(0, answerMatch.index)}_____${sentence.slice(
      answerMatch.index + answer.length
    )}`.trim();

    items.push({
      cloze,
      answer,
      choices,
      answerIndex,
      explanation: 'This answer completes the sentence from your selected book.',
    });
    if (items.length >= count) break;
  }
  return items;
}

function fallbackResult(sourceText, count, kind) {
  const items = createClozeItems(sourceText, count);
  if (!items.length) {
    throw new Error('There is not enough selectable text in this PDF to create study questions.');
  }
  const requested = Math.max(1, count);
  const notice = items.length < requested
    ? `Created ${items.length} source-based item${items.length === 1 ? '' : 's'}; this book has too little text for ${requested}.`
    : 'Used source-based questions to keep every answer grounded in the selected book.';

  if (kind === 'quiz') {
    return {
      questions: items.map((item) => ({
        question: `Complete the sentence from your book: ${item.cloze}`,
        options: item.choices,
        answer: item.answerIndex,
        explanation: item.explanation,
      })),
      notice,
    };
  }
  return {
    cards: items.map((item) => ({
      front: `Complete the sentence from your book: ${item.cloze}`,
      back: item.answer,
    })),
    notice,
  };
}

export function parseQuizQuestions(response, sourceText, count) {
  const questions = parseJsonList(response);
  const source = normalizeText(sourceText);
  const validQuestions = questions?.map((question) => {
    const options = Array.isArray(question.options)
      ? question.options.map((option) => (
        typeof option === 'string' ? option.replace(/^\s*[A-D]\s*[\).:-]\s*/i, '').trim() : ''
      ))
      : [];
    const answer = question.answer;
    const evidence = typeof question.evidence === 'string' ? question.evidence : '';
    const answerText = Number.isInteger(answer) ? options[answer] : '';
    const distinctOptions = new Set(options.map(normalizeText));
    const supportedEvidence = evidence && source.includes(normalizeText(evidence));
    const supportedAnswer = answerText && normalizeText(evidence).includes(normalizeText(answerText));

    if (
      typeof question.question !== 'string'
      || options.length !== 4
      || options.some((option) => !option)
      || distinctOptions.size !== options.length
      || !Number.isInteger(answer)
      || answer < 0
      || answer > 3
      || !supportedEvidence
      || !supportedAnswer
    ) {
      return null;
    }
    return {
      question: question.question,
      options,
      answer,
      explanation: typeof question.explanation === 'string'
        ? question.explanation
        : 'The book supports this answer.',
    };
  });

  if (!validQuestions?.length || validQuestions.some((question) => !question)) {
    return fallbackResult(sourceText, count, 'quiz');
  }
  return { questions: validQuestions, notice: '' };
}

export function parseFlashcards(response, sourceText, count) {
  const cards = parseJsonList(response);
  const source = normalizeText(sourceText);
  const validCards = cards?.map((card) => {
    const front = typeof card.front === 'string' ? card.front.trim() : '';
    const back = typeof card.back === 'string' ? card.back.trim() : '';
    const quote = typeof card.source_quote === 'string' ? card.source_quote : '';
    if (
      !front
      || !back
      || !quote
      || !source.includes(normalizeText(quote))
      || !normalizeText(quote).includes(normalizeText(back))
    ) {
      return null;
    }
    return { front, back };
  });

  if (!validCards?.length || validCards.some((card) => !card)) {
    return fallbackResult(sourceText, count, 'flashcards');
  }
  return { cards: validCards, notice: '' };
}
