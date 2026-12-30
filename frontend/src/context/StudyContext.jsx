import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from 'react';
import { askAi, generateStudyEndpoint, streamAiChat } from '../api/ai';
import { getDocuments, getDocumentText } from '../api/documents';
import {
  clearAllMaterials,
  deleteMaterialItem,
  listMaterials,
  saveMaterialItem,
} from '../api/materials';
import { getLanguagePreference, setLanguagePreference } from '../api/preferences';
import { getSrsDecks } from '../api/srs';
import {
  clearLocalStudyState,
  clearPersistedState,
  fetchPersistedState,
  readLocalStudyState,
  savePersistedState,
  saveQuizAttempt,
  writeLocalStudyState,
} from '../api/state';

const MAX_SOURCE_CHARACTERS = 14000;

const StudyContext = createContext(null);

function createDefaultToolState(defaultCount = 5) {
  return {
    selectedFilename: '',
    count: defaultCount,
    durationMinutes: 10,
    topic: '',
    summaryType: 'chapter',
    viewMode: 'form',
    result: null,
    sourceNote: '',
    generatedFrom: '',
    error: '',
    updatedAt: null,
  };
}

function createDefaultExamUi(durationMinutes = 10) {
  const mins = Math.min(45, Math.max(2, Number(durationMinutes) || 10));
  return {
    quizId: makeQuizId(),
    activeTab: 'key_points',
    revealedAnswers: {},
    answers: {},
    submitted: false,
    score: null,
    timedOut: false,
    timerStatus: 'idle',
    remainingSeconds: mins * 60,
    error: '',
  };
}

function createInitialPersistedData() {
  const saved = readLocalStudyState() || {};
  const savedProfile = saved.profile || {};
  return {
    profile: {
      grade: Number(savedProfile.grade) >= 1 && Number(savedProfile.grade) <= 12 ? Number(savedProfile.grade) : 5,
      language: savedProfile.language || getLanguagePreference(),
      learningStyle: savedProfile.learningStyle || 'balanced',
      customPreferences: typeof savedProfile.customPreferences === 'string' ? savedProfile.customPreferences : '',
      model: typeof savedProfile.model === 'string' ? savedProfile.model : '',
      updatedAt: savedProfile.updatedAt || null,
    },
    tools: {
      summarizer: {
        ...createDefaultToolState(5),
        ...(saved.tools?.summarizer || {}),
        viewMode: saved.tools?.summarizer?.result
          ? (saved.tools?.summarizer?.viewMode || 'result')
          : 'form',
      },
      quiz: {
        ...createDefaultToolState(5),
        ...(saved.tools?.quiz || {}),
        viewMode: saved.tools?.quiz?.result
          ? (saved.tools?.quiz?.viewMode || 'result')
          : 'form',
      },
      flashcards: {
        ...createDefaultToolState(5),
        ...(saved.tools?.flashcards || {}),
        viewMode: saved.tools?.flashcards?.result
          ? (saved.tools?.flashcards?.viewMode || 'result')
          : 'form',
      },
      mindmap: {
        ...createDefaultToolState(5),
        ...(saved.tools?.mindmap || {}),
        viewMode: saved.tools?.mindmap?.result
          ? (saved.tools?.mindmap?.viewMode || 'result')
          : 'form',
      },
      exam: {
        ...createDefaultToolState(5),
        ...(saved.tools?.exam || {}),
        durationMinutes: Number(saved.tools?.exam?.durationMinutes) || 10,
        viewMode: saved.tools?.exam?.result
          ? (saved.tools?.exam?.viewMode || 'result')
          : 'form',
      },
    },
    quizUi: {
      quizId: saved.quizUi?.quizId || '',
      answers: saved.quizUi?.answers || {},
      submitted: Boolean(saved.quizUi?.submitted),
      score: typeof saved.quizUi?.score === 'number' ? saved.quizUi.score : null,
      error: '',
    },
    quizAttempts: Array.isArray(saved.quizAttempts) ? saved.quizAttempts : [],
    flashcardUi: {
      index: Number.isInteger(saved.flashcardUi?.index) ? saved.flashcardUi.index : 0,
      showAnswer: Boolean(saved.flashcardUi?.showAnswer),
    },
    examUi: {
      ...createDefaultExamUi(saved.tools?.exam?.durationMinutes || 10),
      ...(saved.examUi || {}),
      timerStatus: saved.examUi?.timerStatus === 'running' ? 'paused' : (saved.examUi?.timerStatus || 'idle'),
      error: '',
    },
    tutor: {
      mode: saved.tutor?.mode === 'textbook' ? 'textbook' : 'general',
      selectedFilename: saved.tutor?.selectedFilename || '',
      messages: Array.isArray(saved.tutor?.messages) ? saved.tutor.messages : [],
      draft: typeof saved.tutor?.draft === 'string' ? saved.tutor.draft : '',
      updatedAt: saved.tutor?.updatedAt || null,
    },
  };
}

function makeQuizId() {
  return `quiz-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
}

function mergeAttempts(localAttempts, remoteAttempts) {
  const seen = new Set();
  const combined = [];
  for (const item of [...remoteAttempts, ...localAttempts]) {
    if (!item) continue;
    const dedupeKey = item.id
      ? `id-${item.id}`
      : `${item.quizId || ''}-${item.createdAt || ''}-${item.score}-${item.total}`;
    if (seen.has(dedupeKey)) continue;
    seen.add(dedupeKey);
    combined.push(item);
  }
  combined.sort((a, b) => String(b.createdAt || '').localeCompare(String(a.createdAt || '')));
  return combined.slice(0, 30);
}

export function StudyProvider({ children }) {
  const initialRef = useRef(null);
  if (!initialRef.current) {
    initialRef.current = createInitialPersistedData();
  }

  const [documents, setDocuments] = useState([]);
  const [isLoadingBooks, setIsLoadingBooks] = useState(true);
  const [booksError, setBooksError] = useState('');

  const [profile, setProfile] = useState(initialRef.current.profile);
  const [tools, setTools] = useState(initialRef.current.tools);
  const [generatingTools, setGeneratingTools] = useState({
    summarizer: false,
    quiz: false,
    flashcards: false,
    mindmap: false,
    exam: false,
  });

  const [quizUi, setQuizUi] = useState(initialRef.current.quizUi);
  const [quizAttempts, setQuizAttempts] = useState(initialRef.current.quizAttempts);
  const [flashcardUi, setFlashcardUi] = useState(initialRef.current.flashcardUi);
  const [examUi, setExamUi] = useState(initialRef.current.examUi);

  const [tutor, setTutor] = useState(initialRef.current.tutor);
  const [isSendingTutor, setIsSendingTutor] = useState(false);
  const [tutorError, setTutorError] = useState('');
  const [savedMaterials, setSavedMaterials] = useState([]);
  const [isLoadingMaterials, setIsLoadingMaterials] = useState(true);
  const [srsStats, setSrsStats] = useState({
    totalCards: 0,
    dueCount: 0,
    newCount: 0,
    learningCount: 0,
    masteredCount: 0,
    reviewedToday: 0,
  });

  const tutorAbortRef = useRef(null);
  const tutorStreamedTextRef = useRef('');
  const tutorStreamedSourcesRef = useRef([]);
  const tutorRef = useRef(tutor);
  const toolsRef = useRef(tools);
  const skipNextLocalWriteRef = useRef(false);

  useEffect(() => {
    tutorRef.current = tutor;
  }, [tutor]);

  useEffect(() => {
    toolsRef.current = tools;
  }, [tools]);

  // Debounce mirroring persisted slices into localStorage so typing stays responsive.
  useEffect(() => {
    if (skipNextLocalWriteRef.current) {
      skipNextLocalWriteRef.current = false;
      return undefined;
    }
    const timer = setTimeout(() => {
      writeLocalStudyState({
        profile,
        tools,
        quizUi,
        quizAttempts,
        flashcardUi,
        examUi,
        tutor,
      });
    }, 200);
    return () => clearTimeout(timer);
  }, [profile, tools, quizUi, quizAttempts, flashcardUi, examUi, tutor]);

  const syncKeyToBackend = useCallback((key, data, updatedAt) => {
    savePersistedState(key, data, updatedAt).catch(() => {
      // Backend sync failures stay non-fatal because localStorage keeps the state locally.
    });
  }, []);

  const reconcileToolSelection = useCallback((books) => {
    const firstFilename = books[0]?.filename || '';
    setTools((prev) => {
      let changed = false;
      const next = { ...prev };
      for (const key of ['summarizer', 'quiz', 'flashcards', 'mindmap', 'exam']) {
        const current = prev[key]?.selectedFilename || '';
        if (key === 'mindmap' && current === '__none__') continue;
        const valid = current && books.some((book) => book.filename === current);
        if (!valid && firstFilename !== current) {
          next[key] = { ...prev[key], selectedFilename: firstFilename };
          changed = true;
        }
      }
      return changed ? next : prev;
    });
    setTutor((prev) => {
      const valid = prev.selectedFilename && (
        prev.selectedFilename === 'all' || books.some((book) => book.filename === prev.selectedFilename)
      );
      if (valid || prev.selectedFilename === firstFilename) return prev;
      return { ...prev, selectedFilename: firstFilename };
    });
  }, []);

  const refreshBooks = useCallback(async ({ silent = false } = {}) => {
    if (!silent) {
      setIsLoadingBooks(true);
    }
    setBooksError('');
    try {
      const books = await getDocuments();
      setDocuments(books);
      reconcileToolSelection(books);
    } catch (requestError) {
      setBooksError(requestError.message);
    } finally {
      if (!silent) {
        setIsLoadingBooks(false);
      }
    }
  }, [reconcileToolSelection]);

  const refreshSavedMaterials = useCallback(async () => {
    setIsLoadingMaterials(true);
    try {
      const items = await listMaterials();
      setSavedMaterials(items);
    } catch {
      // Non-fatal if backend temporarily unavailable.
    } finally {
      setIsLoadingMaterials(false);
    }
  }, []);

  const refreshSrsStats = useCallback(async () => {
    try {
      const data = await getSrsDecks({ dueOnly: false });
      if (data?.stats) {
        setSrsStats(data.stats);
      }
    } catch {
      // Non-fatal if backend is temporarily unreachable.
    }
  }, []);

  // Hydrate from backend SQLite on startup and reconcile with localStorage by updatedAt.
  useEffect(() => {
    refreshBooks();
    refreshSavedMaterials();
    refreshSrsStats();
    let active = true;
    fetchPersistedState()
      .then((remote) => {
        if (!active || !remote?.states) return;
        const remoteStates = remote.states;

        setTools((prev) => {
          const next = { ...prev };
          let changed = false;
          for (const key of ['summarizer', 'quiz', 'flashcards', 'mindmap', 'exam']) {
            const remoteEntry = remoteStates[key];
            const remoteData = remoteEntry?.data;
            const remoteTs = remoteEntry?.updatedAt || '';
            const localTs = prev[key]?.updatedAt || '';
            if (remoteData && (!localTs || remoteTs > localTs)) {
              const restoredTool = remoteData.tool || remoteData;
              next[key] = {
                ...createDefaultToolState(5),
                ...restoredTool,
                viewMode: restoredTool?.result ? (restoredTool.viewMode || 'result') : 'form',
                error: '',
              };
              changed = true;
            }
          }
          return changed ? next : prev;
        });

        const remoteQuizEntry = remoteStates.quiz;
        if (remoteQuizEntry?.data?.quizUi) {
          setQuizUi((prev) => {
            const localTs = initialRef.current.tools.quiz.updatedAt || '';
            const remoteTs = remoteQuizEntry.updatedAt || '';
            if (!localTs || remoteTs > localTs) {
              return { ...prev, ...remoteQuizEntry.data.quizUi, error: '' };
            }
            return prev;
          });
        }

        const remoteFlashEntry = remoteStates.flashcards;
        if (remoteFlashEntry?.data?.flashcardUi) {
          setFlashcardUi((prev) => {
            const localTs = initialRef.current.tools.flashcards.updatedAt || '';
            const remoteTs = remoteFlashEntry.updatedAt || '';
            if (!localTs || remoteTs > localTs) {
              return { ...prev, ...remoteFlashEntry.data.flashcardUi };
            }
            return prev;
          });
        }

        const remoteExamEntry = remoteStates.exam;
        if (remoteExamEntry?.data?.examUi) {
          setExamUi((prev) => {
            const localTs = initialRef.current.tools.exam.updatedAt || '';
            const remoteTs = remoteExamEntry.updatedAt || '';
            if (!localTs || remoteTs > localTs) {
              const incoming = remoteExamEntry.data.examUi;
              return {
                ...prev,
                ...incoming,
                timerStatus: incoming.timerStatus === 'running' ? 'paused' : (incoming.timerStatus || 'idle'),
                error: '',
              };
            }
            return prev;
          });
        }

        const remoteTutorEntry = remoteStates.tutor;
        if (remoteTutorEntry?.data) {
          setTutor((prev) => {
            const remoteTs = remoteTutorEntry.updatedAt || '';
            const localTs = prev.updatedAt || '';
            if (!localTs || remoteTs > localTs) {
              return { ...prev, ...remoteTutorEntry.data, updatedAt: remoteTs };
            }
            return prev;
          });
        }

        if (Array.isArray(remote.quizAttempts)) {
          setQuizAttempts((prev) => mergeAttempts(prev, remote.quizAttempts));
        }

        const remoteProfileEntry = remoteStates.profile;
        if (remoteProfileEntry?.data) {
          setProfile((prev) => {
            const localTs = prev.updatedAt || '';
            const remoteTs = remoteProfileEntry.updatedAt || '';
            if (!localTs || remoteTs > localTs) {
              const merged = { ...prev, ...remoteProfileEntry.data, updatedAt: remoteTs };
              if (merged.language) setLanguagePreference(merged.language);
              return merged;
            }
            return prev;
          });
        }
      })
      .catch(() => {
        // Offline/startup race fallback: localStorage state remains active.
      });

    return () => {
      active = false;
    };
  }, [refreshBooks, refreshSavedMaterials]);

  const setToolField = useCallback((toolKey, field, value) => {
    setTools((prev) => ({
      ...prev,
      [toolKey]: {
        ...prev[toolKey],
        [field]: value,
      },
    }));
  }, []);

  const clearToolResult = useCallback(async (toolKey) => {
    const updatedAt = new Date().toISOString();
    const current = toolsRef.current[toolKey];
    const updated = {
      ...current,
      viewMode: 'form',
      result: null,
      sourceNote: '',
      generatedFrom: '',
      error: '',
      updatedAt,
    };
    setTools((prev) => ({ ...prev, [toolKey]: updated }));
    syncKeyToBackend(
      toolKey,
      toolKey === 'quiz'
        ? { tool: updated, quizUi: { quizId: '', answers: {}, submitted: false, score: null } }
        : toolKey === 'flashcards'
          ? { tool: updated, flashcardUi: { index: 0, showAnswer: false } }
          : toolKey === 'exam'
            ? { tool: updated, examUi: createDefaultExamUi(updated.durationMinutes || 10) }
            : { tool: updated },
      updatedAt
    );

    if (toolKey === 'quiz') {
      setQuizUi({ quizId: '', answers: {}, submitted: false, score: null, error: '' });
    } else if (toolKey === 'flashcards') {
      setFlashcardUi({ index: 0, showAnswer: false });
    } else if (toolKey === 'exam') {
      setExamUi(createDefaultExamUi(updated.durationMinutes || 10));
    }
  }, [syncKeyToBackend]);

  const generateStudyTool = useCallback(async (
    toolKey,
    { endpoint, promptBuilder, activity, activityKind, aiMode = 'general', parseResult, allowEmptyFilename = false }
  ) => {
    const currentTool = toolsRef.current[toolKey];
    const rawFilename = currentTool?.selectedFilename || '';
    const filename = rawFilename === '__none__' ? '' : rawFilename;
    const count = currentTool?.count || 5;
    const topic = currentTool?.topic || '';
    const summaryType = currentTool?.summaryType || 'chapter';

    if (!filename && !(allowEmptyFilename && topic.trim())) {
      setTools((prev) => ({
        ...prev,
        [toolKey]: {
          ...prev[toolKey],
          error: allowEmptyFilename
            ? 'Select a textbook PDF or enter a topic to continue.'
            : 'Upload a PDF in My Books before using this tool.',
        },
      }));
      return;
    }

    setGeneratingTools((prev) => ({ ...prev, [toolKey]: true }));
    setTools((prev) => ({
      ...prev,
      [toolKey]: {
        ...prev[toolKey],
        error: '',
      },
    }));

    try {
      let parsedResult;
      let note = '';

      if (endpoint) {
        const excludeQuestions = toolKey === 'quiz' && Array.isArray(currentTool?.result?.questions)
          ? currentTool.result.questions.map((q) => q.question).filter(Boolean)
          : [];
        parsedResult = await generateStudyEndpoint(
          endpoint,
          {
            filename,
            count,
            durationMinutes: currentTool?.durationMinutes || 10,
            topic,
            summaryType,
            excludeQuestions,
            profile,
          },
          activity,
          activityKind
        );
        note = parsedResult?.notice || '';
      } else {
        const doc = await getDocumentText(filename);
        const truncated = doc.text.length > MAX_SOURCE_CHARACTERS;
        const sourceText = doc.text.slice(0, MAX_SOURCE_CHARACTERS);

        const aiResponse = await askAi(
          promptBuilder(sourceText, count, profile),
          activity,
          activityKind,
          aiMode,
          profile
        );
        const answer = aiResponse.answer;

        parsedResult = parseResult ? parseResult(answer, sourceText, count) : answer;
        note = parsedResult?.notice || '';
        if (truncated) {
          note = `${note ? `${note} ` : ''}Only the first 14,000 characters of this book were sent for this result.`;
        }
      }

      const updatedAt = new Date().toISOString();
      const updatedTool = {
        ...currentTool,
        selectedFilename: filename,
        count,
        viewMode: 'result',
        result: parsedResult,
        sourceNote: note,
        generatedFrom: filename,
        error: '',
        updatedAt,
      };

      setTools((prev) => ({ ...prev, [toolKey]: updatedTool }));

      if (toolKey === 'quiz') {
        const freshQuizUi = {
          quizId: makeQuizId(),
          answers: {},
          submitted: false,
          score: null,
          error: '',
        };
        setQuizUi(freshQuizUi);
        syncKeyToBackend('quiz', { tool: updatedTool, quizUi: freshQuizUi }, updatedAt);
      } else if (toolKey === 'flashcards') {
        const freshFlashUi = { index: 0, showAnswer: false };
        setFlashcardUi(freshFlashUi);
        syncKeyToBackend('flashcards', { tool: updatedTool, flashcardUi: freshFlashUi }, updatedAt);
        refreshSrsStats();
      } else if (toolKey === 'exam') {
        const freshExamUi = createDefaultExamUi(parsedResult?.durationMinutes || currentTool?.durationMinutes || 10);
        setExamUi(freshExamUi);
        syncKeyToBackend('exam', { tool: updatedTool, examUi: freshExamUi }, updatedAt);
      } else {
        syncKeyToBackend(toolKey, { tool: updatedTool }, updatedAt);
      }
    } catch (requestError) {
      setTools((prev) => ({
        ...prev,
        [toolKey]: {
          ...prev[toolKey],
          error: requestError.message,
        },
      }));
    } finally {
      setGeneratingTools((prev) => ({ ...prev, [toolKey]: false }));
    }
  }, [profile, refreshSrsStats, syncKeyToBackend]);

  const selectQuizAnswer = useCallback((questionIndex, optionIndex) => {
    setQuizUi((prev) => {
      if (prev.submitted) return prev;
      return {
        ...prev,
        answers: { ...prev.answers, [questionIndex]: optionIndex },
        error: '',
      };
    });
    const updatedAt = new Date().toISOString();
    const currentUi = quizUi;
    if (!currentUi.submitted) {
      const nextUi = {
        ...currentUi,
        answers: { ...currentUi.answers, [questionIndex]: optionIndex },
        error: '',
      };
      syncKeyToBackend('quiz', { tool: toolsRef.current.quiz, quizUi: nextUi }, updatedAt);
    }
  }, [quizUi, syncKeyToBackend]);

  const submitQuiz = useCallback(async () => {
    const questions = toolsRef.current.quiz?.result?.questions || [];
    if (!questions.length) return;

    if (questions.some((_, index) => quizUi.answers[index] === undefined)) {
      setQuizUi((prev) => ({ ...prev, error: 'Answer each question before checking your score.' }));
      return;
    }

    const score = questions.reduce(
      (total, question, index) => total + (quizUi.answers[index] === question.answer ? 1 : 0),
      0
    );
    const updatedAt = new Date().toISOString();
    const nextQuizUi = {
      ...quizUi,
      submitted: true,
      score,
      error: '',
    };
    setQuizUi(nextQuizUi);
    syncKeyToBackend('quiz', { tool: toolsRef.current.quiz, quizUi: nextQuizUi }, updatedAt);

    const attemptPayload = {
      quizId: quizUi.quizId || makeQuizId(),
      filename: toolsRef.current.quiz.generatedFrom || toolsRef.current.quiz.selectedFilename || 'Unknown book',
      topic: toolsRef.current.quiz.topic || toolsRef.current.quiz.result?.topic || '',
      score,
      total: questions.length,
      answers: Object.fromEntries(
        Object.entries(quizUi.answers).map(([k, v]) => [String(k), v])
      ),
      questions,
      createdAt: updatedAt,
    };

    try {
      const saved = await saveQuizAttempt(attemptPayload);
      setQuizAttempts((prev) => mergeAttempts(prev, [saved]));
    } catch {
      setQuizAttempts((prev) => mergeAttempts(prev, [{ ...attemptPayload, id: Date.now() }]));
    }
  }, [quizUi, syncKeyToBackend]);

  const retryQuiz = useCallback(() => {
    const updatedAt = new Date().toISOString();
    const nextQuizUi = {
      quizId: quizUi.quizId || makeQuizId(),
      answers: {},
      submitted: false,
      score: null,
      error: '',
    };
    setQuizUi(nextQuizUi);
    syncKeyToBackend('quiz', { tool: toolsRef.current.quiz, quizUi: nextQuizUi }, updatedAt);
  }, [quizUi.quizId, syncKeyToBackend]);

  const openQuizAttempt = useCallback((attempt) => {
    if (!attempt || !Array.isArray(attempt.questions) || !attempt.questions.length) return;
    const updatedAt = new Date().toISOString();
    const restoredAnswers = {};
    for (const [k, v] of Object.entries(attempt.answers || {})) {
      restoredAnswers[Number(k)] = v;
    }
    const updatedTool = {
      ...toolsRef.current.quiz,
      selectedFilename: attempt.filename || toolsRef.current.quiz.selectedFilename,
      topic: attempt.topic || '',
      count: attempt.questions.length,
      viewMode: 'result',
      result: {
        questions: attempt.questions,
        topic: attempt.topic || '',
      },
      sourceNote: `Reviewing saved attempt from ${new Date(attempt.createdAt).toLocaleString()}.`,
      generatedFrom: attempt.filename || toolsRef.current.quiz.generatedFrom,
      error: '',
      updatedAt,
    };
    const nextQuizUi = {
      quizId: attempt.quizId || makeQuizId(),
      answers: restoredAnswers,
      submitted: true,
      score: attempt.score,
      error: '',
    };
    setTools((prev) => ({ ...prev, quiz: updatedTool }));
    setQuizUi(nextQuizUi);
    syncKeyToBackend('quiz', { tool: updatedTool, quizUi: nextQuizUi }, updatedAt);
  }, [syncKeyToBackend]);

  const updateFlashcardUi = useCallback((updater) => {
    setFlashcardUi((prev) => {
      const next = typeof updater === 'function' ? updater(prev) : { ...prev, ...updater };
      const updatedAt = toolsRef.current.flashcards?.updatedAt || new Date().toISOString();
      syncKeyToBackend('flashcards', { tool: toolsRef.current.flashcards, flashcardUi: next }, updatedAt);
      return next;
    });
  }, [syncKeyToBackend]);

  const updateExamUi = useCallback((updater, { sync = true } = {}) => {
    setExamUi((prev) => {
      const next = typeof updater === 'function' ? updater(prev) : { ...prev, ...updater };
      if (sync) {
        const updatedAt = toolsRef.current.exam?.updatedAt || new Date().toISOString();
        syncKeyToBackend('exam', { tool: toolsRef.current.exam, examUi: next }, updatedAt);
      }
      return next;
    });
  }, [syncKeyToBackend]);

  const submitExamTest = useCallback(async ({ timedOut = false } = {}) => {
    const questions = toolsRef.current.exam?.result?.timed_test || [];
    if (!questions.length) return;
    setExamUi((prev) => {
      if (prev.submitted) return prev;
      if (!timedOut && questions.some((_, index) => prev.answers[index] === undefined)) {
        return { ...prev, error: 'Answer all questions before submitting, or wait for the timer to finish.' };
      }
      const score = questions.reduce(
        (total, question, index) => total + (prev.answers[index] === question.answer ? 1 : 0),
        0
      );
      const updatedAt = new Date().toISOString();
      const nextExamUi = {
        ...prev,
        submitted: true,
        score,
        timedOut,
        timerStatus: 'submitted',
        error: '',
      };
      syncKeyToBackend('exam', { tool: toolsRef.current.exam, examUi: nextExamUi }, updatedAt);

      const baseTopic = toolsRef.current.exam.topic || toolsRef.current.exam.result?.topic || '';
      const attemptPayload = {
        quizId: prev.quizId || makeQuizId(),
        filename: toolsRef.current.exam.generatedFrom || toolsRef.current.exam.selectedFilename || 'Unknown book',
        topic: baseTopic ? `${baseTopic} (Exam)` : 'Exam Timed Test',
        score,
        total: questions.length,
        answers: Object.fromEntries(
          Object.entries(prev.answers).map(([k, v]) => [String(k), v])
        ),
        questions,
        createdAt: updatedAt,
      };
      saveQuizAttempt(attemptPayload)
        .then((saved) => setQuizAttempts((existing) => mergeAttempts(existing, [saved])))
        .catch(() => setQuizAttempts((existing) => mergeAttempts(existing, [{ ...attemptPayload, id: Date.now() }])));

      return nextExamUi;
    });
  }, [syncKeyToBackend]);

  const retryExamTest = useCallback(() => {
    const mins = toolsRef.current.exam?.result?.durationMinutes || toolsRef.current.exam?.durationMinutes || 10;
    const updatedAt = new Date().toISOString();
    setExamUi((prev) => {
      const next = {
        ...createDefaultExamUi(mins),
        activeTab: prev.activeTab || 'timed_test',
        revealedAnswers: prev.revealedAnswers || {},
        timerStatus: 'running',
      };
      syncKeyToBackend('exam', { tool: toolsRef.current.exam, examUi: next }, updatedAt);
      return next;
    });
  }, [syncKeyToBackend]);

  const setTutorField = useCallback((field, value) => {
    const updatedAt = new Date().toISOString();
    setTutor((prev) => {
      const next = { ...prev, [field]: value, updatedAt };
      if (field === 'mode' || field === 'selectedFilename') {
        syncKeyToBackend('tutor', next, updatedAt);
      }
      return next;
    });
  }, [syncKeyToBackend]);

  const stopTutorStream = useCallback(() => {
    tutorAbortRef.current?.abort();
  }, []);

  const sendTutorMessage = useCallback(async (rawQuestion, options = {}) => {
    const currentTutor = tutorRef.current;
    const question = (rawQuestion ?? currentTutor.draft).trim();
    if (!question || isSendingTutor) return;

    const effectiveMode = options.mode || currentTutor.mode;
    if (effectiveMode === 'textbook' && documents.length === 0) {
      setTutorError('Upload a PDF textbook in My Books before asking in Textbook mode.');
      return;
    }

    const activeFilename = effectiveMode === 'textbook'
      ? (options.filename || currentTutor.selectedFilename || documents[0]?.filename || 'all')
      : null;

    const priorHistory = Array.isArray(options.context)
      ? options.context
      : (currentTutor.messages || [])
        .filter((m) => m && (m.role === 'user' || m.role === 'assistant') && m.content)
        .slice(-6)
        .map((m) => ({ role: m.role, content: m.content }));

    const nowIso = new Date().toISOString();
    const userMsg = {
      role: 'user',
      content: (options.displayMessage || question).trim(),
      mode: effectiveMode,
      filename: activeFilename,
      createdAt: nowIso,
    };
    const placeholderAssistant = {
      role: 'assistant',
      content: '',
      sources: [],
      mode: effectiveMode,
      filename: activeFilename,
      isStreaming: true,
      createdAt: nowIso,
    };

    const messagesWithUser = [...currentTutor.messages, userMsg];
    setTutor((prev) => ({
      ...prev,
      mode: effectiveMode,
      selectedFilename: activeFilename || prev.selectedFilename,
      messages: [...messagesWithUser, placeholderAssistant],
      draft: '',
      updatedAt: nowIso,
    }));
    setTutorError('');
    setIsSendingTutor(true);

    const controller = new AbortController();
    tutorAbortRef.current = controller;
    tutorStreamedTextRef.current = '';
    tutorStreamedSourcesRef.current = [];

    try {
      const aiResponse = await streamAiChat({
        message: question,
        activity: options.activity || (effectiveMode === 'textbook' ? `Textbook question (${activeFilename})` : 'AI Tutor question'),
        kind: 'question',
        mode: effectiveMode,
        profile,
        context: priorHistory,
        filename: activeFilename,
        action: options.action || '',
        retrievalQuery: options.retrievalQuery || '',
        signal: controller.signal,
        onSources: (sources) => {
          tutorStreamedSourcesRef.current = sources;
          setTutor((prev) => {
            const nextMsgs = [...prev.messages];
            const last = nextMsgs[nextMsgs.length - 1];
            if (last?.isStreaming) {
              nextMsgs[nextMsgs.length - 1] = { ...last, sources };
            }
            return { ...prev, messages: nextMsgs };
          });
        },
        onDelta: (accumulated) => {
          tutorStreamedTextRef.current = accumulated;
          setTutor((prev) => {
            const nextMsgs = [...prev.messages];
            const last = nextMsgs[nextMsgs.length - 1];
            if (last?.isStreaming) {
              nextMsgs[nextMsgs.length - 1] = { ...last, content: accumulated };
            }
            return { ...prev, messages: nextMsgs };
          });
        },
      });

      const finishedAt = new Date().toISOString();
      const assistantMsg = {
        role: 'assistant',
        content: aiResponse.answer,
        sources: aiResponse.sources || tutorStreamedSourcesRef.current || [],
        mode: effectiveMode,
        filename: activeFilename,
        createdAt: finishedAt,
      };
      const finalMessages = [...messagesWithUser, assistantMsg];
      const nextTutor = {
        ...tutorRef.current,
        messages: finalMessages,
        draft: '',
        updatedAt: finishedAt,
      };
      setTutor(nextTutor);
      syncKeyToBackend('tutor', nextTutor, finishedAt);
    } catch (requestError) {
      const finishedAt = new Date().toISOString();
      if (requestError?.name === 'AbortError') {
        const partial = tutorStreamedTextRef.current.trim();
        const finalMessages = partial
          ? [
              ...messagesWithUser,
              {
                role: 'assistant',
                content: `${partial}\n\n[Stopped]`,
                sources: tutorStreamedSourcesRef.current || [],
                mode: effectiveMode,
                filename: activeFilename,
                createdAt: finishedAt,
              },
            ]
          : messagesWithUser;
        const nextTutor = {
          ...tutorRef.current,
          messages: finalMessages,
          draft: '',
          updatedAt: finishedAt,
        };
        setTutor(nextTutor);
        syncKeyToBackend('tutor', nextTutor, finishedAt);
      } else {
        const nextTutor = {
          ...tutorRef.current,
          messages: messagesWithUser,
          draft: '',
          updatedAt: finishedAt,
        };
        setTutor(nextTutor);
        setTutorError(requestError.message);
        syncKeyToBackend('tutor', nextTutor, finishedAt);
      }
    } finally {
      tutorAbortRef.current = null;
      setIsSendingTutor(false);
    }
  }, [documents, isSendingTutor, profile, syncKeyToBackend]);

  const updateProfile = useCallback((patch) => {
    setProfile((prev) => {
      const next = {
        ...prev,
        ...patch,
        grade: Math.min(12, Math.max(1, Number(patch.grade ?? prev.grade) || 5)),
        updatedAt: new Date().toISOString(),
      };
      if (next.language) {
        setLanguagePreference(next.language);
      }
      syncKeyToBackend('profile', next, next.updatedAt);
      return next;
    });
  }, [syncKeyToBackend]);

  const clearTutorChat = useCallback(() => {
    const updatedAt = new Date().toISOString();
    const next = { ...tutorRef.current, messages: [], draft: '', updatedAt };
    setTutor(next);
    syncKeyToBackend('tutor', next, updatedAt);
    setTutorError('');
  }, [syncKeyToBackend]);

  const saveCurrentMaterial = useCallback(async ({ kind, title, sourceBook, topic, data }) => {
    const saved = await saveMaterialItem({ kind, title, sourceBook, topic, data });
    setSavedMaterials((prev) => [saved, ...prev.filter((item) => item.id !== saved.id)]);
    return saved;
  }, []);

  const deleteSavedMaterial = useCallback(async (id) => {
    await deleteMaterialItem(id);
    setSavedMaterials((prev) => prev.filter((item) => item.id !== id));
  }, []);

  const openSavedMaterial = useCallback((material) => {
    const updatedAt = new Date().toISOString();
    if (material.kind === 'tutor') {
      const msgs = Array.isArray(material.data?.messages) ? material.data.messages : [];
      const next = {
        ...tutorRef.current,
        mode: material.data?.mode || tutorRef.current.mode,
        selectedFilename: material.sourceBook && material.sourceBook !== 'General Tutor'
          ? material.sourceBook
          : tutorRef.current.selectedFilename,
        messages: msgs,
        draft: '',
        updatedAt,
      };
      setTutor(next);
      syncKeyToBackend('tutor', next, updatedAt);
      return '/ai-tutor';
    }

    const toolMap = {
      summary: 'summarizer',
      quiz: 'quiz',
      flashcards: 'flashcards',
      mindmap: 'mindmap',
      exam: 'exam',
    };
    const toolKey = toolMap[material.kind];
    if (!toolKey) return '/dashboard';

    const currentTool = toolsRef.current[toolKey];
    const updatedTool = {
      ...currentTool,
      selectedFilename: material.sourceBook || (toolKey === 'mindmap' ? '__none__' : currentTool.selectedFilename),
      topic: material.topic || '',
      viewMode: 'result',
      result: material.data,
      sourceNote: `Opened from Saved Materials (${new Date(material.createdAt).toLocaleDateString()}).`,
      generatedFrom: material.sourceBook || (toolKey === 'mindmap' ? '' : currentTool.generatedFrom),
      error: '',
      updatedAt,
    };
    setTools((prev) => ({ ...prev, [toolKey]: updatedTool }));

    if (toolKey === 'quiz') {
      const freshQuizUi = {
        quizId: makeQuizId(),
        answers: {},
        submitted: false,
        score: null,
        error: '',
      };
      setQuizUi(freshQuizUi);
      syncKeyToBackend('quiz', { tool: updatedTool, quizUi: freshQuizUi }, updatedAt);
    } else if (toolKey === 'flashcards') {
      const freshFlashUi = { index: 0, showAnswer: false };
      setFlashcardUi(freshFlashUi);
      syncKeyToBackend('flashcards', { tool: updatedTool, flashcardUi: freshFlashUi }, updatedAt);
    } else if (toolKey === 'exam') {
      const freshExamUi = createDefaultExamUi(material.data?.durationMinutes || 10);
      setExamUi(freshExamUi);
      syncKeyToBackend('exam', { tool: updatedTool, examUi: freshExamUi }, updatedAt);
    } else {
      syncKeyToBackend(toolKey, { tool: updatedTool }, updatedAt);
    }

    if (toolKey === 'summarizer') return '/summarizer';
    if (toolKey === 'quiz') return '/quiz-generator';
    if (toolKey === 'mindmap') return '/mind-maps';
    if (toolKey === 'exam') return '/exam-revision';
    return '/flashcards';
  }, [syncKeyToBackend]);

  const updateMindMapNodeDetail = useCallback((nodeId, detail) => {
    const patchTree = (node) => {
      if (!node || typeof node !== 'object') return node;
      if (node.id === nodeId) {
        return { ...node, ...detail };
      }
      if (!Array.isArray(node.children) || !node.children.length) return node;
      return { ...node, children: node.children.map(patchTree) };
    };
    const updatedAt = new Date().toISOString();
    const currentMapTool = toolsRef.current.mindmap;
    if (!currentMapTool?.result?.root) return;
    const nextTool = {
      ...currentMapTool,
      result: {
        ...currentMapTool.result,
        root: patchTree(currentMapTool.result.root),
      },
      updatedAt,
    };
    setTools((prev) => ({ ...prev, mindmap: nextTool }));
    syncKeyToBackend('mindmap', { tool: nextTool }, updatedAt);
  }, [syncKeyToBackend]);

  const clearAllStudyState = useCallback(async () => {
    skipNextLocalWriteRef.current = true;
    clearLocalStudyState();
    try {
      await clearPersistedState();
      await clearAllMaterials();
    } catch {
      // Ignore if backend unavailable; local state is already reset.
    }
    setSavedMaterials([]);
    const firstFilename = documents[0]?.filename || '';
    setTools({
      summarizer: { ...createDefaultToolState(5), selectedFilename: firstFilename },
      quiz: { ...createDefaultToolState(5), selectedFilename: firstFilename },
      flashcards: { ...createDefaultToolState(5), selectedFilename: firstFilename },
      mindmap: { ...createDefaultToolState(5), selectedFilename: firstFilename },
      exam: { ...createDefaultToolState(5), selectedFilename: firstFilename },
    });
    setQuizUi({ quizId: '', answers: {}, submitted: false, score: null, error: '' });
    setQuizAttempts([]);
    setFlashcardUi({ index: 0, showAnswer: false });
    setExamUi(createDefaultExamUi(10));
    setSrsStats({
      totalCards: 0,
      dueCount: 0,
      newCount: 0,
      learningCount: 0,
      masteredCount: 0,
      reviewedToday: 0,
    });
    setTutor({ mode: 'general', selectedFilename: firstFilename, messages: [], draft: '', updatedAt: null });
    setTutorError('');
    setProfile({
      grade: 5,
      language: 'English',
      learningStyle: 'balanced',
      customPreferences: '',
      model: '',
      updatedAt: null,
    });
  }, [documents]);

  const value = useMemo(() => ({
    documents,
    isLoadingBooks,
    booksError,
    refreshBooks,
    profile,
    updateProfile,
    tools,
    generatingTools,
    setToolField,
    clearToolResult,
    generateStudyTool,
    quizUi,
    quizAttempts,
    selectQuizAnswer,
    submitQuiz,
    retryQuiz,
    openQuizAttempt,
    flashcardUi,
    updateFlashcardUi,
    examUi,
    updateExamUi,
    submitExamTest,
    retryExamTest,
    tutor,
    isSendingTutor,
    tutorError,
    setTutorField,
    sendTutorMessage,
    stopTutorStream,
    clearTutorChat,
    savedMaterials,
    isLoadingMaterials,
    refreshSavedMaterials,
    saveCurrentMaterial,
    deleteSavedMaterial,
    openSavedMaterial,
    updateMindMapNodeDetail,
    srsStats,
    setSrsStats,
    refreshSrsStats,
    clearAllStudyState,
  }), [
    documents,
    isLoadingBooks,
    booksError,
    refreshBooks,
    profile,
    updateProfile,
    tools,
    generatingTools,
    setToolField,
    clearToolResult,
    generateStudyTool,
    quizUi,
    quizAttempts,
    selectQuizAnswer,
    submitQuiz,
    retryQuiz,
    openQuizAttempt,
    flashcardUi,
    updateFlashcardUi,
    examUi,
    updateExamUi,
    submitExamTest,
    retryExamTest,
    tutor,
    isSendingTutor,
    tutorError,
    setTutorField,
    sendTutorMessage,
    stopTutorStream,
    clearTutorChat,
    savedMaterials,
    isLoadingMaterials,
    refreshSavedMaterials,
    saveCurrentMaterial,
    deleteSavedMaterial,
    openSavedMaterial,
    updateMindMapNodeDetail,
    srsStats,
    refreshSrsStats,
    clearAllStudyState,
  ]);

  return <StudyContext.Provider value={value}>{children}</StudyContext.Provider>;
}

export function useStudy() {
  const ctx = useContext(StudyContext);
  if (!ctx) {
    throw new Error('useStudy must be used within StudyProvider');
  }
  return ctx;
}
