import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from 'react';
import { askAi, generateStudyEndpoint } from '../api/ai';
import { getDocuments, getDocumentText } from '../api/documents';
import {
  clearAllMaterials,
  deleteMaterialItem,
  listMaterials,
  saveMaterialItem,
} from '../api/materials';
import { getLanguagePreference, setLanguagePreference } from '../api/preferences';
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

function createInitialPersistedData() {
  const saved = readLocalStudyState() || {};
  const savedProfile = saved.profile || {};
  return {
    profile: {
      grade: Number(savedProfile.grade) >= 1 && Number(savedProfile.grade) <= 12 ? Number(savedProfile.grade) : 5,
      language: savedProfile.language || getLanguagePreference(),
      learningStyle: savedProfile.learningStyle || 'balanced',
      customPreferences: typeof savedProfile.customPreferences === 'string' ? savedProfile.customPreferences : '',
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
    tutor: {
      mode: saved.tutor?.mode === 'textbook' ? 'textbook' : 'general',
      selectedFilename: saved.tutor?.selectedFilename || '',
      messages: Array.isArray(saved.tutor?.messages) ? saved.tutor.messages : [],
      draft: typeof saved.tutor?.draft === 'string' ? saved.tutor.draft : '',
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
  });

  const [quizUi, setQuizUi] = useState(initialRef.current.quizUi);
  const [quizAttempts, setQuizAttempts] = useState(initialRef.current.quizAttempts);
  const [flashcardUi, setFlashcardUi] = useState(initialRef.current.flashcardUi);

  const [tutor, setTutor] = useState(initialRef.current.tutor);
  const [isSendingTutor, setIsSendingTutor] = useState(false);
  const [tutorError, setTutorError] = useState('');
  const [savedMaterials, setSavedMaterials] = useState([]);
  const [isLoadingMaterials, setIsLoadingMaterials] = useState(true);

  // Debounce mirroring persisted slices into localStorage so typing stays responsive.
  useEffect(() => {
    const timer = setTimeout(() => {
      writeLocalStudyState({
        profile,
        tools,
        quizUi,
        quizAttempts,
        flashcardUi,
        tutor,
      });
    }, 200);
    return () => clearTimeout(timer);
  }, [profile, tools, quizUi, quizAttempts, flashcardUi, tutor]);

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
      for (const key of ['summarizer', 'quiz', 'flashcards']) {
        const current = prev[key].selectedFilename;
        const valid = current && books.some((book) => book.filename === current);
        if (!valid && firstFilename !== current) {
          next[key] = { ...prev[key], selectedFilename: firstFilename };
          changed = true;
        }
      }
      return changed ? next : prev;
    });
    setTutor((prev) => {
      const valid = prev.selectedFilename && books.some((book) => book.filename === prev.selectedFilename);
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

  // Hydrate from backend SQLite on startup and reconcile with localStorage by updatedAt.
  useEffect(() => {
    refreshBooks();
    refreshSavedMaterials();
    let active = true;
    fetchPersistedState()
      .then((remote) => {
        if (!active || !remote?.states) return;
        const remoteStates = remote.states;

        setTools((prev) => {
          const next = { ...prev };
          let changed = false;
          for (const key of ['summarizer', 'quiz', 'flashcards']) {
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

        const remoteTutorEntry = remoteStates.tutor;
        if (remoteTutorEntry?.data) {
          setTutor((prev) => {
            const localCount = prev.messages?.length || 0;
            const remoteCount = remoteTutorEntry.data.messages?.length || 0;
            if (localCount === 0 && remoteCount > 0) {
              return { ...prev, ...remoteTutorEntry.data };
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
    setTools((prev) => {
      const updated = {
        ...prev[toolKey],
        viewMode: 'form',
        result: null,
        sourceNote: '',
        generatedFrom: '',
        error: '',
        updatedAt,
      };
      syncKeyToBackend(
        toolKey,
        toolKey === 'quiz'
          ? { tool: updated, quizUi: { quizId: '', answers: {}, submitted: false, score: null } }
          : toolKey === 'flashcards'
            ? { tool: updated, flashcardUi: { index: 0, showAnswer: false } }
            : { tool: updated },
        updatedAt
      );
      return { ...prev, [toolKey]: updated };
    });

    if (toolKey === 'quiz') {
      setQuizUi({ quizId: '', answers: {}, submitted: false, score: null, error: '' });
    } else if (toolKey === 'flashcards') {
      setFlashcardUi({ index: 0, showAnswer: false });
    }
  }, [syncKeyToBackend]);

  const generateStudyTool = useCallback(async (
    toolKey,
    { endpoint, promptBuilder, activity, activityKind, aiMode = 'general', parseResult }
  ) => {
    const currentTool = tools[toolKey];
    const filename = currentTool?.selectedFilename;
    const count = currentTool?.count || 5;
    const topic = currentTool?.topic || '';
    const summaryType = currentTool?.summaryType || 'chapter';

    if (!filename) {
      setTools((prev) => ({
        ...prev,
        [toolKey]: {
          ...prev[toolKey],
          error: 'Upload a PDF in My Books before using this tool.',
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
          { filename, count, topic, summaryType, excludeQuestions, profile },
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
  }, [profile, syncKeyToBackend, tools]);

  const selectQuizAnswer = useCallback((questionIndex, optionIndex) => {
    setQuizUi((prev) => {
      if (prev.submitted) return prev;
      const nextQuizUi = {
        ...prev,
        answers: { ...prev.answers, [questionIndex]: optionIndex },
        error: '',
      };
      const updatedAt = new Date().toISOString();
      syncKeyToBackend('quiz', { tool: tools.quiz, quizUi: nextQuizUi }, updatedAt);
      return nextQuizUi;
    });
  }, [syncKeyToBackend, tools.quiz]);

  const submitQuiz = useCallback(async () => {
    const questions = tools.quiz?.result?.questions || [];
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
    syncKeyToBackend('quiz', { tool: tools.quiz, quizUi: nextQuizUi }, updatedAt);

    const attemptPayload = {
      quizId: quizUi.quizId || makeQuizId(),
      filename: tools.quiz.generatedFrom || tools.quiz.selectedFilename || 'Unknown book',
      topic: tools.quiz.topic || tools.quiz.result?.topic || '',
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
  }, [quizUi, syncKeyToBackend, tools.quiz]);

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
    syncKeyToBackend('quiz', { tool: tools.quiz, quizUi: nextQuizUi }, updatedAt);
  }, [quizUi.quizId, syncKeyToBackend, tools.quiz]);

  const openQuizAttempt = useCallback((attempt) => {
    if (!attempt || !Array.isArray(attempt.questions) || !attempt.questions.length) return;
    const updatedAt = new Date().toISOString();
    const restoredAnswers = {};
    for (const [k, v] of Object.entries(attempt.answers || {})) {
      restoredAnswers[Number(k)] = v;
    }
    const updatedTool = {
      ...tools.quiz,
      selectedFilename: attempt.filename || tools.quiz.selectedFilename,
      topic: attempt.topic || '',
      count: attempt.questions.length,
      viewMode: 'result',
      result: {
        questions: attempt.questions,
        topic: attempt.topic || '',
      },
      sourceNote: `Reviewing saved attempt from ${new Date(attempt.createdAt).toLocaleString()}.`,
      generatedFrom: attempt.filename || tools.quiz.generatedFrom,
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
  }, [syncKeyToBackend, tools.quiz]);

  const updateFlashcardUi = useCallback((updater) => {
    setFlashcardUi((prev) => {
      const next = typeof updater === 'function' ? updater(prev) : { ...prev, ...updater };
      const updatedAt = tools.flashcards?.updatedAt || new Date().toISOString();
      syncKeyToBackend('flashcards', { tool: tools.flashcards, flashcardUi: next }, updatedAt);
      return next;
    });
  }, [syncKeyToBackend, tools.flashcards]);

  const setTutorField = useCallback((field, value) => {
    setTutor((prev) => {
      const next = { ...prev, [field]: value };
      if (field === 'mode' || field === 'selectedFilename') {
        syncKeyToBackend('tutor', next, new Date().toISOString());
      }
      return next;
    });
  }, [syncKeyToBackend]);

  const sendTutorMessage = useCallback(async (rawQuestion) => {
    const question = (rawQuestion ?? tutor.draft).trim();
    if (!question || isSendingTutor) return;

    if (tutor.mode === 'textbook' && documents.length === 0) {
      setTutorError('Upload a PDF textbook in My Books before asking in Textbook mode.');
      return;
    }

    const activeFilename = tutor.mode === 'textbook'
      ? (tutor.selectedFilename || documents[0]?.filename || 'all')
      : null;

    const userMsg = {
      role: 'user',
      content: question,
      mode: tutor.mode,
      filename: activeFilename,
      createdAt: new Date().toISOString(),
    };
    const optimisticMessages = [...tutor.messages, userMsg];
    setTutor((prev) => ({
      ...prev,
      messages: optimisticMessages,
      draft: '',
    }));
    setTutorError('');
    setIsSendingTutor(true);

    try {
      const aiResponse = await askAi(
        question,
        tutor.mode === 'textbook' ? `Textbook question (${activeFilename})` : 'AI Tutor question',
        'question',
        tutor.mode,
        profile,
        [],
        activeFilename
      );
      const assistantMsg = {
        role: 'assistant',
        content: aiResponse.answer,
        sources: aiResponse.sources || [],
        mode: tutor.mode,
        filename: activeFilename,
        createdAt: new Date().toISOString(),
      };
      setTutor((prev) => {
        const nextTutor = {
          ...prev,
          messages: [...prev.messages, assistantMsg],
        };
        syncKeyToBackend('tutor', nextTutor, assistantMsg.createdAt);
        return nextTutor;
      });
    } catch (requestError) {
      setTutorError(requestError.message);
      syncKeyToBackend('tutor', { ...tutor, messages: optimisticMessages, draft: '' }, new Date().toISOString());
    } finally {
      setIsSendingTutor(false);
    }
  }, [documents, isSendingTutor, profile, syncKeyToBackend, tutor]);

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
    setTutor((prev) => {
      const next = { ...prev, messages: [], draft: '' };
      syncKeyToBackend('tutor', next, updatedAt);
      return next;
    });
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
      setTutor((prev) => {
        const next = {
          ...prev,
          mode: material.data?.mode || prev.mode,
          selectedFilename: material.sourceBook && material.sourceBook !== 'General Tutor'
            ? material.sourceBook
            : prev.selectedFilename,
          messages: msgs,
          draft: '',
        };
        syncKeyToBackend('tutor', next, updatedAt);
        return next;
      });
      return '/ai-tutor';
    }

    const toolMap = {
      summary: 'summarizer',
      quiz: 'quiz',
      flashcards: 'flashcards',
    };
    const toolKey = toolMap[material.kind];
    if (!toolKey) return '/dashboard';

    setTools((prev) => {
      const updatedTool = {
        ...prev[toolKey],
        selectedFilename: material.sourceBook || prev[toolKey].selectedFilename,
        topic: material.topic || '',
        viewMode: 'result',
        result: material.data,
        sourceNote: `Opened from Saved Materials (${new Date(material.createdAt).toLocaleDateString()}).`,
        generatedFrom: material.sourceBook || prev[toolKey].generatedFrom,
        error: '',
        updatedAt,
      };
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
      } else {
        syncKeyToBackend(toolKey, { tool: updatedTool }, updatedAt);
      }
      return { ...prev, [toolKey]: updatedTool };
    });

    if (toolKey === 'summarizer') return '/summarizer';
    if (toolKey === 'quiz') return '/quiz-generator';
    return '/flashcards';
  }, [syncKeyToBackend]);

  const clearAllStudyState = useCallback(async () => {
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
    });
    setQuizUi({ quizId: '', answers: {}, submitted: false, score: null, error: '' });
    setQuizAttempts([]);
    setFlashcardUi({ index: 0, showAnswer: false });
    setTutor({ mode: 'general', selectedFilename: firstFilename, messages: [], draft: '' });
    setTutorError('');
    setProfile({
      grade: 5,
      language: 'English',
      learningStyle: 'balanced',
      customPreferences: '',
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
    tutor,
    isSendingTutor,
    tutorError,
    setTutorField,
    sendTutorMessage,
    clearTutorChat,
    savedMaterials,
    isLoadingMaterials,
    refreshSavedMaterials,
    saveCurrentMaterial,
    deleteSavedMaterial,
    openSavedMaterial,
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
    tutor,
    isSendingTutor,
    tutorError,
    setTutorField,
    sendTutorMessage,
    clearTutorChat,
    savedMaterials,
    isLoadingMaterials,
    refreshSavedMaterials,
    saveCurrentMaterial,
    deleteSavedMaterial,
    openSavedMaterial,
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
