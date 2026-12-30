import { requestJson } from './http';
import { getLanguagePreference, recordActivity } from './preferences';

function buildEffectiveProfile(profile) {
  const language = profile?.language || getLanguagePreference();
  return {
    grade: Number(profile?.grade) || 5,
    language,
    learningStyle: profile?.learningStyle || 'balanced',
    customPreferences: profile?.customPreferences || '',
    model: profile?.model || '',
  };
}

export async function listAiModels() {
  return requestJson('/api/ai/models');
}

export async function askAi(
  message,
  activity = 'AI study session',
  kind = 'question',
  mode = 'general',
  profile = null,
  context = [],
  filename = null,
  action = '',
  retrievalQuery = ''
) {
  const effectiveProfile = buildEffectiveProfile(profile);

  const data = await requestJson('/api/ai/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      mode,
      message,
      filename,
      context,
      profile: effectiveProfile,
      action,
      retrievalQuery,
    }),
  });

  if (typeof data.answer !== 'string' || !data.answer.trim()) {
    throw new Error('The AI returned an empty response. Please try again.');
  }
  recordActivity(activity, kind);
  return data;
}

export async function streamAiChat({
  message,
  mode = 'general',
  profile = null,
  context = [],
  filename = null,
  action = '',
  retrievalQuery = '',
  activity = 'AI study session',
  kind = 'question',
  signal,
  onSources,
  onDelta,
}) {
  const effectiveProfile = buildEffectiveProfile(profile);
  let response;
  try {
    response = await fetch('/api/ai/chat/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal,
      body: JSON.stringify({
        mode,
        message,
        filename,
        context,
        profile: effectiveProfile,
        action,
        retrievalQuery,
      }),
    });
  } catch (error) {
    if (error?.name === 'AbortError') {
      throw error;
    }
    throw new Error(`Could not reach the local backend: ${error.message}`);
  }

  if (!response.ok) {
    const rawErr = await response.text();
    let detail = `Request failed (${response.status})`;
    try {
      const parsed = JSON.parse(rawErr);
      if (typeof parsed.detail === 'string') detail = parsed.detail;
    } catch {
      if (rawErr?.trim()) detail = rawErr.trim().slice(0, 200);
    }
    throw new Error(detail);
  }

  if (!response.body) {
    return askAi(message, activity, kind, mode, profile, context, filename, action, retrievalQuery);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let accumulated = '';
  let finalSources = [];

  const handleLine = (line) => {
    const trimmed = line.trim();
    if (!trimmed) return;
    let evt;
    try {
      evt = JSON.parse(trimmed);
    } catch {
      return;
    }
    if (evt.type === 'sources') {
      finalSources = Array.isArray(evt.sources) ? evt.sources : [];
      onSources?.(finalSources);
    } else if (evt.type === 'delta') {
      const delta = String(evt.delta || '');
      if (delta) {
        accumulated += delta;
        onDelta?.(accumulated, delta);
      }
    } else if (evt.type === 'done') {
      if (typeof evt.answer === 'string' && evt.answer.trim()) {
        accumulated = evt.answer;
      }
      if (Array.isArray(evt.sources)) {
        finalSources = evt.sources;
      }
    } else if (evt.type === 'error') {
      throw new Error(evt.detail || 'Local AI streaming failed.');
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split('\n');
    buffer = lines.pop() ?? '';
    for (const line of lines) {
      handleLine(line);
    }
  }
  if (buffer.trim()) {
    handleLine(buffer);
  }

  if (!accumulated.trim()) {
    throw new Error('The AI returned an empty response. Please try again.');
  }
  recordActivity(activity, kind);
  return { answer: accumulated, sources: finalSources };
}

export async function generateStudyEndpoint(
  endpoint,
  { filename, count = 5, topic = '', summaryType = 'chapter', excludeQuestions = [], profile = null },
  activity = 'Study material generated',
  kind = 'study'
) {
  const effectiveProfile = buildEffectiveProfile(profile);

  const data = await requestJson(endpoint, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      filename,
      count,
      topic,
      summaryType,
      excludeQuestions,
      profile: effectiveProfile,
    }),
  });
  recordActivity(activity, kind);
  return data;
}

export async function explainMindMapNode({
  filename = '',
  topic = '',
  nodeLabel,
  parentPath = [],
  nodeSummary = '',
  page = null,
  profile = null,
}) {
  const effectiveProfile = buildEffectiveProfile(profile);
  return requestJson('/api/study/mindmap/explain', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      filename,
      topic,
      nodeLabel,
      parentPath,
      nodeSummary,
      page,
      profile: effectiveProfile,
    }),
  });
}
