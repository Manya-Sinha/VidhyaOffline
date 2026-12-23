import { requestJson } from './http';
import { getLanguagePreference, recordActivity } from './preferences';

export async function askAi(
  message,
  activity = 'AI study session',
  kind = 'question',
  mode = 'general',
  profile = null,
  context = [],
  filename = null
) {
  const language = profile?.language || getLanguagePreference();
  const effectiveProfile = {
    grade: Number(profile?.grade) || 5,
    language,
    learningStyle: profile?.learningStyle || 'balanced',
    customPreferences: profile?.customPreferences || '',
  };

  const data = await requestJson('/api/ai/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      mode,
      message,
      filename,
      context,
      profile: effectiveProfile,
    }),
  });

  if (typeof data.answer !== 'string' || !data.answer.trim()) {
    throw new Error('The AI returned an empty response. Please try again.');
  }
  recordActivity(activity, kind);
  return data;
}

export async function generateStudyEndpoint(
  endpoint,
  { filename, count = 5, topic = '', summaryType = 'chapter', excludeQuestions = [], profile = null },
  activity = 'Study material generated',
  kind = 'study'
) {
  const language = profile?.language || getLanguagePreference();
  const effectiveProfile = {
    grade: Number(profile?.grade) || 5,
    language,
    learningStyle: profile?.learningStyle || 'balanced',
    customPreferences: profile?.customPreferences || '',
  };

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
