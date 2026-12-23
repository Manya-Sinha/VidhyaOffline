const ACTIVITY_KEY = 'vidhya-activity';
const LANGUAGE_KEY = 'vidhya-language';

export function getActivity() {
  const activity = JSON.parse(localStorage.getItem(ACTIVITY_KEY) || '[]');
  return Array.isArray(activity) ? activity : [];
}

export function recordActivity(label, kind = 'study') {
  const activity = getActivity();
  activity.unshift({ label, kind, createdAt: new Date().toISOString() });
  localStorage.setItem(ACTIVITY_KEY, JSON.stringify(activity.slice(0, 20)));
}

export function clearActivity() {
  localStorage.removeItem(ACTIVITY_KEY);
}

export function getLanguagePreference() {
  return localStorage.getItem(LANGUAGE_KEY) || 'English';
}

export function setLanguagePreference(language) {
  localStorage.setItem(LANGUAGE_KEY, language);
}

export function clearPreferences() {
  localStorage.removeItem(ACTIVITY_KEY);
  localStorage.removeItem(LANGUAGE_KEY);
}
