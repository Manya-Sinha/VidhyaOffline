import { requestJson } from './http';

const LOCAL_STATE_KEY = 'vidhya-study-state-v1';

export function readLocalStudyState() {
  try {
    const raw = localStorage.getItem(LOCAL_STATE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === 'object' ? parsed : null;
  } catch {
    return null;
  }
}

export function writeLocalStudyState(state) {
  try {
    localStorage.setItem(LOCAL_STATE_KEY, JSON.stringify(state));
  } catch {
    // Ignore storage quota errors cleanly so the active session keeps working.
  }
}

export function clearLocalStudyState() {
  try {
    localStorage.removeItem(LOCAL_STATE_KEY);
  } catch {
    // Ignore storage errors.
  }
}

export async function fetchPersistedState() {
  return requestJson('/api/state');
}

export async function savePersistedState(key, data, updatedAt) {
  return requestJson(`/api/state/${encodeURIComponent(key)}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ data, updatedAt }),
  });
}

export async function saveQuizAttempt(attempt) {
  return requestJson('/api/quiz-attempts', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(attempt),
  });
}

export async function clearPersistedState(key = null) {
  const query = key ? `?${new URLSearchParams({ key }).toString()}` : '';
  return requestJson(`/api/state${query}`, { method: 'DELETE' });
}
