import { requestJson } from './http';

export async function getLearningProgress() {
  return requestJson('/api/progress');
}
