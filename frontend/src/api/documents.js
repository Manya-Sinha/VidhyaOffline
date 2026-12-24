import { requestJson } from './http';

export async function getDocuments() {
  const data = await requestJson('/api/documents');
  return data.documents;
}

export async function getDocumentText(filename) {
  const query = new URLSearchParams({ filename });
  return requestJson(`/api/documents/text?${query.toString()}`);
}

export async function getBookSections(filename) {
  const query = new URLSearchParams({ filename });
  const data = await requestJson(`/api/study/sections?${query.toString()}`);
  return Array.isArray(data.sections) ? data.sections : [];
}

export async function uploadDocument(file) {
  const form = new FormData();
  form.append('file', file);
  return requestJson('/api/documents/upload', { method: 'POST', body: form });
}

export async function deleteDocument(filename) {
  const query = new URLSearchParams({ filename });
  return requestJson(`/api/documents?${query.toString()}`, { method: 'DELETE' });
}

export async function deleteAllDocuments() {
  return requestJson('/api/documents', { method: 'DELETE' });
}
