import { requestJson } from './http';

export async function listMaterials() {
  const data = await requestJson('/api/materials');
  return data.materials || [];
}

export async function saveMaterialItem({ kind, title, sourceBook = '', topic = '', data }) {
  return requestJson('/api/materials', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ kind, title, sourceBook, topic, data }),
  });
}

export async function deleteMaterialItem(id) {
  return requestJson(`/api/materials/${id}`, { method: 'DELETE' });
}

export async function clearAllMaterials() {
  return requestJson('/api/materials', { method: 'DELETE' });
}

export async function downloadMaterialPdf({
  kind,
  title,
  sourceBook = '',
  topic = '',
  data,
  includeAnswers = true,
}) {
  let response;
  try {
    response = await fetch('/api/export/pdf', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        kind,
        title,
        sourceBook,
        topic,
        data,
        includeAnswers,
      }),
    });
  } catch (error) {
    throw new Error(`Could not reach the local backend: ${error.message}`);
  }

  if (!response.ok) {
    throw new Error(`PDF download failed (${response.status})`);
  }

  const blob = await response.blob();
  const disposition = response.headers.get('Content-Disposition') || '';
  const match = disposition.match(/filename="([^"]+)"/i);
  const filename = match?.[1] || `${title || kind}.pdf`;

  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}
