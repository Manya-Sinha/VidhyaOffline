export async function requestJson(url, options = {}) {
  let response;
  try {
    response = await fetch(url, options);
  } catch (error) {
    throw new Error(`Could not reach the local backend: ${error.message}`);
  }

  const rawText = await response.text();
  let data = null;
  if (rawText) {
    try {
      data = JSON.parse(rawText);
    } catch {
      data = null;
    }
  }

  if (!response.ok) {
    const detail = data && typeof data.detail === 'string'
      ? data.detail
      : rawText?.trim().slice(0, 200) || `Request failed (${response.status})`;
    throw new Error(detail);
  }
  return data ?? {};
}
