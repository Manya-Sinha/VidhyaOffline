export async function requestJson(url, options = {}) {
  let response;
  try {
    response = await fetch(url, options);
  } catch (error) {
    throw new Error(`Could not reach the local backend: ${error.message}`);
  }

  const data = await response.json();
  if (!response.ok) {
    const detail = typeof data.detail === 'string'
      ? data.detail
      : `Request failed (${response.status})`;
    throw new Error(detail);
  }
  return data;
}
