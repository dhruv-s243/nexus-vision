/**
 * API fetch wrapper for Nexus Vision.
 * Automatically sends session cookies, redirects on 401, and parses JSON error payloads.
 */
export const API_BASE = window.NEXUS_API_BASE || '';

export function buildUrl(path) {
  if (!path) return API_BASE;
  if (/^https?:\/\//i.test(path)) return path;
  return `${API_BASE}${path.startsWith('/') ? path : `/${path}`}`;
}

export async function apiFetch(url, opts = {}) {
  const { skipAuthRedirect = false, headers = {}, ...rest } = opts;
  const finalHeaders = { ...headers };

  if (
    rest.body &&
    typeof rest.body === 'string' &&
    !finalHeaders['Content-Type'] &&
    !finalHeaders['content-type']
  ) {
    finalHeaders['Content-Type'] = 'application/json';
  }

  const response = await fetch(buildUrl(url), {
    credentials: 'include',
    headers: finalHeaders,
    ...rest,
  });

  if (response.status === 401 && !skipAuthRedirect) {
    const isAuthPage =
      window.location.pathname.endsWith('/login.html') ||
      window.location.pathname.endsWith('/signup.html');
    if (!isAuthPage) {
      window.location.href = '/login.html';
    }
    throw new Error('Authentication required');
  }

  const contentType = response.headers.get('content-type') || '';
  let data = null;
  if (contentType.includes('application/json')) {
    data = await response.json();
  } else {
    const text = await response.text();
    data = text ? { message: text } : null;
  }

  if (!response.ok) {
    const msg =
      (data && (data.message || data.error)) || `Request failed (${response.status})`;
    const err = new Error(msg);
    err.status = response.status;
    err.data = data;
    throw err;
  }

  return data;
}
