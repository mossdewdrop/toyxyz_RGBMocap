// HTTP helpers. Every call returns parsed JSON or throws an Error whose message
// is what the page shows, so the UI never invents its own wording for a failure.
window.RGB = window.RGB || {};

RGB.Api = (function () {
  "use strict";

  async function request(path, options) {
    const response = await fetch(path, options);
    const text = await response.text();
    let body = null;
    if (text) {
      try {
        body = JSON.parse(text);
      } catch (problem) {
        body = null;
      }
    }
    if (!response.ok) {
      const message = body && body.error ? body.error : `HTTP ${response.status}`;
      const error = new Error(message);
      error.status = response.status;
      error.body = body;
      // A failure the server can name carries an i18n key and its placeholders;
      // `localize` prefers that wording over the English fallback.
      error.code = body && body.code ? String(body.code) : "";
      error.params = (body && body.params) || {};
      throw error;
    }
    return body;
  }

  // The wording for a failure: the translated key when the server sent one the
  // active locale knows, and otherwise the server's own text.
  function localize(problem) {
    const key = problem && problem.code;
    if (!key || !RGB.I18n || !RGB.I18n.has(key)) return problem ? problem.message : "";
    return RGB.I18n.t(key, problem.params);
  }

  return {
    get: (path) => request(path, {headers: {Accept: "application/json"}}),
    post: (path, body) => request(path, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(body === undefined ? {} : body),
    }),
    del: (path) => request(path, {method: "DELETE"}),
    upload: (path, blob) => request(path, {
      method: "POST",
      headers: {"Content-Type": "application/octet-stream"},
      body: blob,
    }),
    raw: request,
    localize,
    projectPath(id) {
      return `/api/projects/${encodeURIComponent(id)}`;
    },
  };
})();
