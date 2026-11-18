// Translations for the workspace.
//
// One flat dictionary per locale, registered by `web/lang/<code>.js`. Keys are
// dotted names (`menu.file.openVideo`); English is the fallback, and any key an
// active locale lacks is reported by `missing()` so the checks can fail on it.
window.RGB = window.RGB || {};

RGB.I18n = (function () {
  "use strict";
  const dicts = {};
  const missing = new Set();
  const LANGUAGES = [
    {code: "en", label: "English"},
    {code: "zh", label: "中文"},
    {code: "ja", label: "日本語"},
    {code: "ko", label: "한국어"},
    {code: "it", label: "Italiano"},
    {code: "de", label: "Deutsch"},
    {code: "fr", label: "Français"},
    {code: "es", label: "Español"},
  ];
  let active = "en";

  function register(code, dictionary) {
    dicts[code] = dictionary || {};
  }

  function detect() {
    const query = new URLSearchParams(location.search).get("lang");
    if (query) {
      const base = query.toLowerCase().split("-")[0];
      if (dicts[base]) return base;
    }
    try {
      const saved = localStorage.getItem("rgbLang");
      if (saved && dicts[saved]) return saved;
    } catch (problem) {
      // Private mode: fall through to the system language.
    }
    const prefs = navigator.languages && navigator.languages.length
      ? navigator.languages
      : [navigator.language || "en"];
    for (const pref of prefs) {
      const base = String(pref).toLowerCase().split("-")[0];
      if (dicts[base]) return base;
    }
    return "en";
  }

  function t(key, params) {
    const dictionary = dicts[active] || {};
    let text = dictionary[key];
    if (text === undefined) text = (dicts.en || {})[key];
    if (text === undefined) {
      if (active !== "en") missing.add(key);
      return key;
    }
    if (params) {
      text = text.replace(/\{(\w+)\}/g, (whole, name) =>
        (name in params ? String(params[name]) : whole));
    }
    return text;
  }

  // Whether the active locale, or the English fallback, actually has a key: a
  // server-sent key is only used when it does.
  function has(key) {
    const dictionary = dicts[active] || {};
    return dictionary[key] !== undefined || (dicts.en || {})[key] !== undefined;
  }

  // Static chrome: `data-i18n`, `-title`, `-placeholder` and `-note`.
  function apply(root) {
    const scope = root || document;
    for (const element of scope.querySelectorAll("[data-i18n]"))
      element.textContent = t(element.dataset.i18n);
    for (const element of scope.querySelectorAll("[data-i18n-title]"))
      element.title = t(element.dataset.i18nTitle);
    for (const element of scope.querySelectorAll("[data-i18n-placeholder]"))
      element.placeholder = t(element.dataset.i18nPlaceholder);
    for (const element of scope.querySelectorAll("[data-i18n-note]")) {
      // The note is both the stored explanation and the tooltip of the disabled
      // control; re-applying it keeps the tooltip in the new language.
      const note = t(element.dataset.i18nNote);
      element.dataset.note = note;
      element.title = note;
    }
  }

  function setLanguage(code) {
    if (!dicts[code]) return false;
    active = code;
    try {
      localStorage.setItem("rgbLang", code);
    } catch (problem) {
      // Persisting is a nicety, not a requirement.
    }
    document.documentElement.lang = code;
    apply(document);
    document.dispatchEvent(new CustomEvent("languagechange", {detail: {code}}));
    return true;
  }

  function languages() {
    return LANGUAGES.filter((entry) => dicts[entry.code]);
  }

  function init() {
    active = detect();
    document.documentElement.lang = active;
  }

  return {
    register,
    t,
    has,
    apply,
    setLanguage,
    languages,
    current: () => active,
    missing: () => Array.from(missing),
    init,
    detect,
  };
})();
