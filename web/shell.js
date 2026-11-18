// Workspace chrome: menus, splitter drags, dialogs, status line and console.
//
// Other modules talk to it through `RGB.Shell`; it never fetches project data
// itself except the log tail and the health badge.
window.RGB = window.RGB || {};

RGB.Shell = (function () {
  "use strict";
  const t = (key, params) => RGB.I18n.t(key, params);
  const state = {
    project: null,
    job: null,
    gpu: null,
    logTimer: 0,
    languageMenu: null,
    dialogs: [],
  };
  const status = document.getElementById("status");
  const taskInfo = document.getElementById("task-info");
  const progressBar = document.getElementById("progress-bar");
  const consoleToggle = document.getElementById("console-toggle");
  const consolePanel = document.getElementById("console");
  const projectTitle = document.getElementById("project-title");
  const gpuStatus = document.getElementById("gpu-status");
  const dialogsRoot = document.getElementById("dialogs");

  // --- status -----------------------------------------------------------------
  function setStatus(message, kind, params) {
    const text = message && message.indexOf(".") > 0 && !message.includes(" ")
      ? t(message, params)
      : message;
    status.textContent = text;
    status.className = "status" + (kind ? " " + kind : "");
  }

  function setTask(text) {
    taskInfo.textContent = text || "";
  }

  function setProgress(fraction) {
    if (fraction === null || fraction === undefined) {
      progressBar.style.width = "0%";
      progressBar.dataset.mode = "";
      return;
    }
    progressBar.style.width = `${Math.max(0, Math.min(1, fraction)) * 100}%`;
    progressBar.dataset.mode = "value";
  }

  function setProjectTitle(text) {
    projectTitle.textContent = text;
    projectTitle.classList.toggle("muted", !text);
  }

  function setGpu(info) {
    state.gpu = info || null;
    if (!info) {
      gpuStatus.textContent = "";
      return;
    }
    const gib = (mb) => `${(Number(mb) / 1024).toFixed(2)} GB`;
    gpuStatus.textContent = `${gib(info.free_mb)} / ${gib(info.total_mb)}`;
    gpuStatus.title = info.name || "";
  }

  // --- console ----------------------------------------------------------------
  async function refreshLog() {
    if (consolePanel.hidden) return;
    if (!state.project) {
      consolePanel.textContent = t("footer.logEmpty");
      return;
    }
    try {
      const body = await RGB.Api.get(
        `${RGB.Api.projectPath(state.project)}/log?lines=120`);
      const lines = body && body.lines ? body.lines : [];
      consolePanel.textContent = lines.length ? lines.join("\n") : t("footer.logEmpty");
      consolePanel.scrollTop = consolePanel.scrollHeight;
    } catch (problem) {
      consolePanel.textContent = t("message.error", {message: problem.message});
    }
  }

  function startLogTimer() {
    if (state.logTimer) return;
    state.logTimer = setInterval(refreshLog, 1500);
  }

  function stopLogTimer() {
    if (!state.logTimer) return;
    clearInterval(state.logTimer);
    state.logTimer = 0;
  }

  consoleToggle.addEventListener("change", () => {
    consolePanel.hidden = !consoleToggle.checked;
    if (consoleToggle.checked) {
      startLogTimer();
      refreshLog();
    } else {
      stopLogTimer();
    }
  });

  // --- menus ------------------------------------------------------------------
  const menuButtons = Array.from(document.querySelectorAll(".menu-button"));
  const menuPanels = Array.from(document.querySelectorAll(".menu-panel"));

  function closeMenus() {
    for (const panel of menuPanels) panel.hidden = true;
    for (const button of menuButtons) button.classList.remove("open");
  }

  function openMenu(name) {
    closeMenus();
    const panel = document.getElementById(`menu-${name}`);
    const button = document.getElementById(`menu-${name}-button`);
    if (!panel || !button) return;
    panel.hidden = false;
    button.classList.add("open");
  }

  for (const button of menuButtons) {
    button.addEventListener("click", (event) => {
      event.stopPropagation();
      const panel = document.getElementById(`menu-${button.dataset.menu}`);
      if (panel && !panel.hidden) closeMenus();
      else openMenu(button.dataset.menu);
    });
    button.addEventListener("pointerenter", () => {
      if (menuPanels.some((panel) => !panel.hidden)) openMenu(button.dataset.menu);
    });
  }
  document.addEventListener("click", closeMenus);
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") closeMenus();
  });

  // --- language ---------------------------------------------------------------
  function buildLanguageMenu() {
    const host = document.getElementById("language-menu");
    host.replaceChildren();
    const current = RGB.I18n.current();
    for (const entry of RGB.I18n.languages()) {
      const button = document.createElement("button");
      button.className = "menu-item" + (entry.code === current ? " selected" : "");
      button.textContent = entry.label;
      button.dataset.lang = entry.code;
      button.addEventListener("click", (event) => {
        event.stopPropagation();
        RGB.I18n.setLanguage(entry.code);
        closeMenus();
      });
      host.appendChild(button);
    }
  }

  // --- dialogs ----------------------------------------------------------------
  function dialogShell(titleKey, params) {
    const overlay = document.createElement("div");
    overlay.className = "dialog-overlay";
    const box = document.createElement("div");
    box.className = "dialog";
    const head = document.createElement("div");
    head.className = "dialog-head";
    const title = document.createElement("span");
    title.className = "dialog-title";
    title.textContent = t(titleKey, params);
    head.appendChild(title);
    const body = document.createElement("div");
    body.className = "dialog-body";
    const foot = document.createElement("div");
    foot.className = "dialog-foot";
    box.append(head, body, foot);
    overlay.appendChild(box);
    overlay.addEventListener("mousedown", (event) => {
      if (event.target === overlay) close();
    });
    dialogsRoot.appendChild(overlay);
    function close() {
      const index = state.dialogs.findIndex((entry) => entry.overlay === overlay);
      if (index >= 0) state.dialogs.splice(index, 1);
      overlay.remove();
    }
    return {overlay, head, title, body, foot, close, titleKey, params};
  }

  // `spec.render(body, api)` is re-run on a language change, so dialogs translate
  // themselves instead of being rebuilt by their callers.
  function openDialog(spec) {
    const shell = dialogShell(spec.titleKey, spec.params);
    // Handlers read the form back out of the rendered body, so the dialog's own
    // element is part of the api they are handed.
    const api = {close: shell.close, overlay: shell.overlay, body: shell.body,
                 setTitle: (key, params) => {
      shell.title.textContent = t(key, params);
    }};
    const entry = {overlay: shell.overlay, shell, spec, api};
    state.dialogs.push(entry);
    const render = () => {
      shell.body.replaceChildren();
      shell.foot.replaceChildren();
      shell.title.textContent = t(shell.titleKey, shell.params);
      spec.render(shell.body, api);
      for (const buttonSpec of spec.buttons || [{labelKey: "dialog.close"}]) {
        const button = document.createElement("button");
        button.className = "button" + (buttonSpec.primary ? " primary" : "");
        button.textContent = t(buttonSpec.labelKey, buttonSpec.params);
        button.addEventListener("click", () => {
          if (buttonSpec.onClick) buttonSpec.onClick(api);
          else shell.close();
        });
        shell.foot.appendChild(button);
      }
    };
    entry.render = render;
    render();
    return api;
  }

  function rerenderDialogs() {
    for (const entry of state.dialogs.slice()) entry.render();
  }

  function confirmDialog(titleKey, messageKey, params) {
    return new Promise((resolve) => {
      openDialog({
        titleKey,
        params,
        render(body) {
          const text = document.createElement("p");
          text.className = "dialog-text";
          text.textContent = t(messageKey, params);
          body.appendChild(text);
        },
        buttons: [
          {labelKey: "dialog.cancel", onClick: (api) => { api.close(); resolve(false); }},
          {labelKey: "dialog.ok", primary: true,
           onClick: (api) => { api.close(); resolve(true); }},
        ],
      });
    });
  }

  function promptDialog(titleKey, labelKey, value) {
    return new Promise((resolve) => {
      openDialog({
        titleKey,
        render(body) {
          const row = document.createElement("label");
          row.className = "side-row";
          const label = document.createElement("span");
          label.textContent = t(labelKey);
          const input = document.createElement("input");
          input.className = "wide";
          input.type = "text";
          input.value = value || "";
          row.append(label, input);
          body.appendChild(row);
          setTimeout(() => input.focus(), 0);
          body.dataset.value = "";
          body.addEventListener("input", () => { body.dataset.value = input.value; });
          body.read = () => input.value;
          input.addEventListener("keydown", (event) => {
            if (event.key === "Enter") {
              body.dataset.confirmed = "1";
              const ok = Array.from(document.querySelectorAll(".dialog-foot .button.primary")).pop();
              if (ok) ok.click();
            }
          });
        },
        buttons: [
          {labelKey: "dialog.cancel", onClick: (api) => { api.close(); resolve(null); }},
          {labelKey: "dialog.ok", primary: true, onClick: (api) => {
            const read = api.body.read;
            const typed = typeof read === "function" ? read() : null;
            api.close();
            resolve(typed === null ? value || "" : typed);
          }},
        ],
      });
    });
  }

  // --- splitters --------------------------------------------------------------
  // The layout mirrors the original: [460, 650] for the two editors, [650, 150]
  // for editors over the timeline, and a 300 px sidebar inside [1120, 260].
  const SPLITS = {
    outer: {container: document.getElementById("split-outer"), a: 1120, b: 300,
            axis: "x", first: "split-main", second: "sidebar", min: 235, max: 520},
    main: {container: document.getElementById("split-main"), a: 650, b: 260,
           axis: "y", first: "split-inner", second: "panel-timeline", min: 160, max: 700},
    inner: {container: document.getElementById("split-inner"), a: 460, b: 650,
            axis: "x", first: "panel-clip", second: "panel-viewport", min: 220, max: 1200},
  };

  function applySplit(name, size) {
    const split = SPLITS[name];
    if (!split) return;
    const element = split.container;
    if (split.axis === "x") element.style.gridTemplateColumns = `1fr 6px ${size}px`;
    else element.style.gridTemplateRows = `1fr 6px ${size}px`;
    if (name === "inner") {
      // The inner splitter fixes the clip width and lets the viewport take the rest.
      element.style.gridTemplateColumns = `${size}px 6px 1fr`;
    }
    element.dataset.size = String(size);
  }

  // The panels keep the sizes the user dragged, but a smaller window must not
  // leave the viewport or the timeline squeezed to nothing.
  function clampSplits() {
    const outer = document.getElementById("split-outer");
    if (outer && outer.clientWidth) {
      const size = Number(outer.dataset.size || SPLITS.outer.b);
      const limit = Math.min(SPLITS.outer.max,
                             Math.max(SPLITS.outer.min, outer.clientWidth - 480));
      if (size > limit) applySplit("outer", Math.round(limit));
    }
    const main = document.getElementById("split-main");
    if (main && main.clientHeight) {
      const size = Number(main.dataset.size || SPLITS.main.b);
      const limit = Math.min(SPLITS.main.max,
                             Math.max(SPLITS.main.min, main.clientHeight - 240));
      if (size > limit) applySplit("main", Math.round(limit));
    }
    const inner = document.getElementById("split-inner");
    if (inner && inner.clientWidth) {
      const size = Number(inner.dataset.size || SPLITS.inner.a);
      const limit = Math.min(SPLITS.inner.max,
                             Math.max(SPLITS.inner.min, inner.clientWidth - 260));
      if (size > limit) applySplit("inner", Math.round(limit));
    }
  }

  function initSplitters() {
    // Defaults follow the window so a small one still shows all three panels.
    const width = window.innerWidth || 1280;
    const sidebar = Math.max(SPLITS.outer.min, Math.min(300, width - 520));
    applySplit("outer", Math.round(sidebar));
    applySplit("main", 260);
    const mainWidth = Math.max(420, width - sidebar - 6);
    const clip = Math.max(SPLITS.inner.min, Math.min(460, mainWidth - 240));
    applySplit("inner", Math.round(clip));
    window.addEventListener("resize", clampSplits);
    for (const handle of document.querySelectorAll(".splitter")) {
      const name = handle.dataset.split;
      const split = SPLITS[name];
      if (!split) continue;
      handle.addEventListener("pointerdown", (event) => {
        event.preventDefault();
        handle.setPointerCapture(event.pointerId);
        const start = split.axis === "x" ? event.clientX : event.clientY;
        const begin = Number(split.container.dataset.size || 300);
        const reverse = name !== "inner";  // inner: dragging right grows the clip
        const move = (moveEvent) => {
          const now = split.axis === "x" ? moveEvent.clientX : moveEvent.clientY;
          const delta = (now - start) * (reverse ? -1 : 1);
          const size = Math.max(140, Math.min(split.max, begin + delta));
          applySplit(name, Math.round(size));
        };
        const up = () => {
          window.removeEventListener("pointermove", move);
          window.removeEventListener("pointerup", up);
        };
        window.addEventListener("pointermove", move);
        window.addEventListener("pointerup", up);
      });
    }
  }

  // --- video upload -----------------------------------------------------------
  function slugFor(name) {
    const base = String(name || "clip").replace(/\.[^.]+$/, "").toLowerCase();
    const slug = base.replace(/[^a-z0-9_-]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 48);
    return slug || "clip";
  }

  const VIDEO_TYPES = ["video/", "application/mp4"];
  const VIDEO_EXTENSIONS = [".mp4", ".mov", ".m4v"];

  function looksLikeVideo(file) {
    const type = (file.type || "").toLowerCase();
    if (VIDEO_TYPES.some((prefix) => type.startsWith(prefix))) return true;
    const name = (file.name || "").toLowerCase();
    return VIDEO_EXTENSIONS.some((suffix) => name.endsWith(suffix));
  }

  // A second drop of the same file must not fail: the slug gets a suffix until
  // the server accepts it.
  async function uploadVideo(file, attempt) {
    if (!file) return null;
    if (!looksLikeVideo(file)) {
      setStatus("message.notVideo", "bad", {name: file.name});
      return null;
    }
    const round = attempt || 1;
    setStatus("message.uploading", "", {name: file.name});
    setProgress(0.1);
    try {
      const base = slugFor(file.name);
      const slug = round === 1 ? base : `${base}-${round}`;
      const body = await RGB.Api.upload(
        `/api/projects?name=${encodeURIComponent(slug)}&source=${encodeURIComponent(file.name)}`,
        file);
      setProgress(null);
      const message = t("message.uploaded", {id: body.id, frames: body.frames});
      setStatus(message, "ok");
      if (RGB.App && RGB.App.openProject) {
        // Opening the fresh project has no motion yet, which would replace the
        // upload result with "run the reconstruction"; keep the upload message.
        await RGB.App.openProject(body.id);
        setStatus(message, "ok");
      }
      return body;
    } catch (problem) {
      if (problem.status === 409 && round < 20) return uploadVideo(file, round + 1);
      setProgress(null);
      setStatus("message.uploadFailed", "bad", {message: RGB.Api.localize(problem)});
      return null;
    }
  }

  // --- init -------------------------------------------------------------------
  function init() {
    RGB.I18n.init();
    RGB.I18n.apply(document);
    buildLanguageMenu();
    initSplitters();
    document.addEventListener("languagechange", () => {
      RGB.I18n.apply(document);
      buildLanguageMenu();
      rerenderDialogs();
      if (RGB.Sidebar && RGB.Sidebar.refreshLabels) RGB.Sidebar.refreshLabels();
      if (RGB.People && RGB.People.refreshLabels) RGB.People.refreshLabels();
      if (RGB.Timeline && RGB.Timeline.repaint) RGB.Timeline.repaint();
      if (RGB.App && RGB.App.refreshStatus) RGB.App.refreshStatus();
    });

    document.getElementById("action-open-video").addEventListener("click", () => {
      closeMenus();
      document.getElementById("video-input").click();
    });
    document.getElementById("video-input").addEventListener("change", (event) => {
      const file = event.target.files && event.target.files[0];
      event.target.value = "";
      uploadVideo(file);
    });
    // Dropping a clip anywhere in the workspace opens it, like the original.
    document.addEventListener("dragover", (event) => {
      event.preventDefault();
      if (event.dataTransfer) event.dataTransfer.dropEffect = "copy";
    });
    document.addEventListener("drop", (event) => {
      event.preventDefault();
      event.stopPropagation();
      const files = event.dataTransfer ? event.dataTransfer.files : null;
      const file = files && files.length ? files[0] : null;
      if (file) uploadVideo(file);
    });
    // Exit stops the local server the launcher started; the browser tab then has
    // nothing left to talk to, so it is closed too when the browser allows it.
    document.getElementById("action-exit").addEventListener("click", async () => {
      closeMenus();
      try {
        await RGB.Api.post("/api/shutdown", {});
        setStatus("message.stopped", "ok");
      } catch (problem) {
        setStatus("message.error", "bad", {message: problem.message});
        return;
      }
      window.setTimeout(() => window.close(), 400);
    });
    for (const element of document.querySelectorAll("[data-i18n-note]"))
      element.title = t(element.dataset.i18nNote);
  }

  return {
    state,
    init,
    setStatus,
    setTask,
    setProgress,
    setProjectTitle,
    setGpu,
    openDialog,
    confirmDialog,
    promptDialog,
    closeMenus,
    refreshLog,
    uploadVideo,
    slugFor,
  };
})();
