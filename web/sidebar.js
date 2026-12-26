// Sidebar: model choice, the correction options and the action buttons.
//
// The correction widgets write straight to `/api/projects/<id>/correction`; the
// buttons hand off to the workspace, which owns the job.
window.RGB = window.RGB || {};

RGB.Sidebar = (function () {
  "use strict";
  const t = (key, params) => RGB.I18n.t(key, params);
  const state = {project: null, callbacks: {}, timer: 0, settings: null};

  const controls = {
    enabled: document.getElementById("corr-enabled"),
    mode: document.getElementById("corr-mode"),
    foot: document.getElementById("corr-foot"),
    hand: document.getElementById("corr-hand"),
    characterFoot: document.getElementById("corr-character-foot"),
    preset: document.getElementById("corr-preset"),
    autoFloor: document.getElementById("corr-auto-floor"),
    floor: document.getElementById("corr-floor"),
    pelvis: document.getElementById("corr-pelvis"),
  };
  const modelsSummary = document.getElementById("models-summary");

  function apply(settings) {
    state.settings = settings || {};
    const value = state.settings;
    controls.enabled.checked = value.enabled !== false;
    controls.mode.value = value.mode === "multi_level" ? "multi_level" : "flat";
    controls.foot.checked = value.foot_lock !== false;
    controls.hand.checked = Boolean(value.hand_lock);
    controls.characterFoot.checked = value.character_foot_lock === true;
    controls.preset.value = value.preset || "normal";
    controls.autoFloor.checked = value.auto_floor !== false;
    controls.floor.value = String(Number(value.floor || 0));
    controls.floor.disabled = controls.autoFloor.checked;
    controls.pelvis.value = String(Number(value.pelvis_offset || 0));
  }

  function payload() {
    return {
      enabled: controls.enabled.checked,
      mode: controls.mode.value,
      foot_lock: controls.foot.checked,
      hand_lock: controls.hand.checked,
      character_foot_lock: controls.characterFoot.checked,
      preset: controls.preset.value,
      auto_floor: controls.autoFloor.checked,
      floor: Number(controls.floor.value || 0),
      pelvis_offset: Number(controls.pelvis.value || 0),
    };
  }

  async function save() {
    if (!state.project) return;
    try {
      const settings = await RGB.Api.post(
        `${RGB.Api.projectPath(state.project.id)}/correction`, payload());
      apply(settings);
      RGB.Shell.setStatus("message.correctionSaved", "ok");
    } catch (problem) {
      RGB.Shell.setStatus("message.error", "bad", {message: problem.message});
    }
  }

  function queueSave() {
    if (state.timer) window.clearTimeout(state.timer);
    state.timer = window.setTimeout(save, 250);
  }

  async function load(project) {
    state.project = project || null;
    if (!project) {
      apply({});
      return;
    }
    try {
      apply(await RGB.Api.get(`${RGB.Api.projectPath(project.id)}/correction`));
    } catch (problem) {
      apply({});
    }
  }

  function setModels(assets) {
    state.assets = assets || [];
    if (!assets || !assets.length) {
      modelsSummary.textContent = "";
      return;
    }
    const ready = assets.filter((asset) => asset.ready).length;
    modelsSummary.textContent = `${ready}/${assets.length} ${t("sidebar.ready")}`;
  }

  function refreshLabels() {
    // Values are language independent; only the models badge changes.
    if (state.assets) setModels(state.assets);
  }

  function init(options) {
    state.callbacks = (options && options.callbacks) || {};
    for (const key of ["enabled", "mode", "foot", "hand", "characterFoot", "preset", "autoFloor", "pelvis"])
      controls[key].addEventListener("change", queueSave);
    controls.floor.addEventListener("change", queueSave);
    controls.autoFloor.addEventListener("change", () => {
      controls.floor.disabled = controls.autoFloor.checked;
      queueSave();
    });
    document.getElementById("action-apply-correction").addEventListener("click", () => {
      if (state.callbacks.applyCorrection) state.callbacks.applyCorrection();
    });
    document.getElementById("action-reconstruct").addEventListener("click", () => {
      if (state.callbacks.reconstruct) state.callbacks.reconstruct();
    });
    document.getElementById("action-face").addEventListener("click", () => {
      if (state.callbacks.runFace) state.callbacks.runFace();
    });
    document.getElementById("action-flame").addEventListener("click", () => {
      if (state.callbacks.runFlame) state.callbacks.runFlame();
    });
    document.getElementById("action-flame-arkit").addEventListener("click", () => {
      if (state.callbacks.runFlameArkit) state.callbacks.runFlameArkit();
    });
    document.getElementById("action-facetrack").addEventListener("click", () => {
      if (state.callbacks.runFaceTrack) state.callbacks.runFaceTrack();
    });
    document.getElementById("action-hands").addEventListener("click", () => {
      if (state.callbacks.runHands) state.callbacks.runHands();
    });
    document.getElementById("action-prepare-preview").addEventListener("click", () => {
      if (state.callbacks.preparePreview) state.callbacks.preparePreview();
    });
    document.getElementById("action-cancel").addEventListener("click", () => {
      if (state.callbacks.cancel) state.callbacks.cancel();
    });
    document.getElementById("action-model-manager").addEventListener("click", () => {
      if (state.callbacks.modelManager) state.callbacks.modelManager();
    });
    document.getElementById("action-analyze").hidden = true;
    apply({});
  }

  return {init, load, apply, refreshLabels, setModels, state};
})();
