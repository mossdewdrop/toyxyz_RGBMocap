// Character rig assembly: which bone of the imported rig plays which slot.
//
// The inference fills what geometry can prove; this panel is where an operator
// corrects the rest. The rig is drawn from the descriptor's rest positions in an
// orthographic front view (draggable to turn it), so a bone can be picked by
// clicking it, by typing its name, or by walking the slot list in order.
window.RGB = window.RGB || {};

RGB.Assembly = (function () {
  "use strict";

  const BODY_SLOTS = [
    "Hips", "LeftUpLeg", "RightUpLeg", "Spine", "LeftLeg", "RightLeg", "Spine1",
    "LeftFoot", "RightFoot", "Spine2", "LeftToeBase", "RightToeBase", "Neck",
    "LeftShoulder", "RightShoulder", "Head", "LeftArm", "RightArm", "LeftForeArm",
    "RightForeArm", "LeftHand", "RightHand",
  ];
  // Same order the reference walks: trunk first, then the limbs, then the fingers.
  const GUIDE = ["Hips", "Spine", "Spine1", "Spine2", "Neck", "Head",
                 "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
                 "RightShoulder", "RightArm", "RightForeArm", "RightHand",
                 "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase",
                 "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase"];

  const state = {
    characters: [],
    id: null,
    skeleton: null,
    map: null,
    // The character's own take, once one exists: `{parsed, frame, receipt}`. With it the
    // panel draws the character posed instead of at rest, which is the only way a choice
    // about the hands can be *seen* rather than read about.
    take: null,
    // `align_hands` is a request option on the retarget: the source's hand-bone rotations
    // are applied to the character's hand rest directions as-is, or its rest directions are
    // first turned onto the source's. Both are kept, because the second straightens the
    // fingers but turns the palm.
    alignHands: false,
    presets: [],
    thumbnailTries: 0,
    armed: GUIDE[0],
    yaw: -0.35,
    zoom: 1,
    dirty: false,
    filter: "",
    status: "",
  };

  let view = null;      // the rendered controls, so redraws do not rebuild the DOM
  let api = null;       // the open dialog

  const t = (key, params) => RGB.I18n.t(key, params);

  // `RGB.Shell.state.project` is the project *id string*, the way `people.js` reads
  // it; treating it as an object silently produces `undefined` paths.
  function currentProject() {
    const project = RGB.Shell.state.project;
    return typeof project === "string" ? project : (project && project.id) || "";
  }

  function base(id) {
    return `${RGB.Api.projectPath(id)}/characters`;
  }

  function project(slot) {
    return state.map && state.map.body ? state.map.body[slot] : null;
  }

  // -- the drawing -----------------------------------------------------------
  function nodes() {
    const canvas = document.getElementById("assembly-canvas") || (view && view.canvas);
    return {
      canvas,
      arm: document.getElementById("assembly-armed"),
      slots: document.getElementById("assembly-slots"),
      status: document.getElementById("assembly-status"),
      matches: document.getElementById("assembly-matches"),
      save: document.getElementById("assembly-save"),
      align: document.getElementById("assembly-align"),
      take: document.getElementById("assembly-take"),
      frame: document.getElementById("assembly-frame"),
      takeStatus: document.getElementById("assembly-take-status"),
      presetChoose: document.getElementById("assembly-preset"),
      presetAdd: document.getElementById("assembly-preset-add"),
      presetDelete: document.getElementById("assembly-preset-delete"),
      removeCharacter: document.getElementById("assembly-remove"),
      presetSave: document.getElementById("assembly-preset-save"),
    };
  }

  function draw() {
    if (!view || !state.skeleton) return;
    const canvas = nodes().canvas;
    const ratio = window.devicePixelRatio || 1;
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (!width || !height) return;
    if (canvas.width !== Math.round(width * ratio) ||
        canvas.height !== Math.round(height * ratio)) {
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
    }
    const context = canvas.getContext("2d");
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, width, height);

    const bones = state.skeleton.bones;
    // A front view turned by the drag angle: x stays across, y turns into depth.
    const cos = Math.cos(state.yaw);
    const sin = Math.sin(state.yaw);
    // Posed when a take is on disk, at rest otherwise. The two are the same space — the
    // take's Y-up is turned back to the descriptor's Z-up where it is read — so the
    // projection below does not change.
    const posed = posedPositions();
    const flat = bones.map((bone) => {
      const [x, y, z] = posed.get(bone.name) || bone.rest;
      return {x: x * cos - y * sin, y: z, depth: x * sin + y * cos, name: bone.name,
              parent: bone.parent};
    });
    const left = Math.min(...flat.map((point) => point.x));
    const right = Math.max(...flat.map((point) => point.x));
    const low = Math.min(...flat.map((point) => point.y));
    const high = Math.max(...flat.map((point) => point.y));
    const spanX = Math.max(right - left, 1e-3);
    const spanY = Math.max(high - low, 1e-3);
    const scale = Math.min(width / (spanX * 1.25), height / (spanY * 1.15)) * state.zoom;
    const originX = width / 2 - ((left + right) / 2) * scale;
    const originY = height / 2 + ((low + high) / 2) * scale;
    const screen = flat.map((point) => ({
      x: originX + point.x * scale,
      y: originY - point.y * scale,
      depth: point.depth,
    }));
    view.screen = screen;

    const assigned = new Set();
    for (const slot of BODY_SLOTS) {
      const name = project(slot);
      if (name) assigned.add(name);
    }

    // Bones behind first, so the near side reads on top.
    const order = flat.map((_, index) => index).sort((a, b) => screen[a].depth - screen[b].depth);
    for (const index of order) {
      const parent = flat[index].parent;
      if (parent < 0) continue;
      context.beginPath();
      context.moveTo(screen[parent].x, screen[parent].y);
      context.lineTo(screen[index].x, screen[index].y);
      context.strokeStyle = assigned.has(flat[index].name) ? "rgba(96, 176, 255, 0.9)"
                                                           : "rgba(160, 168, 180, 0.45)";
      context.lineWidth = assigned.has(flat[index].name) ? 2 : 1;
      context.stroke();
    }
    for (const index of order) {
      const point = screen[index];
      const name = flat[index].name;
      context.beginPath();
      context.arc(point.x, point.y, assigned.has(name) ? 3.6 : 2.2, 0, Math.PI * 2);
      context.fillStyle = assigned.has(name) ? "#60b0ff" : "#8a929c";
      context.fill();
    }
    if (view.hover >= 0) {
      const point = screen[view.hover];
      context.beginPath();
      context.arc(point.x, point.y, 6, 0, Math.PI * 2);
      context.strokeStyle = "#ffd166";
      context.lineWidth = 2;
      context.stroke();
      context.fillStyle = "#e8eaed";
      context.font = "12px system-ui, sans-serif";
      context.fillText(flat[view.hover].name, point.x + 9, point.y - 7);
    }
  }

  function nearest(clientX, clientY) {
    if (!view || !view.screen) return -1;
    const box = view.canvas.getBoundingClientRect();
    const x = clientX - box.left;
    const y = clientY - box.top;
    let best = -1;
    let bestDistance = 12;
    view.screen.forEach((point, index) => {
      const distance = Math.hypot(point.x - x, point.y - y);
      if (distance <= bestDistance) {
        bestDistance = distance;
        best = index;
      }
    });
    return best;
  }

  // -- the slot list ---------------------------------------------------------
  function assign(name) {
    if (!state.map || !state.armed) return;
    state.map.body[state.armed] = name || null;
    const confidence = state.map.confidence || (state.map.confidence = {});
    confidence[state.armed] = name ? 1 : 0;
    state.dirty = true;
    advance();
    refresh();
  }

  function advance() {
    const from = GUIDE.indexOf(state.armed);
    for (let step = 1; step <= GUIDE.length; ++step) {
      const slot = GUIDE[(from + step + GUIDE.length) % GUIDE.length];
      if (!project(slot)) {
        state.armed = slot;
        return;
      }
    }
  }

  function flip() {
    if (!state.map) return;
    for (const slot of BODY_SLOTS) {
      if (!slot.startsWith("Left")) continue;
      const other = "Right" + slot.slice(4);
      const mine = state.map.body[slot];
      state.map.body[slot] = state.map.body[other];
      state.map.body[other] = mine;
    }
    state.dirty = true;
    refresh();
  }

  function refresh() {
    if (!view) return;
    const live = nodes();
    if (!live.slots) return;
    live.slots.replaceChildren();
    for (const slot of BODY_SLOTS) {
      const row = document.createElement("button");
      row.className = "assembly-slot" + (state.armed === slot ? " armed" : "");
      row.type = "button";
      const label = document.createElement("span");
      label.className = "assembly-slot-name";
      label.textContent = slot;
      const value = document.createElement("span");
      value.className = "assembly-slot-bone" + (project(slot) ? "" : " empty");
      value.textContent = project(slot) || "—";
      const dot = document.createElement("span");
      const confidence = (state.map && state.map.confidence && state.map.confidence[slot]) || 0;
      dot.className = "assembly-slot-confidence";
      dot.style.opacity = String(0.15 + confidence * 0.85);
      dot.style.background = confidence >= 0.8 ? "#4caf7d"
        : confidence >= 0.5 ? "#d8a13a" : "#8a929c";
      dot.title = `${Math.round(confidence * 100)}%`;
      row.append(label, value, dot);
      row.addEventListener("click", () => {
        state.armed = slot;
        refresh();
        draw();
      });
      live.slots.appendChild(row);
    }
    if (live.status) live.status.textContent = state.status;
    if (live.takeStatus)
      live.takeStatus.textContent = state.take
        ? t("assembly.takeReady", {frames: state.take.parsed.frames.length,
                                   bones: state.take.parsed.joints.length}) +
          (state.take.receipt && state.take.receipt.align_hands ? " · " + t("assembly.aligned")
                                                                : "") +
          // The map or the motion changed since this file was written: it is still on disk and
          // still draws, which is exactly why it has to say so.
          (state.take.receipt && state.take.receipt.stale ? " · " + t("assembly.takeStale") : "")
        : t("assembly.takeMissing");
    if (live.arm) live.arm.textContent = t("assembly.armed", {slot: state.armed});
    if (live.save) live.save.disabled = !state.dirty;
    if (live.presetSave) live.presetSave.disabled = !state.id || !state.map;
    if (live.presetAdd)
      live.presetAdd.disabled = !state.presets.some((card) => card.source_exists);
    if (live.presetDelete) live.presetDelete.disabled = !state.presets.length;
    if (live.removeCharacter) live.removeCharacter.disabled = !state.id;
    if (live.matches) live.matches.replaceChildren();
    const needle = state.filter.trim().toLowerCase();
    if (needle && state.skeleton) {
      let shown = 0;
      for (const bone of state.skeleton.bones) {
        if (!bone.name.toLowerCase().includes(needle)) continue;
        if (++shown > 40) break;
        const choice = document.createElement("button");
        choice.type = "button";
        choice.className = "assembly-match";
        choice.textContent = bone.name;
        choice.addEventListener("click", () => assign(bone.name));
        live.matches.appendChild(choice);
      }
      if (!shown) {
        const none = document.createElement("div");
        none.className = "assembly-match empty";
        none.textContent = t("assembly.noMatch");
        live.matches.appendChild(none);
      }
    }
    draw();
  }

  // -- the take ---------------------------------------------------------------
  // The character posed by the project's delivered motion. `retarget_rig` writes Y-up (the
  // BVH convention its source take uses) while the descriptor's rest positions are Z-up, so
  // a point comes back as (x, -z, y) — the inverse of the change of basis the writer applies.
  function posedPositions() {
    const out = new Map();
    if (!state.take || !state.take.parsed || !window.BvhView) return out;
    const world = window.BvhView.poseAt(state.take.parsed, state.take.frame || 0);
    state.take.parsed.joints.forEach((joint, index) => {
      const [x, y, z] = window.BvhView.position(world[index]);
      out.set(joint.name, [x, -z, y]);
    });
    return out;
  }

  function takeUrl(project, id) {
    return `${base(project)}/${encodeURIComponent(id)}/take`;
  }

  async function loadTake() {
    const project = currentProject();
    state.take = null;
    if (!project || !state.id) return;
    try {
      const receipt = await RGB.Api.get(takeUrl(project, state.id));
      state.alignHands = Boolean(receipt.align_hands);
      const reply = await fetch(takeUrl(project, state.id) + ".bvh");
      if (!reply.ok) throw new Error(`HTTP ${reply.status}`);
      const text = await reply.text();
      state.take = {parsed: window.BvhView.parseBvh(text),
                    frame: Number(receipt.frame) || 0, receipt};
    } catch (problem) {
      // No take yet is the normal state of a freshly imported character, not an error.
      state.take = null;
    }
    if (view && view.align) view.align.checked = state.alignHands;
    if (view && view.frame) {
      const frames = state.take ? state.take.parsed.frames.length : 1;
      view.frame.max = String(Math.max(0, frames - 1));
      view.frame.value = String(state.take ? state.take.frame : 0);
      view.frame.disabled = !state.take || frames < 2;
    }
    if (view && view.take) view.take.disabled = !state.id;
    if (view && view.takeFbx) {
      const written = Boolean(state.take && state.take.receipt && state.take.receipt.fbx);
      view.takeFbx.hidden = !written;
      if (written)
        view.takeFbx.href =
          `${base(project)}/${encodeURIComponent(state.id)}/take.fbx`;
    }
  }

  async function exportTake() {
    const project = currentProject();
    if (!project || !state.id) return;
    state.status = t("assembly.takeRunning");
    refresh();
    try {
      await RGB.Api.post(takeUrl(project, state.id),
                         {align_hands: state.alignHands, fbx: true});
      await loadTake();
      state.status = state.take
        ? t("assembly.takeReady", {frames: state.take.parsed.frames.length,
                                   bones: state.take.parsed.joints.length})
        : t("assembly.takeMissing");
    } catch (problem) {
      state.status = RGB.Api.localize(problem);
    }
    refresh();
  }

  // -- presets ---------------------------------------------------------------
  // A card's picture: the rig, at card size. There is no mesh renderer here, so a card shows
  // its skeleton — which is what the operator is looking at while they assemble it anyway.
  function thumbnailBlob() {
    if (!state.skeleton) return Promise.resolve(null);
    const canvas = document.createElement("canvas");
    canvas.width = 132;
    canvas.height = 176;
    const context = canvas.getContext("2d");
    context.fillStyle = "#1b1f24";
    context.fillRect(0, 0, canvas.width, canvas.height);
    const posed = posedPositions();
    const flat = state.skeleton.bones.map((bone) => {
      const rest = posed.get(bone.name) || bone.rest;
      return {x: rest[0], up: rest[2], parent: bone.parent};
    });
    const left = Math.min(...flat.map((point) => point.x));
    const right = Math.max(...flat.map((point) => point.x));
    const low = Math.min(...flat.map((point) => point.up));
    const high = Math.max(...flat.map((point) => point.up));
    const scale = Math.min((canvas.width * 0.8) / Math.max(right - left, 1e-3),
                           (canvas.height * 0.88) / Math.max(high - low, 1e-3));
    const screen = flat.map((point) => ({
      x: canvas.width / 2 + (point.x - (left + right) / 2) * scale,
      y: canvas.height / 2 - (point.up - (low + high) / 2) * scale,
    }));
    context.strokeStyle = "rgba(96, 176, 255, 0.85)";
    context.lineWidth = 1.5;
    flat.forEach((point, index) => {
      if (point.parent < 0) return;
      context.beginPath();
      context.moveTo(screen[point.parent].x, screen[point.parent].y);
      context.lineTo(screen[index].x, screen[index].y);
      context.stroke();
    });
    return new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
  }

  function showPresetImage(id) {
    if (!view || !view.presetImage) return;
    if (!id) {
      view.presetImage.hidden = true;
      return;
    }
    // A card saved a moment ago had no picture when the page first asked, and a browser keeps
    // the failed load; the query is what makes the second question a new one.
    view.presetImage.src =
      `/api/presets/${encodeURIComponent(id)}/thumbnail.png?v=${++state.thumbnailTries}`;
    view.presetImage.hidden = false;
  }

  // A card is a character somebody already assembled: the file it came from and the slot map
  // that was built for it. They live beside the installation rather than in a project, because
  // they are a property of the rig.
  async function loadPresets() {
    if (!view || !view.presets) return;
    let cards = [];
    try {
      const answer = await RGB.Api.get("/api/presets");
      cards = answer.presets || [];
    } catch (problem) {
      cards = [];
    }
    state.presets = cards;
    const choose = view.presets;
    choose.replaceChildren();
    for (const card of cards) {
      const option = document.createElement("option");
      option.value = card.id;
      option.textContent = `${card.name || card.id} · ${t("presets.kind." + card.kind) || card.kind}` +
        (card.source_exists ? "" : " · " + t("presets.missingSource")) +
        (card.map ? "" : " · " + t("presets.noMap")) +
        (card.source_changed ? " · " + t("presets.changed") : "");
      option.disabled = !card.source_exists;
      choose.appendChild(option);
    }
    if (!cards.length) {
      const option = document.createElement("option");
      option.value = "";
      option.textContent = t("presets.none");
      choose.appendChild(option);
    }
    if (view.presetAdd) view.presetAdd.disabled = !cards.some((card) => card.source_exists);
    if (view.presets && cards.length) showPresetImage(view.presets.value || cards[0].id);
    if (view.presetSave) view.presetSave.disabled = !state.id || !state.map;
  }

  async function addFromPreset(id) {
    const project = currentProject();
    if (!project || !id) return;
    state.status = t("presets.adding");
    refresh();
    try {
      const answer = await RGB.Api.post(base(project), {preset: id});
      state.id = answer.id;
      await loadList();
      await loadCharacter(answer.id);
      // Set last: loading a character clears the status, so a message written before it is
      // gone by the time the operator looks — which is also how it reads in the page.
      state.status = answer.mapped ? t("presets.added", {name: id})
                                   : t("presets.addedUnmapped", {name: id});
      refresh();
    } catch (problem) {
      state.status = RGB.Api.localize(problem);
      refresh();
    }
  }

  async function removeCharacter() {
    const project = currentProject();
    if (!project || !state.id) return;
    const id = state.id;
    try {
      await RGB.Api.del(`${base(project)}/${encodeURIComponent(id)}`);
      state.id = null;
      state.skeleton = null;
      state.map = null;
      state.take = null;
      state.status = t("assembly.removed", {name: id});
      await loadList();
      if (state.id) await loadCharacter(state.id);
    } catch (problem) {
      state.status = RGB.Api.localize(problem);
    }
    refresh();
  }

  async function removePreset(id) {
    if (!id) return;
    try {
      await RGB.Api.del(`/api/presets/${encodeURIComponent(id)}`);
      state.status = t("presets.removed", {name: id});
      await loadPresets();
    } catch (problem) {
      state.status = RGB.Api.localize(problem);
    }
    refresh();
  }

  async function saveAsPreset() {
    const project = currentProject();
    if (!project || !state.id) return;
    try {
      const saved = await RGB.Api.post("/api/presets",
                                       {from_project: project, from_character: state.id});
      if (saved && saved.id) {
        const picture = await thumbnailBlob();
        if (picture) {
          try {
            await RGB.Api.upload(
              `/api/presets/${encodeURIComponent(saved.id)}/thumbnail`, picture);
          } catch (problem) {
            // The card is saved; a picture that failed to upload is cosmetic, and the panel
            // falls back to no preview rather than to an error.
          }
        }
      }
      state.status = t("presets.saved");
      await loadPresets();
      if (saved && saved.id) showPresetImage(saved.id);
    } catch (problem) {
      state.status = RGB.Api.localize(problem);
    }
    refresh();
  }

  // -- loading ---------------------------------------------------------------
  async function loadList() {
    const project = currentProject();
    if (!project) return;
    try {
      const answer = await RGB.Api.get(base(project));
      state.characters = answer.characters || [];
    } catch (problem) {
      state.characters = [];
      state.status = RGB.Api.localize(problem);
    }
    if (!state.id && state.characters.length) state.id = state.characters[0].id;
    const select = view.choose;
    select.replaceChildren();
    for (const character of state.characters) {
      const option = document.createElement("option");
      option.value = character.id;
      option.textContent = `${character.id} · ${character.bones} ${t("assembly.bones")}` +
        (character.map ? " · " + t("assembly.mapped") : "");
      select.appendChild(option);
    }
    if (!state.characters.length) {
      const option = document.createElement("option");
      option.value = "";
      option.textContent = t("assembly.none");
      select.appendChild(option);
    }
    select.value = state.id || "";
  }

  async function loadCharacter(id) {
    const project = currentProject();
    state.skeleton = null;
    state.map = null;
    state.dirty = false;
    state.status = "";
    try {
      const [skeleton, map] = await Promise.all([
        RGB.Api.get(`${base(project)}/${encodeURIComponent(id)}/skeleton`),
        RGB.Api.get(`${base(project)}/${encodeURIComponent(id)}/map`),
      ]);
      state.skeleton = skeleton;
      state.map = map;
      // Start on the first slot the inference could not fill, if there is one.
      const missing = GUIDE.find((slot) => !project(slot));
      state.armed = missing || GUIDE[0];
    } catch (problem) {
      state.status = RGB.Api.localize(problem);
    }
    await loadTake();
    refresh();
  }

  async function importCharacter() {
    const project = currentProject();
    const source = view.source.value.trim();
    if (!project || !source) return;
    state.status = t("assembly.importing");
    view.status.textContent = state.status;
    try {
      const answer = await RGB.Api.post(base(project), {source});
      state.id = answer.id;
      state.status = t("assembly.imported", {bones: answer.bones});
      await loadList();
      await loadCharacter(answer.id);
    } catch (problem) {
      state.status = RGB.Api.localize(problem);
      refresh();
    }
  }

  async function save() {
    const project = currentProject();
    if (!project || !state.id) return;
    try {
      const answer = await RGB.Api.post(
        `${base(project)}/${encodeURIComponent(state.id)}/map`,
        {body: state.map.body, fingers: state.map.fingers});
      state.map = answer;
      state.dirty = false;
      state.status = t("assembly.saved");
    } catch (problem) {
      state.status = RGB.Api.localize(problem);
    }
    refresh();
  }

  // -- the panel -------------------------------------------------------------
  function open() {
    if (!currentProject()) {
      RGB.Shell.setStatus("message.noProject", "bad");
      return;
    }
    api = RGB.Shell.openDialog({
      titleKey: "dialog.assembly",
      render(body) {
        view = {};
        const wrap = document.createElement("div");
        wrap.className = "assembly";

        const top = document.createElement("div");
        top.className = "assembly-top";
        state.filter = "";
        const choose = document.createElement("select");
        choose.className = "assembly-choose";
        choose.id = "assembly-choose";
        choose.addEventListener("change", () => {
          if (!choose.value) return;
          state.id = choose.value;
          loadCharacter(state.id);
        });
        // Two steps, like the card's: a character holds a slot map and a baked take, and the
        // route retires it to `characters/.trash/` rather than unlinking it.
        const removeButton = document.createElement("button");
        removeButton.type = "button";
        removeButton.className = "button";
        removeButton.id = "assembly-remove";
        removeButton.textContent = t("assembly.remove");
        removeButton.title = t("assembly.removeNote");
        let removeArmed = false;
        const disarmRemove = () => {
          removeArmed = false;
          removeButton.classList.remove("armed");
          removeButton.textContent = t("assembly.remove");
        };
        removeButton.addEventListener("click", () => {
          if (!state.id) return;
          if (!removeArmed) {
            removeArmed = true;
            removeButton.classList.add("armed");
            removeButton.textContent = t("assembly.removeConfirm");
            return;
          }
          disarmRemove();
          removeCharacter();
        });
        choose.addEventListener("change", disarmRemove);
        const flipButton = document.createElement("button");
        flipButton.type = "button";
        flipButton.className = "button";
        flipButton.id = "assembly-flip";
        flipButton.textContent = t("assembly.flip");
        flipButton.title = t("assembly.flipNote");
        flipButton.addEventListener("click", flip);
        const reload = document.createElement("button");
        reload.type = "button";
        reload.className = "button";
        reload.id = "assembly-reload";
        reload.textContent = t("assembly.reload");
        reload.addEventListener("click", () => state.id && loadCharacter(state.id));
        const saveButton = document.createElement("button");
        saveButton.type = "button";
        saveButton.className = "button primary";
        saveButton.id = "assembly-save";
        saveButton.textContent = t("assembly.save");
        saveButton.addEventListener("click", save);

        // The take row: the character posed by the project's motion, with the one retarget
        // choice an operator can see for themselves.
        const takeRow = document.createElement("div");
        takeRow.className = "assembly-take-row";
        const takeButton = document.createElement("button");
        takeButton.type = "button";
        takeButton.className = "button";
        takeButton.id = "assembly-take";
        takeButton.textContent = t("assembly.take");
        takeButton.title = t("assembly.takeNote");
        takeButton.addEventListener("click", exportTake);
        const alignBox = document.createElement("input");
        alignBox.type = "checkbox";
        alignBox.id = "assembly-align";
        alignBox.checked = state.alignHands;
        alignBox.title = t("assembly.alignHandsNote");
        const alignLabel = document.createElement("label");
        alignLabel.className = "assembly-align";
        alignLabel.htmlFor = "assembly-align";
        alignLabel.append(alignBox, document.createTextNode(" " + t("assembly.alignHands")));
        // Turning the box re-targets at once when a take already exists, so the drawing
        // below is the answer rather than a promise of one.
        alignBox.addEventListener("change", () => {
          state.alignHands = alignBox.checked;
          if (state.take) exportTake();
        });
        const takeFbx = document.createElement("a");
        takeFbx.className = "button";
        takeFbx.id = "assembly-take-fbx";
        takeFbx.textContent = t("assembly.takeFbx");
        takeFbx.title = t("assembly.takeFbxNote");
        takeFbx.download = "take.fbx";
        takeFbx.hidden = true;
        const frame = document.createElement("input");
        frame.type = "range";
        frame.id = "assembly-frame";
        frame.className = "assembly-frame";
        frame.min = "0";
        frame.max = "0";
        frame.value = "0";
        frame.disabled = true;
        frame.addEventListener("input", () => {
          if (!state.take) return;
          state.take.frame = Number(frame.value) || 0;
          draw();
        });
        const takeStatus = document.createElement("span");
        takeStatus.className = "assembly-take-status";
        takeStatus.id = "assembly-take-status";
        top.append(choose, flipButton, reload, saveButton, removeButton);
        takeRow.append(takeButton, takeFbx, alignLabel, frame, takeStatus);

        const middle = document.createElement("div");
        middle.className = "assembly-middle";
        const left = document.createElement("div");
        left.className = "assembly-view";
        const canvas = document.createElement("canvas");
        canvas.className = "assembly-canvas";
        canvas.id = "assembly-canvas";
        const arm = document.createElement("div");
        arm.className = "assembly-armed";
        arm.id = "assembly-armed";
        left.append(canvas, arm);

        const right = document.createElement("div");
        right.className = "assembly-side";
        const search = document.createElement("input");
        search.type = "search";
        search.className = "assembly-search";
        search.id = "assembly-search";
        search.placeholder = t("assembly.search");
        search.addEventListener("input", () => {
          state.filter = search.value;
          refresh();
        });
        const matches = document.createElement("div");
        matches.className = "assembly-matches";
        matches.id = "assembly-matches";
        const slots = document.createElement("div");
        slots.className = "assembly-slots";
        slots.id = "assembly-slots";
        const status = document.createElement("div");
        status.className = "assembly-status";
        status.id = "assembly-status";
        right.append(search, matches, slots, status);
        middle.append(left, right);

        const bottom = document.createElement("div");
        bottom.className = "assembly-import";
        const source = document.createElement("input");
        source.type = "text";
        source.className = "assembly-source";
        source.id = "assembly-source";
        source.placeholder = t("assembly.source");
        const importButton = document.createElement("button");
        importButton.type = "button";
        importButton.className = "button";
        importButton.id = "assembly-import";
        importButton.textContent = t("assembly.import");
        importButton.addEventListener("click", importCharacter);
        bottom.append(source, importButton);

        // Presets: a character somebody already assembled, one request away. The card carries
        // the file and the slot map, which is the whole point — the second character is the
        // same walk of 22 slots otherwise.
        const presetRow = document.createElement("div");
        presetRow.className = "assembly-presets";
        const presetChoose = document.createElement("select");
        presetChoose.className = "assembly-preset";
        presetChoose.id = "assembly-preset";
        const presetImage = document.createElement("img");
        presetImage.className = "assembly-preset-image";
        presetImage.id = "assembly-preset-image";
        presetImage.alt = t("presets.preview");
        presetImage.hidden = true;
        presetImage.addEventListener("error", () => {
          presetImage.hidden = true;
        });
        presetChoose.addEventListener("change", () => showPresetImage(presetChoose.value));
        const presetAdd = document.createElement("button");
        presetAdd.type = "button";
        presetAdd.className = "button";
        presetAdd.id = "assembly-preset-add";
        presetAdd.textContent = t("presets.add");
        presetAdd.title = t("presets.addNote");
        presetAdd.addEventListener("click", () => addFromPreset(presetChoose.value));
        // Two steps, because a card is somebody's saved work and a stray click should not take
        // it: the first click arms the button, the second one removes.
        const presetDelete = document.createElement("button");
        presetDelete.type = "button";
        presetDelete.className = "button";
        presetDelete.id = "assembly-preset-delete";
        presetDelete.textContent = t("presets.remove");
        presetDelete.title = t("presets.removeNote");
        let armed = false;
        const disarm = () => {
          armed = false;
          presetDelete.classList.remove("armed");
          presetDelete.textContent = t("presets.remove");
        };
        presetDelete.addEventListener("click", () => {
          const id = presetChoose.value;
          if (!id) return;
          if (!armed) {
            armed = true;
            presetDelete.classList.add("armed");
            presetDelete.textContent = t("presets.removeConfirm");
            return;
          }
          disarm();
          removePreset(id);
        });
        presetChoose.addEventListener("change", disarm);
        const presetSave = document.createElement("button");
        presetSave.type = "button";
        presetSave.className = "button";
        presetSave.id = "assembly-preset-save";
        presetSave.textContent = t("presets.save");
        presetSave.title = t("presets.saveNote");
        presetSave.addEventListener("click", saveAsPreset);
        presetRow.append(presetImage, presetChoose, presetAdd, presetSave, presetDelete);

        wrap.append(top, takeRow, middle, bottom, presetRow);
        body.appendChild(wrap);

        Object.assign(view, {canvas, arm, slots, status, matches, choose, save: saveButton,
                             source, align: alignBox, take: takeButton, frame,
                             takeStatus, takeFbx, presets: presetChoose, presetAdd,
                             presetSave,
                             presetImage, presetDelete, removeButton,
                             hover: -1, screen: null});

        // Drag turns the rig; a click without movement picks the bone under it.
        let downAt = null;
        let turning = false;
        canvas.addEventListener("pointerdown", (event) => {
          downAt = {x: event.clientX, y: event.clientY, yaw: state.yaw};
          turning = false;
          canvas.setPointerCapture(event.pointerId);
        });
        canvas.addEventListener("pointermove", (event) => {
          if (downAt) {
            const moved = Math.hypot(event.clientX - downAt.x, event.clientY - downAt.y);
            if (moved > 3) {
              turning = true;
              state.yaw = downAt.yaw + (event.clientX - downAt.x) * 0.01;
              draw();
            }
            return;
          }
          const hover = nearest(event.clientX, event.clientY);
          if (hover !== view.hover) {
            view.hover = hover;
            draw();
          }
        });
        canvas.addEventListener("pointerup", (event) => {
          const wasTurning = turning;
          downAt = null;
          turning = false;
          if (wasTurning) return;
          const index = nearest(event.clientX, event.clientY);
          if (index >= 0 && state.skeleton) assign(state.skeleton.bones[index].name);
        });
        canvas.addEventListener("pointerleave", () => {
          if (view.hover >= 0) {
            view.hover = -1;
            draw();
          }
        });
        canvas.addEventListener("wheel", (event) => {
          event.preventDefault();
          state.zoom = Math.min(4, Math.max(0.4, state.zoom * (event.deltaY < 0 ? 1.1 : 0.9)));
          draw();
        }, {passive: false});

        loadList().then(() => {
          refresh();
          if (state.id) loadCharacter(state.id);
        });
        loadPresets().then(refresh);
      },
      buttons: [{labelKey: "dialog.close"}],
    });
    // The rig needs more room than a form dialog; the shell keeps one width for all.
    const box = api && api.overlay ? api.overlay.querySelector(".dialog") : null;
    if (box) box.classList.add("dialog-wide");
    return api;
  }

  function state_() {
    return state;
  }

  return {open, refresh, state: state_};
})();
