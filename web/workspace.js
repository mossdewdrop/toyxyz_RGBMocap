
// Workspace boot: one project per window, like the original desktop app.
(function () {
  "use strict";
  const t = (key, params) => RGB.I18n.t(key, params);
  const shell = RGB.Shell;
  const api = RGB.Api;

  const state = {
    projectId: "",
    project: null,
    motion: null,
    renderer: null,
    tracking: null,
    job: null,
    jobStartedAt: 0,
    assets: [],
    health: null,
    frame: 0,
    frames: 0,
    clipView: { zoom: 1, panX: 0, panY: 0 },
  };

  function totalFrames() {
    const frames = state.project && state.project.frames ? Number(state.project.frames) : 0;
    return Math.max(0, frames || state.frames || 0);
  }

  const elements = {
    clip: document.getElementById("clip"),
    clipOverlay: document.getElementById("clip-overlay"),
    clipEmpty: document.getElementById("clip-empty"),
    clipFps: document.getElementById("clip-fps"),
    viewportEmpty: document.getElementById("viewport-empty"),
    frameSpin: document.getElementById("tl-frame"),
    seconds: document.getElementById("tl-seconds"),
    speed: document.getElementById("tl-speed"),
    play: document.getElementById("tl-play"),
    timelineClip: document.getElementById("timeline-clip"),
    progress: document.getElementById("progress-bar"),
    videoInput: document.getElementById("video-input"),
  };

  // --- project -----------------------------------------------------------------
  async function projectDetail(id) {
    try {
      return await api.get(`${api.projectPath(id)}`);
    } catch (problem) {
      // Older servers only list projects; find it there instead.
      const list = await api.get("/api/projects");
      return (list || []).find((entry) => entry.id === id || entry.rel === id) || null;
    }
  }

  function describeLabel(project) {
    if (!project) return t("header.noProject");
    const take = project.person_frames;
    const count = take
      ? Number(take[1]) - Number(take[0])
      : project.frames;
    const frames = count ? ` · ${t("header.frames", {count})}` : "";
    // A take is one window of its project, and saying so beats a path.
    if (take) {
      const name = `${t("people.take")} ${Number(take[0]) + 1}–${Number(take[1])}`;
      return `${projectId(project.id)} · ${name}${frames}`;
    }
    return `${project.id}${frames}`;
  }

  async function refreshProject() {
    if (!state.projectId) return;
    const project = await projectDetail(state.projectId);
    if (!project) return;
    state.project = project;
    shell.setProjectTitle(describeLabel(project));
    shell.state.project = project.id;
    RGB.People.apply(project);
    RGB.Timeline.setProject(project, windowRange(project));
  }

  // The run settings panel: the hand pass, the camera sampling and the provider.
  function applyRunOptions(body) {
    if (!body) return;
    const sampling = document.getElementById("flow-sampling");
    if (sampling && body.camera_interval !== undefined)
      sampling.value = String(body.camera_interval);
    const resources = document.getElementById("resource-mode");
    if (resources && body.compute_mode !== undefined) resources.value = body.compute_mode;
    const hamer = document.getElementById("toggle-hamer");
    if (hamer && body.hamer !== undefined) hamer.checked = Boolean(body.hamer);
    const face = document.getElementById("toggle-face-track");
    if (face && body.face !== undefined) face.checked = Boolean(body.face);
    const faceBackend = document.getElementById("face-backend");
    if (faceBackend && body.face_backend !== undefined)
      faceBackend.value = String(body.face_backend);
    const gnmFit = document.getElementById("gnm-fit-steps");
    if (gnmFit && body.face_gnm_fit !== undefined)
      gnmFit.value = String(body.face_gnm_fit);
    const gnmTemporal = document.getElementById("gnm-temporal-steps");
    if (gnmTemporal && body.face_gnm_temporal !== undefined)
      gnmTemporal.value = String(body.face_gnm_temporal);
    const gnmCalibration = document.getElementById("gnm-calibration-steps");
    if (gnmCalibration && body.face_gnm_calibration !== undefined)
      gnmCalibration.value = String(body.face_gnm_calibration);
    const gnmIdentity = document.getElementById("toggle-gnm-fit-identity");
    if (gnmIdentity && body.face_gnm_fit_identity !== undefined)
      gnmIdentity.checked = Boolean(body.face_gnm_fit_identity);
    const gnmFocal = document.getElementById("toggle-gnm-fit-focal");
    if (gnmFocal && body.face_gnm_fit_focal !== undefined)
      gnmFocal.checked = Boolean(body.face_gnm_fit_focal);
  }

  // The camera and the overlay switches belong to the project, as in the original:
  // reopening a project restores the view it was left in.
  const OVERLAY_BOXES = {
    grid: "toggle-grid", bones: "toggle-bones", correctionFloor: "toggle-floor",
    motionPath: "toggle-path", locks: "toggle-lock", names: "toggle-names",
    camera: "toggle-camera", followActor: "toggle-follow", face: "toggle-face-view",
    gnmHead: "toggle-gnm-head", gnmPoints: "toggle-gnm-points",
  };

  function applyWorkspace(project) {
    const workspace = project && project.workspace;
    if (!workspace || !state.renderer) return;
    const saved = workspace.settings || {};
    for (const [name, id] of Object.entries(OVERLAY_BOXES)) {
      if (typeof saved[name] !== "boolean") continue;
      const box = document.getElementById(id);
      if (!box) continue;
      box.checked = saved[name];
      state.renderer.setOverlay(name, saved[name]);
    }
    if (workspace.view) {
      state.renderer.setCamera(workspace.view);
      const combo = document.getElementById("view-combo");
      if (combo && workspace.view.view) combo.value = workspace.view.view;
    }
    const head = workspace.gnmHead || {};
    const headOffsetInput = document.getElementById("gnm-head-offset");
    const headScaleInput = document.getElementById("gnm-head-scale");
    const layout = {
      offset: Number.isFinite(Number(head.offset)) && head.offset !== undefined ? Number(head.offset) : 1,
      scale: Number.isFinite(Number(head.scale)) && Number(head.scale) > 0 && head.scale !== undefined
        ? Number(head.scale) : 1,
    };
    if (headOffsetInput) headOffsetInput.value = String(layout.offset);
    if (headScaleInput) headScaleInput.value = String(layout.scale);
    state.renderer.setGnmHeadLayout(layout);
  }

  let workspaceTimer = 0;
  function saveWorkspace() {
    if (!state.projectId || !state.renderer) return;
    window.clearTimeout(workspaceTimer);
    workspaceTimer = window.setTimeout(async () => {
      const settings = {};
      for (const name of Object.keys(OVERLAY_BOXES))
        settings[name] = Boolean(state.renderer.state.overlays[name]);
      const headOffsetInput = document.getElementById("gnm-head-offset");
      const headScaleInput = document.getElementById("gnm-head-scale");
      const gnmHead = {};
      if (headOffsetInput) {
        const value = Number(headOffsetInput.value);
        if (Number.isFinite(value)) gnmHead.offset = value;
      }
      if (headScaleInput) {
        const value = Number(headScaleInput.value);
        if (Number.isFinite(value) && value > 0) gnmHead.scale = value;
      }
      try {
        await api.post(`${api.projectPath(state.projectId)}/workspace`,
                       {view: state.renderer.getCamera(), settings, gnmHead});
      } catch (problem) {
        /* a workspace that cannot be saved must not block the viewport */
      }
    }, 600);
  }

  // The actor's colour and name come from the People list, like the original's
  // body colour and name badge.
  function applyActorStyle() {
    if (!state.renderer) return;
    const project = state.project || {};
    const people = project.people || [];
    const active = Number(project.active) || (people[0] && people[0].id) || 1;
    // The viewport's primary body is the root motion, which belongs to the person
    // the reconstruction ran as; the active row may be someone else.
    const owner = Number(project.root_person) || active;
    const person = people.find((entry) => Number(entry.id) === owner);
    state.renderer.setBodyColor((person && person.color) || "#b5b5b5");
    state.renderer.setActorName((person && person.name) || `Person ${owner}`);
  }

  // Everyone else the operator ticked, drawn beside the active actor: their own
  // motion, their own mesh and their own colour from the People list.
  function actorColour(value) {
    const text = String(value || "").replace("#", "");
    if (!/^[0-9a-fA-F]{6}$/.test(text)) return [0.42, 0.63, 0.53];
    const number = parseInt(text, 16);
    return [((number >> 16) & 255) / 255, ((number >> 8) & 255) / 255, (number & 255) / 255];
  }

  async function fetchBytes(url) {
    try {
      const reply = await fetch(url);
      return reply.ok ? await reply.arrayBuffer() : null;
    } catch (problem) {
      return null;
    }
  }

  // A person's own results: the BVH and the surface the reconstruction wrote into
  // their folder, not the project root.
  async function loadActor(id, slot) {
    const base = `${api.projectPath(id)}/people/${slot}`;
    let parsed = null;
    try {
      const reply = await fetch(`${base}/motion.bvh`);
      if (!reply.ok) return null;
      parsed = window.BvhView.parseBvh(await reply.text());
    } catch (problem) {
      return null;
    }
    let surface = null;
    try {
      const metadata = await api.get(`${base}/motion_mesh.json`);
      if (metadata && metadata.vertices) {
        const [vertices, faces] = await Promise.all([
          fetchBytes(`${base}/${metadata.vertices}`),
          fetchBytes(`${base}/${metadata.triangles}`),
        ]);
        if (vertices && faces)
          surface = {metadata, vertices: new Float32Array(vertices),
                     faces: new Uint32Array(faces)};
      }
    } catch (problem) {
      surface = null;
    }
    return {parsed, surface};
  }

  async function loadOtherActors(id, project) {
    if (!state.renderer) return;
    const people = (project && project.people) || [];
    const active = Number(project && project.active) || (people[0] && people[0].id) || 1;
    // The root motion belongs to the person the reconstruction ran as; skipping
    // that one (not the active row) keeps a person from being drawn twice.
    const owner = Number(project && project.root_person) || active;
    const others = [];
    for (const person of people) {
      const slot = Number(person.id);
      if (!Number.isFinite(slot) || slot === owner) continue;
      if (!RGB.People.isChecked(person)) continue;
      // The server already knows whether anything was reconstructed for them, so
      // a person without results costs no request.
      if (person.has_motion === false) continue;
      const loaded = await loadActor(id, slot);
      if (!loaded) continue;
      others.push({parsed: loaded.parsed, surface: loaded.surface, slot,
                   colour: actorColour(person.color),
                   name: person.name || `Person ${slot}`});
    }
    state.renderer.setOtherActors(others);
  }

  // The characters the library holds (shared by every project): each one carries, per
  // project, the take the retarget stage wrote for it, which is what the viewport can
  // play beside the motion.
  async function loadCharacters() {
    const select = document.getElementById("select-character");
    if (!select) return;
    let characters = [];
    if (state.projectId) {
      try {
        const answer = await api.get("/api/characters");
        characters = answer.characters || [];
      } catch (problem) {
        characters = [];
      }
    }
    const chosen = select.value;
    select.replaceChildren();
    const none = document.createElement("option");
    none.value = "";
    none.textContent = t("viewport.characterNone");
    select.appendChild(none);
    for (const character of characters) {
      const option = document.createElement("option");
      option.value = character.id;
      option.textContent = character.id;
      select.appendChild(option);
    }
    // A character that went away takes its take with it.
    const kept = characters.some((character) => character.id === chosen);
    select.value = kept ? chosen : "";
    if (!kept && state.renderer && state.renderer.character()) {
      state.renderer.setCharacter(null);
      const label = document.getElementById("label-hide-unmapped");
      if (label) label.hidden = true;
    }
    select.disabled = characters.length === 0;
  }

  // The ARKit weight a shape key's name carries: the same comparison key the engine's
  // `face_arkit::key` uses (case, separators and the `_L` / `L` / `Left` side spellings
  // collapse to one form), so a VRM 1.0 head's `browDownLeft` meets the canonical
  // `browDown_L` column.
  function arkitKey(name) {
    let flat = "";
    for (const letter of String(name))
      if (letter !== "_" && letter !== " " && letter !== "-" && letter !== ".")
        flat += letter.toLowerCase();
    let side = "";
    for (const word of ["left", "right"]) {
      if (flat.length > word.length && flat.endsWith(word)) {
        side = word;
        flat = flat.slice(0, -word.length);
        break;
      }
    }
    if (!side && flat.length > 1 && (flat.endsWith("l") || flat.endsWith("r"))) {
      side = flat.endsWith("l") ? "left" : "right";
      flat = flat.slice(0, -1);
    }
    return `${flat}|${side}`;
  }

  // The project's ARKit-52 track bound to the character's own shape keys: only the keys a
  // weight can drive are kept, as offsets into the rig's delta buffer.
  async function loadCharacterExpression(rig) {
    if (!rig || !state.projectId) return null;
    let document_;
    try {
      const reply = await fetch(`${api.projectPath(state.projectId)}/face_arkit.json`);
      if (!reply.ok) return null;
      document_ = await reply.json();
    } catch (problem) {
      return null;
    }
    const names = document_ && Array.isArray(document_.names) ? document_.names : [];
    const rows = document_ && Array.isArray(document_.weights) ? document_.weights : [];
    if (!names.length || !rows.length) return null;
    const columns = new Map();
    for (let index = 0; index < names.length; index += 1)
      columns.set(arkitKey(names[index]), index);
    const bindings = [];
    for (const mesh of rig.meshes) {
      if (!mesh.shapeDeltas || !mesh.shapeKeys) continue;
      const vertexCount = mesh.positions.length / 3;
      for (let key = 1; key < mesh.shapeKeys.length; key += 1) {
        const column = columns.get(arkitKey(mesh.shapeKeys[key]));
        if (column === undefined) continue;
        bindings.push({deltas: mesh.shapeDeltas, keyOffset: key * vertexCount * 3,
                       vertexBase: mesh.vertexBase, vertexCount, column});
      }
    }
    if (!bindings.length) return null;
    const stride = names.length;
    const weights = new Float32Array(rows.length * stride);
    for (let frame = 0; frame < rows.length; frame += 1) {
      const row = rows[frame];
      if (!Array.isArray(row)) continue;
      for (let column = 0; column < stride && column < row.length; column += 1)
        weights[frame * stride + column] = Number(row[column]) || 0;
    }
    return {weights, stride, frames: rows.length, bindings};
  }

  // The descriptor's skinning, as the renderer needs it: the inverse bind matrices and, per
  // mesh, the bind positions, the triangles and the flat (vertex, bone, weight) influences
  // `rig_import.py` writes.
  function readCharacterRig(document_, buffer) {
    if (!document_ || !buffer) return null;
    const table = new Map();
    for (const entry of document_.buffers || []) table.set(entry.name, entry);    const slice = (name) => {
      const entry = table.get(name);
      if (!entry) return null;
      const width = entry.dtype === "u16" ? 2 : entry.dtype === "u8" ? 1 : 4;
      const bytes = buffer.slice(entry.offset, entry.offset + entry.count * width);
      if (entry.dtype === "u32") return new Uint32Array(bytes);
      if (entry.dtype === "i32") return new Int32Array(bytes);
      if (entry.dtype === "u16") return new Uint16Array(bytes);
      if (entry.dtype === "u8") return new Uint8Array(bytes);
      return new Float32Array(bytes);
    };
    const inverseBind = slice("armature_0_inverse_bind");
    // The rest position of every bone, in the descriptor's Z-up bind space: a skin matrix is
    // the take's world delta applied about that point.
    const restPositions = slice("armature_0_rest");
    if (!inverseBind || !restPositions) return null;
    // A rig authored in inches carries the armature's unit scale in its inverse bind — the
    // world matrix it was inverted from included it — while the mesh and the take are in
    // metres. Folding the scale back into the first three rows leaves a plain rigid bind
    // transform; without it every skinned vertex lands 39.37 times too far from its bone.
    const armature = (document_.armatures || [])[0] || {};
    const unitScale = Number(armature.unit_scale);
    const scaled = Number.isFinite(unitScale) && unitScale > 0 && Math.abs(unitScale - 1) > 1e-9;
    // The descriptor's world is Z-up; the take the scene plays is Y-up, the BVH convention
    // (`retarget_rig` writes (x, z, -y) and the assembly panel converts back the same way).
    // The bind transform is already expressed in the space the take's joints live in — the
    // armature's own matrix carries that conversion — so composing the take's matrix with it
    // directly is what lands a bone's child where the take puts it; adding the basis change a
    // second time only rotates the skin about the wrong axes.
    for (let at = 0; at < inverseBind.length; at += 16) {
      if (!scaled) break;
      for (let row = 0; row < 3; row += 1)
        for (let column = 0; column < 4; column += 1)
          inverseBind[at + row * 4 + column] *= unitScale;
    }
    const meshes = [];
    let vertexBase = 0;
    for (const mesh of document_.meshes || []) {
      const buffers = mesh.buffers || {};
      const positions = slice(buffers.positions);
      const indices = slice(buffers.indices);
      const weights = slice(buffers.weights);
      const pairs = slice(buffers.pairs);
      const base = vertexBase;
      vertexBase += positions ? positions.length / 3 : 0;
      // A prop without skinning would sit at the origin, which reads as a bug.
      if (!positions || !indices || !weights || !pairs || !weights.length) continue;
      const entry = {positions, indices, weights, pairs, vertexBase: base};
      // Shape keys travel with the rig: each key's displacement of the split vertices, so
      // the viewer can apply the project's ARKit weights (`face_arkit.json`) to the face.
      if (buffers.shape_deltas && Array.isArray(mesh.shape_keys) && mesh.shape_keys.length > 1) {
        const deltas = slice(buffers.shape_deltas);
        const count = positions.length / 3;
        if (deltas && deltas.length === mesh.shape_keys.length * count * 3) {
          entry.shapeKeys = mesh.shape_keys.slice();
          entry.shapeDeltas = deltas;
        }
      }
      meshes.push(entry);
    }
    // Bone names in descriptor order: the yaw check matches them against the take's
    // joint names to pair the two rest skeletons up.
    const names = (((document_.armatures || [])[0] || {}).bones || []).map((bone) => bone.name);
    return meshes.length ? {inverseBind, restPositions, meshes, names} : null;
  }

  // The character's baked surface, held whole exactly like the body's: one download, then a
  // frame is a view into it. Streaming a frame per seek looked like the right economy on a
  // 285 MB file and was the wrong one — a network round trip per frame cannot keep up with
  // playback, and the character fell behind the skeleton it belongs to.
  const characterMesh = {metadata: null, faces: null, data: null};

  function ensureCharacterFrame(index) {
    const metadata = characterMesh.metadata;
    const character = state.renderer && state.renderer.character();
    if (!metadata || !character || !characterMesh.data) return;
    const frame = Math.max(0, Math.min(index, metadata.frames - 1));
    const stride = metadata.vertex_count * 3;
    const data = characterMesh.data.subarray(frame * stride, (frame + 1) * stride);
    state.renderer.setCharacterFrame(frame, data);
  }

  async function fetchCharacterFile(id, name, parse, shared) {
    try {
      const response = await fetch(
        shared ? `/api/characters/${encodeURIComponent(id)}/${name}`
               : `${api.projectPath(state.projectId)}/characters/${encodeURIComponent(id)}/${name}`);
      if (!response.ok) return null;
      return await parse(response);
    } catch (problem) {
      return null;
    }
  }

  // A character's motion is produced when the character is played, not when it is assembled:
  // the take is this project's motion retargeted onto that rig, and it is stale whenever the
  // rig, the map or the solver changed after it was written. Assembling edits the map; putting
  // the character on screen — selecting it, pressing play — is what asks for the motion.
  async function characterTakeReceipt(id) {
    try {
      return await api.get(
        `${api.projectPath(state.projectId)}/characters/${encodeURIComponent(id)}/take`);
    } catch (problem) {
      return null;   // no receipt to read: treat the take as not built
    }
  }

  async function buildCharacterTake(id) {
    shell.setStatus("viewport.buildingTake", "", {name: id});
    try {
      // The POST answers with the receipt it wrote, take_stat included: the rebuilt
      // files must be fetched under the new stat, or the browser serves its cached
      // copy of the previous take over the fresh one.
      return await api.post(
        `${api.projectPath(state.projectId)}/characters/${encodeURIComponent(id)}/take`,
        {align_hands: true, fbx: true});
    } catch (problem) {
      shell.setStatus("message.error", "bad", {message: problem.message || String(problem)});
      return null;
    }
  }

  function takeMissing(receipt) {
    return !receipt || !receipt.exists || Boolean(receipt.stale);
  }

  async function selectCharacter(id) {
    const hideLabel = document.getElementById("label-hide-unmapped");
    if (!state.renderer) return;
    if (!id || !state.projectId) {
      state.renderer.setCharacter(null);
      if (hideLabel) hideLabel.hidden = true;
      return;
    }
    try {
      // The animation the viewport plays is built here, on first selection and again whenever
      // what it was made from has changed — never in the assembly panel, which only edits the map.
      let receipt = await characterTakeReceipt(id);
      if (takeMissing(receipt)) {
        receipt = await buildCharacterTake(id);
        if (!receipt) {
          state.renderer.setCharacter(null);
          if (hideLabel) hideLabel.hidden = true;
          return;
        }
      }
      // The take was just rebuilt, or the browser remembers the previous one: the stat the
      // receipt keeps becomes the cache key, so a rebuilt take and its bake can never be
      // drawn over a cached copy of the old files.
      let version = "";
      const stat = receipt && receipt.take_stat;
      if (Array.isArray(stat) && Number.isFinite(Number(stat[1])))
        version = `?v=${encodeURIComponent(String(stat[1]))}`;
      const takeText = await fetchCharacterFile(id, `take.bvh${version}`, (reply) => reply.text());
      if (!takeText) {
        state.renderer.setCharacter(null);
        if (hideLabel) hideLabel.hidden = true;
        shell.setStatus("viewport.noCharacterTake", "bad", {name: id});
        return;
      }
      const parsed = window.BvhView.parseBvh(takeText);
      const [document_, buffer, map] = await Promise.all([
        // The rig, its buffers and the slot map are the library's, shared by every
        // project; the take and the bake beside it are this project's own files.
        fetchCharacterFile(id, `rig.json${version}`, (reply) => reply.json(), true),
        fetchCharacterFile(id, `rig.bin${version}`, (reply) => reply.arrayBuffer(), true),
        // The served name is `map`; `map.json` is the file on disk.
        fetchCharacterFile(id, `map${version}`, (reply) => reply.json(), true),
      ]);
      const rig = document_ && buffer ? readCharacterRig(document_, buffer) : null;
      // The bones the map actually filled: the ones the overlay keeps when the operator asks
      // for the mapped rig alone.
      let mapped = null;
      if (map) {
        mapped = new Set();
        for (const group of [map.body, map.fingers])
          for (const name of Object.values(group || {}))
            if (name) mapped.add(name);
      }
      // The map's Head slot names the take's joint whose rotation carries the face keys.
      let headJoint = -1;
      if (map && map.body && map.body.Head && parsed.joints) {
        const wanted = map.body.Head;
        for (let index = 0; index < parsed.joints.length; index += 1)
          if (parsed.joints[index].name === wanted) { headJoint = index; break; }
      }
      const character = {name: id, parsed, rig, mapped, headJoint, expression: null};
      if (rig) character.expression = await loadCharacterExpression(rig);
      // A baked surface beside the take is what the standard person gets, and it is what the
      // viewport prefers: skinning in the browser costs about 45 ms a frame.
      characterMesh.metadata = null;
      characterMesh.faces = null;
      characterMesh.data = null;
      const metadata = await fetchCharacterFile(id, `char_mesh.json${version}`,
                                                (reply) => reply.json());
      const faces = metadata
        ? await fetchCharacterFile(id, `char_faces.u32${version}`, (reply) => reply.arrayBuffer())
        : null;
      const vertices = metadata
        ? await fetchCharacterFile(id, `char_vertices.f32${version}`, (reply) => reply.arrayBuffer())
        : null;
      if (metadata && faces && vertices) {
        characterMesh.metadata = metadata;
        characterMesh.faces = new Uint32Array(faces);
        characterMesh.data = new Float32Array(vertices);
        character.mesh = {metadata, faces: characterMesh.faces};
      }
      // The surface's texture coordinates and per-triangle material, when the bake recorded
      // them: with both, the viewport draws the model's own skin instead of a tint.
      const uvBytes = characterMesh.metadata && characterMesh.metadata.uv
        ? await fetchCharacterFile(id, `${characterMesh.metadata.uv}${version}`,
                                   (reply) => reply.arrayBuffer()) : null;
      const materialBytes = characterMesh.metadata && characterMesh.metadata.material
        ? await fetchCharacterFile(id, `${characterMesh.metadata.material}${version}`,
                                   (reply) => reply.arrayBuffer()) : null;
      character.uv = uvBytes ? new Float32Array(uvBytes) : null;
      character.material = materialBytes ? new Uint32Array(materialBytes) : null;
      // One decoded image per material slot, from the files the import copied beside the
      // character. A material with no readable image stays null and draws white.
      character.textures = null;
      if (character.uv && character.material && document_ && document_.meshes &&
          document_.meshes.length) {
        const slots = (document_.meshes[0].materials || []);
        const images = await Promise.all(slots.map(async (slot) => {
          const file = slot && slot.textures && slot.textures.length ? slot.textures[0].file : "";
          if (!file) return null;
          try {
            const blob = await fetchCharacterFile(
              id, `textures/${encodeURIComponent(file)}${version}`, (reply) => reply.blob(),
              true);
            return blob ? await createImageBitmap(blob) : null;
          } catch (problem) {
            return null;
          }
        }));
        if (images.some((image) => image)) character.textures = images;
      }
      state.renderer.setCharacter(character);
      if (hideLabel) hideLabel.hidden = false;
      if (characterMesh.metadata) ensureCharacterFrame(state.renderer.state.frame);
      shell.setStatus("viewport.characterReady", "ok", {name: id});
    } catch (problem) {
      state.renderer.setCharacter(null);
      if (hideLabel) hideLabel.hidden = true;
      shell.setStatus("message.error", "bad", {message: problem.message || String(problem)});
    }
  }

  // Camera Preview is offered only when the project carries a camera track, and a
  // project that loses it falls back to the user view.
  function applyCameraAvailability() {
    const option = document.querySelector('#view-combo option[value="camera"]');
    if (!option || !state.renderer) return;
    const available = Boolean(state.renderer.state.cameras);
    option.disabled = !available;
    if (!available && state.renderer.state.view === "camera") {
      state.renderer.setView("perspective");
      const combo = document.getElementById("view-combo");
      if (combo) combo.value = "perspective";
    }
  }

  // The correction floor is the plane the last correction run grounded to; the
  // viewport draws its reference square and the height readout from it.
  async function loadAppliedFloor(id) {
    if (!state.renderer) return;
    try {
      const body = await api.get(`${api.projectPath(id)}/correction`);
      const floor = body && Number.isFinite(Number(body.applied_floor))
        ? Number(body.applied_floor) : 0;
      state.renderer.setFloor(floor, {
        auto: !body || body.applied_auto_floor !== false,
        enabled: !body || body.enabled !== false,
      });
    } catch (problem) {
      state.renderer.setFloor(0);
    }
  }

  async function loadRunOptions(id) {
    try {
      applyRunOptions(await api.get(`${api.projectPath(id)}/options`));
    } catch (problem) {
      /* older servers have no options route; the defaults still work */
    }
  }

  function wireRunOptions() {
    if (wireRunOptions.done) return;
    wireRunOptions.done = true;
    const save = async (control, payload) => {
      if (!state.projectId) {
        shell.setStatus("message.noProject", "bad");
        return;
      }
      const previous = control.value;
      try {
        const updated = await api.post(`${api.projectPath(state.projectId)}/options`, payload);
        applyRunOptions(updated);
        // The answer is the options document, not the project: re-reading the
        // project is what keeps the strip, the timeline and the freshness of the
        // recorded motion in step with the new settings.
        await refreshProject();
        const stages = (state.project && state.project.stages) || {};
        const stale = stages.flowhmr && stages.flowhmr.fresh === false;
        shell.setStatus(stale ? "message.optionsChanged" : "message.optionsSaved", "ok");
      } catch (problem) {
        control.value = previous;
        shell.setStatus("message.error", "bad", {message: problem.message});
      }
    };
    const sampling = document.getElementById("flow-sampling");
    if (sampling)
      sampling.addEventListener("change",
        () => save(sampling, {camera_interval: Number(sampling.value)}));
    const resources = document.getElementById("resource-mode");
    if (resources)
      resources.addEventListener("change",
        () => save(resources, {compute_mode: resources.value}));
    // The face stage's switch: a checkbox, so it saves itself rather than going through `save`,
    // which reads `.value`. Off means the chain skips the landmarker; \"再次运行脸部\" still runs it.
    const face = document.getElementById("toggle-face-track");
    if (face)
      face.addEventListener("change", async () => {
        if (!state.projectId) {
          shell.setStatus("message.noProject", "bad");
          return;
        }
        const wanted = face.checked;
        try {
          applyRunOptions(await api.post(`${api.projectPath(state.projectId)}/options`,
                                         {face: wanted}));
          shell.setStatus("message.optionsSaved", "ok");
        } catch (problem) {
          face.checked = !wanted;
          shell.setStatus("message.error", "bad", {message: problem.message});
        }
      });
    // The face landmarker backend: MediaPipe, SMIRK with a fallback, or SMIRK only.
    // It saves itself like the face switch, and the next face re-run picks it up.
    const faceBackend = document.getElementById("face-backend");
    if (faceBackend)
      faceBackend.addEventListener("change",
        () => save(faceBackend, {face_backend: faceBackend.value}));
    // GNM refinement settings: Adam steps against the GLR landmarks, and whether
    // the identity and/or focal length are refined too (first 100 frames).
    const gnmFit = document.getElementById("gnm-fit-steps");
    if (gnmFit)
      gnmFit.addEventListener("change", () => {
        const steps = Math.max(0, Math.min(20000, Math.round(Number(gnmFit.value) || 0)));
        save(gnmFit, {face_gnm_fit: steps});
      });
    const gnmTemporal = document.getElementById("gnm-temporal-steps");
    if (gnmTemporal)
      gnmTemporal.addEventListener("change", () => {
        const steps = Math.max(0, Math.min(20000, Math.round(Number(gnmTemporal.value) || 0)));
        save(gnmTemporal, {face_gnm_temporal: steps});
      });
    const gnmCalibration = document.getElementById("gnm-calibration-steps");
    if (gnmCalibration)
      gnmCalibration.addEventListener("change", () => {
        const steps = Math.max(0, Math.min(20000, Math.round(Number(gnmCalibration.value) || 0)));
        save(gnmCalibration, {face_gnm_calibration: steps});
      });
    const gnmIdentity = document.getElementById("toggle-gnm-fit-identity");
    if (gnmIdentity)
      gnmIdentity.addEventListener("change", async () => {
        try {
          applyRunOptions(await api.post(`${api.projectPath(state.projectId)}/options`,
                                         {face_gnm_fit_identity: gnmIdentity.checked}));
          shell.setStatus("message.optionsSaved", "ok");
        } catch (problem) {
          gnmIdentity.checked = !gnmIdentity.checked;
          shell.setStatus("message.error", "bad", {message: problem.message});
        }
      });
    const gnmFocal = document.getElementById("toggle-gnm-fit-focal");
    if (gnmFocal)
      gnmFocal.addEventListener("change", async () => {
        try {
          applyRunOptions(await api.post(`${api.projectPath(state.projectId)}/options`,
                                         {face_gnm_fit_focal: gnmFocal.checked}));
          shell.setStatus("message.optionsSaved", "ok");
        } catch (problem) {
          gnmFocal.checked = !gnmFocal.checked;
          shell.setStatus("message.error", "bad", {message: problem.message});
        }
      });
  }

  // The finger pass is one project option; the checkbox only mirrors it.
  async function loadHandsOption(id) {
    const toggle = document.getElementById("toggle-hamer");
    if (!toggle) return;
    try {
      const body = await api.get(`${api.projectPath(id)}/hands`);
      toggle.checked = body.hamer !== false;
    } catch (problem) {
      /* keep the default when the route is unavailable */
    }
  }

  async function openProject(id) {
    if (!id) return;
    // A reload after a job keeps the frame the user was looking at.
    const resumed = state.projectId === id ? state.frame : 0;
    state.projectId = id;
    const project = await projectDetail(id);
    if (!project) {
      shell.setStatus("message.error", "bad", {message: `no project ${id}`});
      return;
    }
    state.project = project;
    // The timeline always spans the whole clip; `person_frames` is the working
    // range the stages run on, exactly like the original window's trim.
    const clipFrames = Math.max(0, Number(project.frames) || 0);
    const window_ = windowRange(project);
    state.takeBegin = window_[0];
    state.windowEnd = window_[1];
    state.frames = clipFrames;
    shell.state.project = project.id;
    // The assembly dialog survives the switch; it reloads the character's take
    // for the new project on its own.
    RGB.Assembly.projectChanged();
    // The stage character keeps dancing the previous project's take otherwise: the
    // dropdown remembers *which* character is worn, and re-selecting it re-fetches
    // that character's take — building one first when this project has none — from
    // the project that is now open.
    const worn = (document.getElementById("select-character") || {}).value || "";
    if (worn) selectCharacter(worn);
    shell.setProjectTitle(describeLabel(project));
    const url = new URL(location.href);
    url.searchParams.set("project", id);
    history.replaceState(null, "", url);
    await refreshProject();

    // The clip, the people strip, the sidebar and the timeline describe the
    // project, so they are set up whether or not a motion has been exported yet;
    // only the 3D viewport needs one.
    // Playback from the previous project has to end with its Motion: its loop
    // would otherwise keep advancing frames while the transport button only
    // toggles the instance below — pause would look dead and the view would
    // keep flickering.
    if (state.motion && state.motion.stop) state.motion.stop();
    if (clipDriver) {
      cancelAnimationFrame(clipDriver);
      clipDriver = 0;
    }
    if (elements.clip && !elements.clip.paused) elements.clip.pause();
    elements.play.textContent = t("timeline.play");
    state.motion = RGB.Motion({projectId: id});
    state.motion.on("frame", (index) => showFrame((state.takeBegin || 0) + index));
    state.motion.on("contacts", (document_) => state.renderer.setContacts(document_));
    state.motion.on("cameras", (document_) => {
      state.renderer.setCameras(document_);
      applyCameraAvailability();
    });
    wireTransport();
    wireViewport();
    wireClipViewport();
    loadClip();
    loadTracking();
    loadFace();
    loadGnm();
    RGB.Sidebar.load(state.project);
    loadHandsOption(id);
    loadRunOptions(id);
    wireRunOptions();
    applyActorStyle();
    loadAppliedFloor(id);
    elements.clipFps.textContent = t("movie.fps", {fps: Number(project.fps || 0).toFixed(2)});
    const clipName = document.getElementById("clip-name");
    if (clipName) clipName.textContent = (project && project.name) || "";
    updateClipLabel();
    RGB.Timeline.init({
      motion: state.motion,
      canvas: document.getElementById("timeline"),
      onSeek: seekTo,
      onTrim: (start, end) => setTrim(start, end),
      clipLabel: (project && project.name) || projectId(id),
      trim: window_,
      project: state.project,
    });

    let hasMotion = true;
    try {
      await state.motion.load();
    } catch (problem) {
      hasMotion = false;
      shell.setStatus(problem.code === "no-motion" ? "message.saveFirst" : "message.error",
                      "bad", {message: problem.message});
      elements.viewportEmpty.hidden = false;
    }
    if (hasMotion) {
      state.renderer.setMotion(state.motion.state.parsed);
      applyWorkspace(state.project);
      elements.viewportEmpty.hidden = true;
      state.renderer.setSurface(state.motion.state.surface || null);
      state.renderer.setContacts(state.motion.state.contacts || null);
      state.renderer.setCameras(state.motion.state.cameras || null);
      applyCameraAvailability();
      loadOtherActors(id, state.project);
      loadCharacters();
    } else if (state.renderer) {
      // A project without a motion carries neither other actors nor a camera
      // track, so the preview cannot stay on from the previous one.
      state.renderer.setOtherActors([]);
      state.renderer.setCameras(null);
      state.renderer.setCharacter(null);
      applyCameraAvailability();
      loadCharacters();
    }
    // The clip, the timeline and the person boxes work without a motion too.
    state.frames = clipFrames || totalFrames();
    // `?frame=N` deep-links to a frame (1-based, like the transport spin box).
    const linked = new URL(location.href).searchParams.get("frame");
    const linkedFrame = linked ? Math.max(0, Number(linked) - 1) : null;
    // A trimmed project opens inside its window: outside it there is neither
    // tracking nor motion, so the clip would show with no boxes on it.
    const first = state.takeBegin || 0;
    const last = Math.max(first, (state.windowEnd || state.frames) - 1);
    let start = Number.isFinite(linkedFrame) ? linkedFrame : resumed;
    if (start < first || start > last) start = first;
    showFrame(Math.min(start, Math.max(0, state.frames - 1)));
    watchLayout();
    shell.setStatus("footer.ready", "");
  }

  function projectId(id) {
    return String(id).split("/")[0];
  }

  // Exports are named after the person, like the reference: characters Windows
  // forbids become underscores and a device name is prefixed.
  function exportStem(value) {
    const stem = String(value || "").replace(/[<>:"/\|?*]/g, "_")
      .replace(/^[ .]+/, "").replace(/[ .]+$/, "");
    if (!stem) return "Person";
    const head = stem.split(".")[0];
    return /^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])$/i.test(head) ? `_${stem}` : stem;
  }

  // A take is one interval of that person's motion, so it carries the number the
  // People strip shows.
  function exportName(project) {
    const people = (project && project.people) || [];
    const active = Number(project && project.active) || (people[0] && people[0].id) || 1;
    const person = people.find((entry) => Number(entry.id) === active);
    let stem = exportStem(person && person.name);
    const takes = (person && person.takes) || [];
    const index = takes.findIndex((take) => take.project === (project && project.id));
    if (index >= 0) stem += `_take_${String(index + 1).padStart(2, "0")}`;
    return stem;
  }

  // `person_frames` is the project's working window; without one the window is
  // the whole clip.
  function windowRange(project) {
    const frames = Math.max(1, Number(project && project.frames) || 1);
    const range = project && project.person_frames;
    if (Array.isArray(range) && range.length === 2) {
      const begin = Math.max(0, Math.min(frames - 1, Number(range[0]) || 0));
      const end = Math.max(begin + 1, Math.min(frames, Number(range[1]) || frames));
      return [begin, end];
    }
    return [0, frames];
  }

  // The box overlay and the timeline are sized from pixels, so a resized panel
  // has to repaint both before the user sees a stale frame.
  let layoutObserver = null;
  function watchLayout() {
    const stage = document.getElementById("clip-stage");
    if (!layoutObserver && typeof ResizeObserver === "function") {
      layoutObserver = new ResizeObserver(() => {
        applyClipView();
        RGB.Timeline.repaint();
      });
    }
    if (layoutObserver && stage && !watchLayout.stage) {
      layoutObserver.observe(stage);
      watchLayout.stage = stage;
    }
    if (layoutObserver && !watchLayout.timeline) {
      const timeline = document.getElementById("timeline");
      if (timeline) {
        layoutObserver.observe(timeline);
        watchLayout.timeline = timeline;
      }
    }
  }

  function showFrame(frame) {
    const motion = state.motion;
    const parsed = motion && motion.state.parsed;
    const fps = parsed ? 1 / parsed.frameTime : (Number(state.project && state.project.fps) || 30);
    const last = Math.max(0, (state.frames || 0) - 1);
    // The page works in clip frames; the motion covers only the trimmed window.
    const value = Math.max(0, Math.min(last, Math.round(Number(frame) || 0)));
    state.frame = value;
    elements.frameSpin.value = String(value + 1);
    elements.seconds.textContent = t("timeline.seconds", {
      time: (value / fps).toFixed(2),
      total: ((state.frames || 0) / fps).toFixed(2),
    });
    const index = value - (state.takeBegin || 0);
    if (parsed && index >= 0 && index < parsed.frames.length && state.renderer)
      state.renderer.setFrame(index);
    ensureCharacterFrame(index);
    ensureGnmFrame(index);
    RGB.Timeline.onFrame(value);
    drawOverlays(index);
    if (elements.clip && !elements.clip.hidden && elements.clip.readyState >= 2) {
      const wanted = value / fps;
      if (Math.abs(elements.clip.currentTime - wanted) > 0.2)
        elements.clip.currentTime = wanted;
    }
  }

  // The footer reads the working range, as the original's did.
  function updateClipLabel() {
    if (!elements.timelineClip) return;
    const range = windowRange(state.project);
    const fps = Number(state.project && state.project.fps) || 30;
    elements.timelineClip.textContent = t("timeline.clip", {
      range: `${range[0] + 1}–${range[1]}`,
      seconds: ((range[1] - range[0]) / fps).toFixed(2),
    });
  }

  // --- clip and overlays -------------------------------------------------------
  function loadClip() {
    const clip = elements.clip;
    if (!clip || !state.project) return;
    resetClipView();
    const show = () => {
      if (clip.readyState < 2) return;
      clip.hidden = false;
      elements.clipEmpty.dataset.i18n = "header.noProject";
      elements.clipEmpty.hidden = true;
      elements.clipOverlay.hidden = !document.getElementById("toggle-overlays").checked;
      const tools = document.getElementById("clip-tools");
      if (tools) tools.hidden = false;
      redrawOverlays();
    };
    clip.addEventListener("loadeddata", show, {once: true});
    clip.addEventListener("seeked", show);
    clip.addEventListener("error", () => {
      clip.hidden = true;
      const tools = document.getElementById("clip-tools");
      if (tools) tools.hidden = true;
      // A browser without H.264 support cannot show the clip at all; say so in
      // the panel and in the status line instead of "open a video".
      elements.clipEmpty.dataset.i18n = "message.clipUnsupported";
      elements.clipEmpty.textContent = t("message.clipUnsupported");
      elements.clipEmpty.hidden = false;
      shell.setStatus("message.clipUnsupported", "bad");
    }, {once: true});
    // A browser that only reads the metadata never decodes a frame, so the clip
    // stays hidden until something asks for one; seeking to the first frame does.
    clip.addEventListener("loadedmetadata", () => {
      if (clip.readyState >= 2) {
        show();
        return;
      }
      try {
        clip.currentTime = Math.min(0.001, (clip.duration || 1) / 2);
      } catch (problem) { /* playback will decode it instead */ }
    }, {once: true});
    clip.src = `${api.projectPath(state.projectId)}/input.mp4`;
    clip.load();
  }

  async function loadTracking() {
    try {
      state.tracking = await api.get(`${api.projectPath(state.projectId)}/tracking.json`);
    } catch (problem) {
      state.tracking = null;
    }
    redrawOverlays();
  }

  // The face stage's 478-point mesh, in clip pixels. It travels as the `.npy` the stage wrote
  // rather than through JSON: a take is 478 points per frame, which is megabytes of numbers.
  async function loadFace() {
    const toggle = document.getElementById("toggle-face");
    const label = document.getElementById("label-face");
    const viewLabel = document.getElementById("label-face-view");
    const viewToggle = document.getElementById("toggle-face-view");
    state.face = null;
    if (label) label.hidden = true;
    if (viewLabel) viewLabel.hidden = true;
    if (state.renderer) state.renderer.setFace(null);
    if (!state.project || !state.project.has_face) {
      redrawOverlays();
      return;
    }
    try {
      const reply = await fetch(`${api.projectPath(state.projectId)}/face_landmarks.npy`);
      if (!reply.ok) throw new Error(`HTTP ${reply.status}`);
      state.face = parseNpyFloat32(await reply.arrayBuffer());
    } catch (problem) {
      state.face = null;
    }
    if (label) label.hidden = !state.face;
    if (toggle && state.face) toggle.checked = true;
    if (viewLabel) viewLabel.hidden = !state.face;
    if (state.renderer) state.renderer.setFace(state.face ? {points: state.face} : null);
    // The viewport's own toggle is project state; a project that just gained a track has the
    // stored setting applied by `applyWorkspace`, so only the first sight of it turns it on.
    if (viewToggle && state.face && state.renderer && !state.renderer.state.overlays.face) {
      viewToggle.checked = true;
      state.renderer.setOverlay("face", true);
    }
    redrawOverlays();
  }

  // GNM preview data: the head mesh topology and per-frame posed vertices for the 3-D
  // viewport (the server runs the C++ GNM forward over face_gnm.npz), and the 729 GLR
  // sample landmarks for the clip overlay. Loaded lazily when an overlay is switched on.
  function gnmOverlayOn() {
    for (const id of ["toggle-gnm-head", "toggle-gnm-points"]) {
      const box = document.getElementById(id);
      if (box && box.checked) return true;
    }
    return false;
  }

  function loadGnm() {
    const has = Boolean(state.project && state.project.has_gnm);
    for (const id of ["label-gnm-head", "label-gnm-points", "label-gnm-sample"]) {
      const label = document.getElementById(id);
      if (label) label.hidden = !has;
    }
    state.gnmMesh = null;
    state.gnmMeshPromise = null;
    state.gnmHeadFrames = new Map();
    state.gnmHeadPending = new Set();
    state.gnmSample2d = null;
    state.gnmSamplePromise = null;
    const headToggle = document.getElementById("toggle-gnm-head");
    const pointsToggle = document.getElementById("toggle-gnm-points");
    const sampleToggle = document.getElementById("toggle-gnm-sample");
    if (headToggle) headToggle.checked = false;
    if (pointsToggle) pointsToggle.checked = false;
    if (sampleToggle) sampleToggle.checked = false;
    if (state.renderer) {
      state.renderer.setOverlay("gnmHead", false);
      state.renderer.setOverlay("gnmPoints", false);
      state.renderer.setGnmMesh(null);
    }
  }

  async function loadGnmMesh() {
    if (state.gnmMesh) return state.gnmMesh;
    if (!state.project || !state.project.has_gnm) return null;
    if (state.gnmMeshPromise) return state.gnmMeshPromise;
    const project = state.projectId;
    state.gnmMeshPromise = (async () => {
      try {
        const reply = await fetch(`${api.projectPath(project)}/gnm/mesh`);
        if (!reply.ok) throw new Error(`HTTP ${reply.status}`);
        const buffer = await reply.arrayBuffer();
        if (state.projectId !== project) return null;
        const view = new DataView(buffer);
        if (buffer.byteLength < 16) throw new Error("short mesh header");
        const vertexCount = view.getUint32(0, true);
        const triangleCount = view.getUint32(4, true);
        const landmarkCount = view.getUint32(8, true);
        const frames = view.getUint32(12, true);
        let offset = 16;
        if (buffer.byteLength !== 16 + (triangleCount * 3 + landmarkCount) * 4)
          throw new Error("mesh payload size mismatch");
        const triangles = new Uint32Array(buffer, offset, triangleCount * 3);
        offset += triangleCount * 3 * 4;
        const landmarks = new Uint32Array(buffer, offset, landmarkCount);
        const mesh = {vertexCount, triangleCount, landmarkCount, frames, triangles,
                      landmarks};
        state.gnmMesh = mesh;
        if (state.renderer) state.renderer.setGnmMesh(mesh);
        return mesh;
      } catch (problem) {
        state.gnmMesh = null;
        return null;
      } finally {
        state.gnmMeshPromise = null;
      }
    })();
    return state.gnmMeshPromise;
  }

  async function requestGnmFrame(frame, mesh) {
    if (state.gnmHeadFrames.has(frame) || state.gnmHeadPending.has(frame)) return;
    state.gnmHeadPending.add(frame);
    const project = state.projectId;
    try {
      const reply = await fetch(`${api.projectPath(project)}/gnm/head?frame=${frame}`);
      if (!reply.ok) throw new Error(`HTTP ${reply.status}`);
      const data = new Float32Array(await reply.arrayBuffer());
      if (state.projectId !== project) return;
      if (data.length !== mesh.vertexCount * 3) throw new Error("unexpected vertex count");
      state.gnmHeadFrames.set(frame, data);
      while (state.gnmHeadFrames.size > 128) {
        const oldest = state.gnmHeadFrames.keys().next().value;
        if (oldest === frame) break;
        state.gnmHeadFrames.delete(oldest);
      }
      state.renderer.setGnmFrame(frame, data);
    } catch (problem) {
      /* the target frame simply stays without a head mesh */
    } finally {
      state.gnmHeadPending.delete(frame);
    }
  }

  // Playback needs the next frames before they are shown: request a short look-ahead
  // window, bounded by the in-flight requests so scrubbing stays responsive.
  function prefetchGnmFrames(center, mesh) {
    for (let ahead = 1; ahead <= 6; ahead += 1) {
      if (state.gnmHeadPending.size >= 4) break;
      const frame = center + ahead;
      if (frame < 0 || frame >= mesh.frames) continue;
      if (state.gnmHeadFrames.has(frame) || state.gnmHeadPending.has(frame)) continue;
      requestGnmFrame(frame, mesh);
    }
  }

  async function ensureGnmFrame(index) {
    if (!state.project || !state.project.has_gnm || !state.renderer) return;
    if (!gnmOverlayOn()) return;
    const mesh = state.gnmMesh || (await loadGnmMesh());
    if (!mesh) return;
    const frame = Math.max(0, Math.min(index | 0, mesh.frames - 1));
    if (!Number.isFinite(frame)) return;
    const cached = state.gnmHeadFrames.get(frame);
    if (cached) {
      state.renderer.setGnmFrame(frame, cached);
    } else {
      requestGnmFrame(frame, mesh);
    }
    prefetchGnmFrames(frame, mesh);
  }

  async function loadGnmSample2d() {
    if (state.gnmSample2d) return true;
    if (!state.project || !state.project.has_gnm) return false;
    if (state.gnmSamplePromise) return state.gnmSamplePromise;
    const project = state.projectId;
    state.gnmSamplePromise = (async () => {
      try {
        const reply = await fetch(`${api.projectPath(project)}/gnm/landmarks2d`);
        if (!reply.ok) throw new Error(`HTTP ${reply.status}`);
        const data = new Float32Array(await reply.arrayBuffer());
        if (state.projectId !== project) return false;
        state.gnmSample2d = data;
        return true;
      } catch (problem) {
        state.gnmSample2d = null;
        return false;
      } finally {
        state.gnmSamplePromise = null;
      }
    })();
    return state.gnmSamplePromise;
  }

  // A `.npy` holding one float32 array: the header is a literal dict whose length the file
  // states, so the data starts at 10 + that length (12 + for the 2-byte version).
  function parseNpyFloat32(buffer) {
    const bytes = new Uint8Array(buffer);
    if (bytes.length < 128 || bytes[0] !== 0x93) return null;
    const major = bytes[6];
    const headerLength = major === 1
      ? bytes[8] | (bytes[9] << 8)
      : bytes[8] | (bytes[9] << 8) | (bytes[10] << 16) | (bytes[11] << 24);
    const offset = (major === 1 ? 10 : 12) + headerLength;
    if (offset >= bytes.length) return null;
    return new Float32Array(buffer, offset, Math.floor((bytes.length - offset) / 4));
  }

  function redrawOverlays() {
    drawOverlays((state.frame || 0) - (state.takeBegin || 0));
  }

  function drawOverlays(frame) {
    const canvas = elements.clipOverlay;
    const clip = elements.clip;
    if (!canvas || !clip) return;
    const width = clip.clientWidth;
    const height = clip.clientHeight;
    if (!width || !height) return;
    const ratio = window.devicePixelRatio || 1;
    const pixelsW = Math.round(width * ratio);
    const pixelsH = Math.round(height * ratio);
    if (canvas.width !== pixelsW || canvas.height !== pixelsH) {
      canvas.width = pixelsW;
      canvas.height = pixelsH;
    }
    const context = canvas.getContext("2d");
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, width, height);
    if (canvas.hidden) return;
    const toggle = document.getElementById("toggle-face");
    const faceOn = Boolean(state.face && toggle && toggle.checked);
    const gnmToggle = document.getElementById("toggle-gnm-sample");
    const gnmSampleOn = Boolean(state.gnmSample2d && gnmToggle && gnmToggle.checked);
    if (!state.tracking && !faceOn && !gnmSampleOn) return;
    const sourceWidth = (state.tracking && state.tracking.width) || clip.videoWidth || width;
    const sourceHeight = (state.tracking && state.tracking.height) || clip.videoHeight || height;
    // The clip is drawn with `object-fit: contain`, so it is letterboxed inside the
    // element; the boxes are in clip pixels and belong on the picture itself.
    const fit = Math.min(width / sourceWidth, height / sourceHeight);
    const fitLeft = (width - sourceWidth * fit) / 2;
    const fitTop = (height - sourceHeight * fit) / 2;
    // Apply the same zoom/pan the CSS transform gives the video, but inside the draw
    // transform, so the overlay is rendered at device resolution (sharp strokes) instead
    // of being a scaled-up bitmap. The video scales about the stage centre, so a point p
    // on the fit maps to origin + pan + zoom*(p - origin).
    const view = state.clipView;
    const originX = width / 2, originY = height / 2;
    const scale = fit * view.zoom;
    const left = view.zoom * fitLeft + originX * (1 - view.zoom) + view.panX;
    const top = view.zoom * fitTop + originY * (1 - view.zoom) + view.panY;
    // A take's tracking is already trimmed to its window, so the boxes are
    // indexed in the same frames the timeline shows.
    const index = Math.round(Number(frame) || 0);
    if (state.tracking) {
      // Every person the people stage found, in their own colour; the active row is
      // drawn thicker so it is clear whose motion the viewport is editing.
      const people = Array.isArray(state.tracking.people) && state.tracking.people.length
        ? state.tracking.people
        : [{id: state.tracking.person, color: "", boxes: state.tracking.boxes}];
      for (const person of people) {
        const box = person.boxes && person.boxes[index];
        if (!Array.isArray(box) || !box.every(Number.isFinite)) continue;
        const active = Number(person.id) === Number(state.tracking.person);
        context.strokeStyle = person.color || "#56b6a7";
        context.lineWidth = active ? 2.5 : 1.5;
        context.strokeRect(left + box[0] * scale, top + box[1] * scale,
                           (box[2] - box[0]) * scale, (box[3] - box[1]) * scale);
      }
    }
    if (faceOn) {
      drawFaceMesh(context, index, scale, left, top);
    }
    if (gnmSampleOn) drawGnmSample2d(context, index, scale, left, top);
  }

  // The GNM backend's 729 GLR sample landmarks (the fitter's observations) as dots on the clip.
  const GNM_LANDMARK_COUNT = 729;
  function drawGnmSample2d(context, index, scale, left, top) {
    const points = state.gnmSample2d;
    if (!points) return;
    const frames = Math.floor(points.length / (GNM_LANDMARK_COUNT * 2));
    if (index < 0 || index >= frames) return;
    const base = index * GNM_LANDMARK_COUNT * 2;
    context.fillStyle = "rgba(255, 196, 92, 0.95)";
    for (let point = 0; point < GNM_LANDMARK_COUNT; point += 1) {
      const x = points[base + point * 2];
      const y = points[base + point * 2 + 1];
      if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
      context.fillRect(left + x * scale - 1.2, top + y * scale - 1.2, 2.4, 2.4);
    }
  }

  // The face stage's mesh on the clip: MediaPipe's tessellation over its 478 landmarks, which
  // is what makes a tracked expression visible at all — the 3D viewport draws the body surface
  // and has no face of its own.
  const FACE_STRIDE = 478 * 3;
  function drawFaceMesh(context, index, scale, left, top) {
    const mesh = window.RGB && window.RGB.FaceMesh;
    const points = state.face;
    if (!mesh || !points) return;
    const frames = Math.floor(points.length / FACE_STRIDE);
    // The mesh is written for the take's own frames, like its tracking boxes: outside that
    // window there is nothing to draw, and clamping would paste a stale mesh onto another
    // picture — which reads as a badly tracked face, not as a frame with no track.
    if (index < 0 || index >= frames) return;
    const base = index * FACE_STRIDE;
    const trace = (pairs) => {
      const path = new Path2D();
      for (let pair = 0; pair < pairs.length; pair += 2) {
        const a = base + pairs[pair] * 3;
        const b = base + pairs[pair + 1] * 3;
        path.moveTo(left + points[a] * scale, top + points[a + 1] * scale);
        path.lineTo(left + points[b] * scale, top + points[b + 1] * scale);
      }
      return path;
    };
    // A pale wireframe with the eyes, brows, lips and outline over it: at the size the clip
    // panel usually has, the tessellation alone reads as a blob on the face, so it is only
    // drawn once the face is big enough to show it.
    let minX = Infinity;
    let maxX = -Infinity;
    for (let point = 0; point < FACE_STRIDE; point += 24) {
      const x = points[base + point];
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
    }
    if (Number.isFinite(minX) && (maxX - minX) * scale >= 90) {
      context.lineWidth = 1;
      context.strokeStyle = "rgba(120, 255, 170, 0.28)";
      context.stroke(trace(mesh.pairs));
    }
    context.lineWidth = 1.6;
    context.strokeStyle = "rgba(190, 255, 210, 0.9)";
    context.stroke(trace(mesh.contours));
  }

  // --- clip view (zoom / pan) --------------------------------------------------
  // The clip is letterboxed by `object-fit: contain`. Zooming scales the whole
  // stage picture (video and its overlay together) about the pointer, and a
  // middle-button drag pans it, clamped so the picture always covers the stage.
  const CLIP_ZOOM_MIN = 1;
  const CLIP_ZOOM_MAX = 8;

  // Keeps the point under (clientX, clientY) fixed while the zoom changes; with no
  // point (the slider) it zooms about the stage centre.
  function setClipZoom(zoom, clientX, clientY) {
    const stage = document.getElementById("clip-stage");
    if (!stage) return;
    const view = state.clipView;
    const rect = stage.getBoundingClientRect();
    const ox = rect.width / 2, oy = rect.height / 2;
    const cx = clientX == null ? ox : clientX - rect.left;
    const cy = clientY == null ? oy : clientY - rect.top;
    const z1 = Math.max(CLIP_ZOOM_MIN, Math.min(CLIP_ZOOM_MAX, zoom));
    const dx = cx - ox, dy = cy - oy;
    view.panX = dx - (z1 / view.zoom) * (dx - view.panX);
    view.panY = dy - (z1 / view.zoom) * (dy - view.panY);
    view.zoom = z1;
    applyClipView();
  }

  function applyClipView() {
    const clip = elements.clip;
    const stage = document.getElementById("clip-stage");
    if (!clip || !stage) return;
    const view = state.clipView;
    if (view.zoom <= CLIP_ZOOM_MIN + 1e-4) {
      view.zoom = CLIP_ZOOM_MIN;
      view.panX = 0;
      view.panY = 0;
    }
    // The scaled picture reaches (zoom-1)/2 of the stage beyond each edge, so a pan
    // that stays inside that never exposes empty stage behind it.
    const rect = stage.getBoundingClientRect();
    const maxX = (view.zoom - 1) * rect.width / 2;
    const maxY = (view.zoom - 1) * rect.height / 2;
    view.panX = Math.max(-maxX, Math.min(maxX, view.panX));
    view.panY = Math.max(-maxY, Math.min(maxY, view.panY));
    clip.style.transform =
      `translate(${view.panX}px, ${view.panY}px) scale(${view.zoom})`;
    const slider = document.getElementById("clip-zoom");
    if (slider && document.activeElement !== slider) slider.value = String(view.zoom);
    // The overlay carries the zoom/pan in its own draw transform, so it must redraw.
    redrawOverlays();
  }

  function resetClipView() {
    state.clipView.zoom = 1;
    state.clipView.panX = 0;
    state.clipView.panY = 0;
    applyClipView();
  }

  function wireClipViewport() {
    if (wireClipViewport.done) return;
    wireClipViewport.done = true;
    const stage = document.getElementById("clip-stage");
    if (!stage) return;

    // Scroll zooms toward the pointer; preventDefault stops the page scrolling.
    stage.addEventListener("wheel", (event) => {
      if (elements.clip.hidden) return;
      event.preventDefault();
      setClipZoom(state.clipView.zoom * Math.exp(-event.deltaY * 0.0015),
                  event.clientX, event.clientY);
    }, {passive: false});

    // Middle-button drag pans. The pointer is captured so the drag survives leaving
    // the stage, and the auxclick is swallowed so the browser's autoscroll stays off.
    let drag = null;
    stage.addEventListener("pointerdown", (event) => {
      if (event.button !== 1 || elements.clip.hidden) return;
      event.preventDefault();
      drag = {id: event.pointerId, x: event.clientX, y: event.clientY,
              panX: state.clipView.panX, panY: state.clipView.panY};
      try { stage.setPointerCapture(event.pointerId); } catch (problem) { /* no capture */ }
    });
    stage.addEventListener("pointermove", (event) => {
      if (!drag || event.pointerId !== drag.id) return;
      state.clipView.panX = drag.panX + (event.clientX - drag.x);
      state.clipView.panY = drag.panY + (event.clientY - drag.y);
      applyClipView();
    });
    const endDrag = (event) => {
      if (!drag || event.pointerId !== drag.id) return;
      try { stage.releasePointerCapture(event.pointerId); } catch (problem) { /* gone */ }
      drag = null;
    };
    stage.addEventListener("pointerup", endDrag);
    stage.addEventListener("pointercancel", endDrag);
    stage.addEventListener("auxclick", (event) => {
      if (event.button === 1) event.preventDefault();
    });

    const slider = document.getElementById("clip-zoom");
    if (slider) slider.addEventListener("input",
      () => setClipZoom(Number(slider.value) || 1, null, null));
    const center = document.getElementById("action-clip-center");
    if (center) center.addEventListener("click", resetClipView);
  }

  // --- transport ---------------------------------------------------------------
  // Every control that changes the frame goes through here, so a project without
  // a delivered motion still scrubs its clip and its boxes.
  function seekTo(frame) {
    const last = Math.max(0, (state.frames || 0) - 1);
    const value = Math.max(0, Math.min(last, Math.round(Number(frame) || 0)));
    const begin = state.takeBegin || 0;
    const parsed = state.motion && state.motion.state.parsed;
    if (parsed) {
      // Inside the window the motion drives the frame; outside it the clip does,
      // so the playhead still lands where the pointer is.
      const index = value - begin;
      if (index >= 0 && index < parsed.frames.length) {
        state.motion.seek(index);
        return;
      }
    }
    showFrame(value);
  }

  // The clip drives the playhead while a project has no motion yet.
  let clipDriver = 0;
  function driveClip() {
    const clip = elements.clip;
    if (!clip || clip.paused) {
      clipDriver = 0;
      return;
    }
    const fps = Number(state.project && state.project.fps) || 30;
    const frame = Math.floor(clip.currentTime * fps);
    if (frame !== state.frame) showFrame(frame);
    if (frame >= (state.windowEnd || totalFrames()) - 1) {
      clip.pause();
      clipDriver = 0;
      elements.play.textContent = t("timeline.play");
      return;
    }
    clipDriver = requestAnimationFrame(driveClip);
  }

  // Pressing play is the test run: a character whose take went stale while it sat on screen —
  // the map was edited after it was selected — is rebuilt and reloaded before the motion runs.
  function refreshStaleCharacter() {
    const select = document.getElementById("select-character");
    const id = select && select.value;
    if (!id || !state.projectId) return;
    characterTakeReceipt(id).then((receipt) => {
      if (!takeMissing(receipt)) return;
      buildCharacterTake(id).then((built) => {
        if (built) reloadCharacter(id);
      });
    });
  }

  function wireTransport() {
    if (wireTransport.done) return;
    wireTransport.done = true;
    elements.play.addEventListener("click", () => {
      const parsed = state.motion && state.motion.state.parsed;
      if (parsed) {
        const playing = state.motion.toggle();
        elements.play.textContent = playing ? t("timeline.pause") : t("timeline.play");
        if (playing) refreshStaleCharacter();
        if (elements.clip && !elements.clip.hidden) {
          if (playing) elements.clip.play().catch(() => {});
          else elements.clip.pause();
        }
        return;
      }
      // Without a motion the clip is the clock: it still plays, inside the trim.
      const clip = elements.clip;
      if (!clip || clip.hidden) return;
      if (!clip.paused) {
        clip.pause();
        elements.play.textContent = t("timeline.play");
        return;
      }
      const fps = Number(state.project && state.project.fps) || 30;
      const begin = (state.takeBegin || 0) / fps;
      if (clip.currentTime < begin - 0.01 || clip.currentTime >= ((state.windowEnd || 0) / fps)) {
        clip.currentTime = begin;
      }
      clip.play().catch(() => {});
      elements.play.textContent = t("timeline.pause");
      refreshStaleCharacter();
      if (!clipDriver) clipDriver = requestAnimationFrame(driveClip);
    });
    document.getElementById("tl-first").addEventListener("click", () => seekTo(state.takeBegin || 0));
    document.getElementById("tl-prev").addEventListener("click", () => seekTo(state.frame - 1));
    document.getElementById("tl-next").addEventListener("click", () => seekTo(state.frame + 1));
    document.getElementById("tl-last").addEventListener("click",
      () => seekTo(Math.max(0, (state.windowEnd || totalFrames()) - 1)));
    // `change` fires on blur and on the spinner arrows; `input` fires while typing.
    elements.frameSpin.addEventListener("change",
      () => seekTo((Number(elements.frameSpin.value) || 1) - 1));
    let spinTimer = 0;
    elements.frameSpin.addEventListener("input", () => {
      window.clearTimeout(spinTimer);
      spinTimer = window.setTimeout(
        () => seekTo((Number(elements.frameSpin.value) || 1) - 1), 200);
    });
    elements.speed.addEventListener("change", () => {
      const rate = Number(elements.speed.value) || 1;
      if (state.motion) state.motion.setRate(rate);
      // The clip is the clock's picture, so it runs at the same speed.
      if (elements.clip) elements.clip.playbackRate = rate;
    });
  }

  // --- viewport ----------------------------------------------------------------
  function wireViewport() {
    if (wireViewport.done) return;
    wireViewport.done = true;
    const renderer = state.renderer;
    document.getElementById("toggle-bones").addEventListener("change", (event) => {
      renderer.setOverlay("bones", event.target.checked);
      saveWorkspace();
    });
    document.getElementById("toggle-grid").addEventListener("change", (event) => {
      renderer.setOverlay("grid", event.target.checked);
      saveWorkspace();
    });
    document.getElementById("toggle-floor").addEventListener("change", (event) => {
      renderer.setOverlay("correctionFloor", event.target.checked);
      saveWorkspace();
    });
    document.getElementById("toggle-path").addEventListener("change", (event) => {
      renderer.setOverlay("motionPath", event.target.checked);
      saveWorkspace();
    });
    document.getElementById("toggle-lock").addEventListener("change", (event) => {
      renderer.setOverlay("locks", event.target.checked);
      saveWorkspace();
    });
    document.getElementById("toggle-names").addEventListener("change", (event) => {
      renderer.setOverlay("names", event.target.checked);
      saveWorkspace();
    });
    document.getElementById("toggle-face-view").addEventListener("change", (event) => {
      renderer.setOverlay("face", event.target.checked);
      saveWorkspace();
    });
    const gnmHeadToggle = document.getElementById("toggle-gnm-head");
    if (gnmHeadToggle)
      gnmHeadToggle.addEventListener("change", (event) => {
        renderer.setOverlay("gnmHead", event.target.checked);
        saveWorkspace();
        if (event.target.checked)
          ensureGnmFrame(state.frame - (state.takeBegin || 0));
      });
    const gnmPointsToggle = document.getElementById("toggle-gnm-points");
    if (gnmPointsToggle)
      gnmPointsToggle.addEventListener("change", (event) => {
        renderer.setOverlay("gnmPoints", event.target.checked);
        saveWorkspace();
        if (event.target.checked)
          ensureGnmFrame(state.frame - (state.takeBegin || 0));
      });
    const gnmSampleToggle = document.getElementById("toggle-gnm-sample");
    if (gnmSampleToggle)
      gnmSampleToggle.addEventListener("change", async (event) => {
        if (event.target.checked) await loadGnmSample2d();
        redrawOverlays();
      });
    const gnmHeadOffsetInput = document.getElementById("gnm-head-offset");
    if (gnmHeadOffsetInput)
      gnmHeadOffsetInput.addEventListener("change", () => {
        const value = Number(gnmHeadOffsetInput.value);
        const clamped = Number.isFinite(value) ? Math.max(-5, Math.min(5, value)) : 1;
        gnmHeadOffsetInput.value = String(clamped);
        renderer.setGnmHeadLayout({offset: clamped});
        saveWorkspace();
      });
    const gnmHeadScaleInput = document.getElementById("gnm-head-scale");
    if (gnmHeadScaleInput)
      gnmHeadScaleInput.addEventListener("change", () => {
        const value = Number(gnmHeadScaleInput.value);
        const clamped = Number.isFinite(value) ? Math.max(0.2, Math.min(3, value)) : 1;
        gnmHeadScaleInput.value = String(clamped);
        renderer.setGnmHeadLayout({scale: clamped});
        saveWorkspace();
      });
    document.getElementById("toggle-follow").addEventListener("change", (event) => {
      renderer.setOverlay("followActor", event.target.checked);
      saveWorkspace();
    });
    document.getElementById("toggle-overlays").addEventListener("change", (event) => {
      elements.clipOverlay.hidden = !event.target.checked;
      redrawOverlays();
    });
    const faceToggle = document.getElementById("toggle-face");
    if (faceToggle) faceToggle.addEventListener("change", () => redrawOverlays());
    document.getElementById("view-combo").addEventListener("change", (event) => {
      const wanted = event.target.value;
      // Camera Preview needs a reconstructed camera track.
      if (wanted === "camera" && !renderer.state.cameras) {
        event.target.value = "perspective";
        renderer.setView("perspective");
        shell.setStatus("message.noCamera", "bad");
        return;
      }
      renderer.setView(wanted);
    });
    document.getElementById("action-frame-all").addEventListener("click", () => renderer.frameAll());
    // The character the viewport plays. The list is re-read whenever the control is used, so a
    // character imported while the page is open shows up without a reload.
    const characterSelect = document.getElementById("select-character");
    if (characterSelect) {
      characterSelect.addEventListener("focus", () => loadCharacters());
      characterSelect.addEventListener("pointerdown", () => loadCharacters());
      characterSelect.addEventListener("change", () => selectCharacter(characterSelect.value));
    }
    const hideUnmapped = document.getElementById("toggle-hide-unmapped");
    if (hideUnmapped)
      hideUnmapped.addEventListener("change", () => {
        if (renderer) renderer.setHideUnmapped(hideUnmapped.checked);
      });
    const characterTexture = document.getElementById("toggle-character-texture");
    if (characterTexture)
      characterTexture.addEventListener("change", () => {
        if (renderer) renderer.setCharacterTextured(characterTexture.checked);
      });
    document.getElementById("action-tl-frame-all").addEventListener("click", () => {
      RGB.Timeline.frameAll && RGB.Timeline.frameAll();
    });
    const frameTake = document.getElementById("action-tl-frame-take");
    if (frameTake)
      frameTake.addEventListener("click", () => {
        RGB.Timeline.frameTake && RGB.Timeline.frameTake();
      });
  }

  // Trimming writes a take (the engine has no sub-range analysis) and opens it.
  // Dragging the trim grips sets the project's working range: the stages run on
  // it, it survives a reload, and nothing is copied.
  async function setTrim(start, end) {
    const id = state.projectId;
    if (!id || !(end > start)) return;
    try {
      const body = await api.post(`${api.projectPath(id)}/trim`, {start, end});
      if (body) state.project = body;
      state.takeBegin = start;
      state.windowEnd = end;
      shell.setProjectTitle(describeLabel(state.project));
      RGB.Timeline.setTrim([start, end]);
      updateClipLabel();
      const stages = (state.project && state.project.stages) || {};
      const stale = ["people", "flowhmr", "correct", "export"]
        .some((name) => stages[name] && stages[name].fresh === false);
      if (stale) shell.setStatus("message.trimChanged", "ok");
      else shell.setStatus("footer.ready", "");
      seekTo(Math.max(start, Math.min(end - 1, state.frame)));
    } catch (problem) {
      shell.setStatus("message.error", "bad", {message: problem.message});
    }
  }

  // --- jobs --------------------------------------------------------------------
  // A face deliverable: the server writes it from `face_params.npz` and the browser saves what
  // it wrote. The stage's output is the only input, so there is no staleness to track here.
  async function exportFace(route, file) {
    const project = state.project;
    const id = typeof project === "string" ? project : project && project.id;
    if (!id) return;
    try {
      await api.post(`${api.projectPath(id)}/${route}`, {});
    } catch (problem) {
      shell.setStatus("message.error", "bad", {message: api.localize(problem)});
      return;
    }
    downloadFile(id, file, file);
  }

  // The native FLAME head: the server runs the FLAME forward over the take and, when Blender
  // is provisioned, builds the animated head into a `.blend`. Both are offered as downloads
  // here; the head is scaled at the origin, so this is run + download, not a viewport render.
  // `from === "arkit"` drives it from this take's ARKit-52 weights through the fitted map
  // instead of the SMIRK coefficients, writing flame_arkit_coeff.npz as the mapped data.
  async function runFlame(from) {
    const id = state.project && state.project.id;
    if (!id) {
      shell.setStatus("message.noProject", "bad");
      return;
    }
    let receipt = null;
    try {
      receipt = await api.post(`${api.projectPath(id)}/face/flame`, from ? {from} : {});
    } catch (problem) {
      shell.setStatus("message.error", "bad", {message: api.localize(problem)});
      return;
    }
    await refreshProject();
    const listing = document.getElementById("flame-downloads");
    if (listing) {
      listing.textContent = "";
      const add = (file) => {
        const link = document.createElement("a");
        link.href = `${api.projectPath(id)}/${file}`;
        link.download = file;
        link.textContent = file;
        listing.appendChild(link);
      };
      if (receipt && receipt.source === "arkit_map") add("flame_arkit_coeff.npz");
      add("flame.npz");
      if (receipt && receipt.blend) add(receipt.blend);
      listing.hidden = false;
    }
    shell.setStatus("message.flameDone", "good");
  }

  // One unified face track: the ARKit-52 weights, the head pose values and a reference to the
  // FLAME coefficients in a single file, so a rig, an ARKit head and the FLAME head all read
  // the same source. Written on request from the face stage's artifact.
  async function runFaceTrack() {
    const id = state.project && state.project.id;
    if (!id) {
      shell.setStatus("message.noProject", "bad");
      return;
    }
    try {
      await api.post(`${api.projectPath(id)}/face/track`, {});
    } catch (problem) {
      shell.setStatus("message.error", "bad", {message: api.localize(problem)});
      return;
    }
    await refreshProject();
    const listing = document.getElementById("facetrack-downloads");
    if (listing) {
      listing.textContent = "";
      const link = document.createElement("a");
      link.href = `${api.projectPath(id)}/face_track.json`;
      link.download = "face_track.json";
      link.textContent = "face_track.json";
      listing.appendChild(link);
      listing.hidden = false;
    }
    shell.setStatus("message.faceTrackDone", "good");
  }

  // The face Blender project: the head is submitted here, judged by the server against ARKit's
  // 52 shapes, and — when it passes — given this project's expression track and saved as a
  // `.blend` the browser downloads. A head that fails is refused with the names it lacks.
  async function exportFaceBlend(input) {
    const project = state.project;
    const id = typeof project === "string" ? project : project && project.id;
    if (!id) return;
    const picked = input && input.files && input.files[0];
    if (!picked) {
      shell.setStatus("dialog.export.faceBlendNoHead", "bad");
      return;
    }
    try {
      const target = `/api/characters?name=${encodeURIComponent(picked.name)}`;
      const reply = await fetch(target, {method: "POST", body: picked});
      if (!reply.ok) {
        const text = (await reply.text()).trim();
        let message = text;
        try {
          message = JSON.parse(text).error || text;
        } catch (problem) { /* a plain-text refusal is already the message */ }
        throw new Error(message || `upload failed (${reply.status})`);
      }
      const answer = await reply.json();
      const receipt = await api.post(`${api.projectPath(id)}/face/blend`,
                                     {vrm: (answer && answer.name) || picked.name});
      downloadFile(id, receipt.file || "face.blend", receipt.file || "face.blend");
      shell.setStatus("dialog.export.faceBlendDone", "good", {head: picked.name});
    } catch (problem) {
      shell.setStatus("message.error", "bad", {message: api.localize(problem)});
    }
  }

  async function startJob(from, options) {
    // The project the job names comes from the page's own state, so it has to be
    // a real project document: a run-settings answer or a cleared panel would
    // otherwise post a request with no project at all.
    const id = state.project && state.project.id;
    if (!id) {
      shell.setStatus("message.noProject", "bad");
      return null;
    }
    try {
      const job = await api.post("/api/jobs", {project: id, from});
      state.job = job;
      state.jobStartedAt = Date.now();
      shell.setStatus("footer.jobQueued", "", {});
      elements.progress.dataset.mode = "running";
      pollJob(job.id, options);
      return job;
    } catch (problem) {
      shell.setStatus("message.error", "bad", {message: problem.message});
      return null;
    }
  }

  async function pollJob(id, options) {
    const cancelButton = document.getElementById("action-cancel");
    cancelButton.disabled = false;
    let state_ = "queued";
    while (state_ === "queued" || state_ === "running") {
      await new Promise((resolve) => setTimeout(resolve, 1000));
      let detail;
      try {
        detail = await api.get(`/api/jobs/${id}`);
      } catch (problem) {
        break;
      }
      state_ = detail.state;
      const tail = (detail.log || "").trim().split(/\r?\n/).filter(Boolean).pop() || "";
      const stage = detail.progress;
      // A stage that reports `progress <done> <total> <label>` drives the bar; the
      // rest of the chain gets the indeterminate pulse.
      if (stage && stage.total > 0) {
        shell.setTask(`${stage.label || ""} ${stage.current}/${stage.total}`.trim());
        shell.setProgress(stage.current / stage.total);
        elements.progress.dataset.mode = "running";
      } else {
        shell.setTask(tail);
        shell.setProgress(null);
        elements.progress.dataset.mode = "running";
      }
      if (state_ === "queued") shell.setStatus("footer.jobQueued", "", {});
      else if (state_ === "running")
        shell.setStatus("footer.jobRunning", "", {stage: tail.split(" ")[0] || ""});
    }
    cancelButton.disabled = true;
    elements.progress.dataset.mode = "";
    const seconds = ((Date.now() - state.jobStartedAt) / 1000).toFixed(1);
    if (state_ === "finished") shell.setStatus("footer.jobDone", "ok", {seconds});
    else if (state_ === "cancelled") shell.setStatus("footer.jobFailed", "bad", {message: "cancelled"});
    else {
      const tail = shell.state.lastTail || "";
      // The Blender stage fails with the script's own English line; the whole-body head
      // refusal is worth naming in the user's language.
      const message = tail.indexOf("whole-body model") >= 0
        ? t("dialog.export.faceHeadWholeBody") : tail;
      shell.setStatus("footer.jobFailed", "bad", {message: message || state_});
    }
    await refreshProject();
    // The motion a finished job rewrote makes the on-screen character's take stale.
    // reloadMotion re-opens the project, and re-selecting the worn character is what
    // rebuilds a stale take — firing a second build here raced it and could leave the
    // bake gone, so the rebuild is left to that one path.
    if (options && options.then) options.then(state_);
    else if (state_ === "finished") reloadMotion();
  }

  async function reloadMotion() {
    if (!state.projectId) return;
    const id = state.projectId;
    await openProject(id);
  }

  function cancelJob() {
    if (!state.job) return;
    api.post(`/api/jobs/${state.job.id}/cancel`).catch(() => {});
  }

  // --- dialogs -----------------------------------------------------------------
  function openProjectDialog() {
    shell.openDialog({
      titleKey: "dialog.openProject",
      async render(body) {
        const note = document.createElement("p");
        note.className = "dialog-text";
        note.textContent = t("dialog.openProject.hint");
        body.appendChild(note);
        let projects = [];
        try {
          projects = await api.get("/api/projects");
        } catch (problem) {
          projects = [];
        }
        if (!projects.length) {
          const empty = document.createElement("p");
          empty.className = "dialog-text";
          empty.textContent = t("dialog.openProject.empty");
          body.appendChild(empty);
          return;
        }
        const list = document.createElement("div");
        list.className = "dialog-list";
        for (const project of projects) {
          const row = document.createElement("div");
          row.className = "dialog-row";
          const label = document.createElement("button");
          label.className = "dialog-open";
          label.textContent = describeLabel(project);
          label.addEventListener("click", () => {
            document.querySelectorAll(".dialog-overlay").forEach((node) => node.remove());
            RGB.Shell.state.dialogs.length = 0;
            openProject(project.id);
          });
          row.appendChild(label);
          // Two steps: retiring a project is the biggest thing this page can do to somebody's
          // work, and it was the only destructive action with no confirmation at all.
          const retire = document.createElement("button");
          retire.className = "button small";
          retire.dataset.project = project.id;
          retire.textContent = t("dialog.openProject.retire");
          retire.title = t("dialog.openProject.retireNote");
          let armed = false;
          retire.addEventListener("click", async () => {
            if (!armed) {
              armed = true;
              retire.classList.add("armed");
              retire.textContent = t("dialog.openProject.retireConfirm");
              return;
            }
            try {
              await api.del(api.projectPath(project.id));
              shell.setStatus("message.retired", "ok");
              row.remove();
            } catch (problem) {
              shell.setStatus("message.error", "bad", {message: problem.message});
            }
          });
          row.appendChild(retire);
          list.appendChild(row);
          for (const take of project.takes || []) {
            const takeRow = document.createElement("div");
            takeRow.className = "dialog-row take";
            const takeLabel = document.createElement("button");
            takeLabel.className = "dialog-open";
            takeLabel.textContent = `${t("dialog.openProject.take")} ` +
              `${take.person_frames ? `${take.person_frames[0] + 1}–${take.person_frames[1]}` : take.id}` +
              ` · ${take.frames}`;
            takeLabel.addEventListener("click", () => {
              document.querySelectorAll(".dialog-overlay").forEach((node) => node.remove());
              RGB.Shell.state.dialogs.length = 0;
              openProject(take.rel || `${project.id}/takes/${take.id}`);
            });
            takeRow.appendChild(takeLabel);
            list.appendChild(takeRow);
          }
        }
        body.appendChild(list);
      },
      buttons: [{labelKey: "dialog.close"}],
    });
  }

  function exportDialog() {
    if (!state.project) {
      shell.setStatus("message.noProject", "bad");
      return;
    }
    const project = state.project;
    shell.openDialog({
      titleKey: "dialog.export",
      render(body) {
        const row = (labelKey, control) => {
          const element = document.createElement("label");
          element.className = "side-row";
          const text = document.createElement("span");
          text.textContent = t(labelKey);
          element.append(text, control);
          body.appendChild(element);
          return element;
        };
        const format = document.createElement("select");
        format.className = "wide";
        format.id = "export-format";
        // Blender is provisioned by whoever runs the server, so the bundle option is
        // only offered when the deployment actually has one.
        const tools = (state.health && state.health.tools) || {};
        const blenderReady = !state.health || !tools.blender || Boolean(tools.blender.ready);
        for (const [value, key] of [
          ["bvh", "dialog.export.formatBvh"],
          ["fbx", "dialog.export.formatFbx"],
          ["blend", "dialog.export.formatBlend"],
          ["vmd", "dialog.export.formatVmd"],
          ["npz", "dialog.export.formatNpz"],
          ["vrma", "dialog.export.formatVrma"],
        ]) {
          const option = document.createElement("option");
          option.value = value;
          option.textContent = t(key);
          if (value === "blend" && !blenderReady) {
            option.disabled = true;
            option.title = t("note.blendUnavailable");
          }
          format.appendChild(option);
        }
        row("dialog.export.format", format);
        format.value = "bvh";

        const profile = document.createElement("select");
        profile.className = "wide";
        profile.id = "export-profile";
        for (const [value, key] of [["generic", "dialog.export.profileGeneric"],
                                    ["biped", "dialog.export.profileBiped"]]) {
          const option = document.createElement("option");
          option.value = value;
          option.textContent = t(key);
          profile.appendChild(option);
        }
        row("dialog.export.profile", profile);

        const tpose = document.createElement("input");
        tpose.type = "checkbox";
        row("dialog.export.tpose", tpose);

        const origin = document.createElement("input");
        origin.type = "checkbox";
        origin.title = t("dialog.export.origin");
        row("dialog.export.origin", origin);

        const symmetric = document.createElement("input");
        symmetric.type = "checkbox";
        symmetric.title = t("dialog.export.symmetric");
        row("dialog.export.symmetric", symmetric);

        // Both belong to the Blender project: the surface the person actually had,
        // and whether the checked people end up in one file instead of one each.
        const mesh = document.createElement("input");
        mesh.type = "checkbox";
        mesh.id = "export-mesh";
        mesh.title = t("dialog.export.meshNote");
        row("dialog.export.mesh", mesh);

        const scene = document.createElement("input");
        scene.type = "checkbox";
        scene.id = "export-scene";
        scene.title = t("dialog.export.sceneNote");
        row("dialog.export.scene", scene);

        // The GNM Head v4 mesh with the face stage's per-frame expression, mounted on the
        // body's head in the Blender project; only a project with a GNM face solve has it.
        const gnmHead = document.createElement("input");
        gnmHead.type = "checkbox";
        gnmHead.id = "export-gnm-head";
        gnmHead.title = t("dialog.export.gnmHeadNote");
        const gnmHeadRow = row("dialog.export.gnmHead", gnmHead);
        if (!project.has_gnm) gnmHeadRow.hidden = true;

        // Temporary test option: a generated Rigify Human rig (bones only) in the Blender
        // project, its face controls keyed from the same face track.
        const rigifyRig = document.createElement("input");
        rigifyRig.type = "checkbox";
        rigifyRig.id = "export-rigify-rig";
        rigifyRig.title = t("dialog.export.rigifyRigNote");
        row("dialog.export.rigifyRig", rigifyRig);

        // Which camera the deliverable carries, and whether the FBX animates it. The tracked
        // view is the one the motion was reconstructed against; the shared scene camera is the
        // one a cast's actors were placed in.
        const camera = document.createElement("input");
        camera.type = "checkbox";
        camera.id = "export-camera";
        camera.title = t("dialog.export.cameraNote");
        row("dialog.export.camera", camera);

        const cameraSource = document.createElement("select");
        cameraSource.className = "wide";
        cameraSource.id = "export-camera-source";
        for (const [value, key] of [["source", "dialog.export.cameraSourceSource"],
                                    ["scene", "dialog.export.cameraSourceScene"]]) {
          const option = document.createElement("option");
          option.value = value;
          option.textContent = t(key);
          cameraSource.appendChild(option);
        }
        row("dialog.export.cameraSource", cameraSource);

        // How much of the camera's real travel the export keeps: the tracked movement is
        // centimetres of a hand-held shot, and the reference scales it rather than dropping it.
        const cameraMove = document.createElement("input");
        cameraMove.type = "number";
        cameraMove.min = "0";
        cameraMove.max = "100";
        cameraMove.step = "5";
        cameraMove.value = "100";
        cameraMove.className = "compact";
        cameraMove.id = "export-camera-move";
        cameraMove.title = t("dialog.export.cameraMoveNote");
        row("dialog.export.cameraMove", cameraMove);

        // The MMD model. Two formats use it: the VMD deliverable, and a Blender project whose
        // body is the character instead of the recorded surface. The model is one of the files
        // already uploaded to this project — the page picks it by name, never by path.
        const useMmd = document.createElement("input");
        useMmd.type = "checkbox";
        useMmd.id = "export-mmd";
        useMmd.title = t("dialog.export.useMmdNote");
        row("dialog.export.useMmd", useMmd);
        const pmx = document.createElement("select");
        pmx.className = "wide";
        pmx.id = "export-pmx";
        row("dialog.export.pmx", pmx);
        // How the root travels, for the MMD motion: the take's whole path, or the height alone
        // with the horizontal frozen — an engine that drives the root itself gets the path
        // twice otherwise, and the character slides.
        const rootMotion = document.createElement("select");
        rootMotion.className = "wide";
        rootMotion.id = "export-root-motion";
        rootMotion.title = t("dialog.export.rootMotionNote");
        for (const [value, key] of [["reference", "dialog.export.rootTravel"],
                                    ["in-place", "dialog.export.rootInPlace"]]) {
          const option = document.createElement("option");
          option.value = value;
          option.textContent = t(key);
          rootMotion.appendChild(option);
        }
        row("dialog.export.rootMotion", rootMotion);
        // The face deliverables read the face stage's output rather than the take, so they are
        // their own row rather than a format the format picker pretends to switch.
        const faceRow = document.createElement("div");
        faceRow.className = "dialog-buttons";
        for (const [route, file, labelKey, noteKey] of [
          ["face/arkit", "face_arkit.json", "sidebar.faceArkit", "note.faceArkit"],
          ["face/rig", "face_rig.json", "sidebar.faceRig", "note.faceRig"],
        ]) {
          const button = document.createElement("button");
          button.type = "button";
          button.className = "button";
          button.textContent = t(labelKey);
          button.title = t(noteKey);
          button.addEventListener("click", () => exportFace(route, file));
          faceRow.appendChild(button);
        }
        row("dialog.export.faceExport", faceRow);
        // One submission instead of a folder of JSONs: the head goes in, the project comes out.
        // The server judges it against ARKit's 52 shapes and refuses a head that cannot show them.
        const blendRow = document.createElement("div");
        blendRow.className = "dialog-buttons";
        const headPick = document.createElement("input");
        headPick.type = "file";
        headPick.accept = ".vrm,.glb,.gltf,.fbx";
        headPick.className = "assembly-file";
        headPick.id = "export-face-head";
        headPick.title = t("note.faceBlend");
        const blendButton = document.createElement("button");
        blendButton.type = "button";
        blendButton.className = "button";
        blendButton.id = "export-face-blend";
        blendButton.textContent = t("dialog.export.faceBlend");
        blendButton.title = t("note.faceBlend");
        blendButton.addEventListener("click", () => exportFaceBlend(headPick));
        blendRow.append(headPick, blendButton);
        row("dialog.export.faceBlendHead", blendRow);
        // The head for the main export uploads the moment it is picked, so the export button
        // only waits for the promise; a refusal (a name the server rejects) shows here while
        // the dialog is still open. The name the server stored feeds `face_head` in body.read.
        let headUploadName = "";
        headPick.addEventListener("change", () => {
          const picked = headPick.files && headPick.files[0];
          if (!picked) {
            headUploadName = "";
            delete body.headUpload;
            return;
          }
          const target = `/api/characters?name=${encodeURIComponent(picked.name)}`;
          body.headUpload = (async () => {
            try {
              const reply = await fetch(target, {method: "POST", body: picked});
              if (!reply.ok) {
                const text = (await reply.text()).trim();
                let message = text;
                try {
                  message = JSON.parse(text).error || text;
                } catch (problem) { /* a plain-text refusal is already the message */ }
                throw new Error(message || `upload failed (${reply.status})`);
              }
              const answer = await reply.json();
              headUploadName = (answer && answer.name) || picked.name;
              vmdStatus.textContent = t("dialog.export.faceHeadUploaded", {name: headUploadName});
            } catch (problem) {
              headUploadName = "";
              vmdStatus.textContent = api.localize(problem);
              throw problem;
            }
          })();
        });
        const vmdStatus = document.createElement("span");
        vmdStatus.className = "panel-note";
        vmdStatus.id = "export-vmd-status";
        // The models offered are the characters assembled here, from any file the importer
        // takes (PMX/PMD, VRM, GLB/GLTF, FBX), by name. An upload nobody assembled is not a
        // deliverable target, so this list does not offer it — the model is configured in the
        // rig panel, and the export only picks it.
        // Which assembled character each model came from: the VMD is then built from that
        // character's take, which already carries the retarget's hand alignment, foot pitch and
        // root-motion choice, instead of the raw body take.
        const modelCharacters = {};
        const modelKinds = {};
        const loadModels = async (preferred) => {
          let answer = null;
          try {
            answer = await RGB.Api.get("/api/characters/models");
          } catch (problem) {
            answer = null;
          }
          const models = (answer && answer.models) || [];
          pmx.replaceChildren();
          for (const model of models) {
            const option = document.createElement("option");
            option.value = model.name;
            option.textContent = model.character ? `${model.name} · ${model.character}`
                                                 : model.name;
            if (model.faces > 0)
              option.textContent += ` · ${t("dialog.export.faceExpressions", {n: model.faces})}`;
            if (model.kind) modelKinds[model.name] = model.kind;
            if (model.character) modelCharacters[model.name] = model.character;
            pmx.appendChild(option);
          }
          if (!models.length) {
            const option = document.createElement("option");
            option.value = "";
            option.textContent = t("dialog.export.pmxNone");
            pmx.appendChild(option);
          }
          pmx.disabled = models.length === 0;
          if (preferred && models.some((model) => model.name === preferred)) pmx.value = preferred;
        };
        body.appendChild(vmdStatus);
        loadModels();
        // The project remembers the model it last exported to, the way it remembers every other
        // export choice; the route hands its name back in the last receipt.
        RGB.Api.get(`${RGB.Api.projectPath(project.id)}/vmd`).then((receipt) => {
          if (receipt && receipt.pmx_name) loadModels(receipt.pmx_name);
          // The root-motion choice is remembered where it was used, on the VMD's own receipt.
          if (receipt && receipt.root_motion === "in-place") rootMotion.value = "in-place";
          // A file built from inputs that have since changed still loads in MMD and still
          // animates something else, so the status line says so before it is opened.
          if (receipt && receipt.exists && receipt.stale)
            vmdStatus.textContent = t("dialog.export.vmdStale");
        }).catch(() => {});

        const name = document.createElement("input");
        name.type = "text";
        name.className = "wide";
        name.id = "export-name";
        name.value = `${exportName(project)}.bvh`;
        row("dialog.export.fileName", name);

        // One stage pass delivers both files; the choice only picks the download.
        const syncFormat = () => {
          const choice = format.value;
          // The Blender bundle is a folder of files, so it travels as a zip.
          profile.disabled = choice !== "bvh";
          mesh.disabled = choice !== "blend";
          scene.disabled = choice !== "blend";
          gnmHead.disabled = choice !== "blend" || !project.has_gnm;
          rigifyRig.disabled = choice !== "blend";
          camera.disabled = choice !== "fbx";
          const poseOnly = choice === "bvh" || choice === "vmd" || choice === "npz" ||
            choice === "vrma";
          cameraSource.disabled = poseOnly;
          cameraMove.disabled = poseOnly;
          useMmd.disabled = choice !== "blend";
          // The face head only rides along on a Blender project; the separate face-project
          // button next to it stays usable in every format.
          headPick.disabled = choice !== "blend";
          // The model only matters to the two character-carrying formats: the VMD itself (PMX
          // models only), and a Blender project that swaps the recorded body for the character.
          if (choice === "vmd") {
            // A VMD is an MMD file, so only a PMX character can be its target.
            const offerPmx = Array.from(pmx.options).some((option) => Boolean(option.value) &&
                                                           modelKinds[option.value] === "pmx");
            pmx.disabled = !offerPmx;
          } else {
            pmx.disabled = !(choice === "blend" && useMmd.checked && pmx.options.length > 0);
          }
          // Root motion is a property of the MMD motion file, not of the Blender bundle.
          rootMotion.disabled = choice !== "vmd";
          const extension = choice === "fbx" ? ".fbx"
            : choice === "blend" ? ".zip" : choice === "vmd" ? ".vmd"
            : choice === "npz" ? ".npz" : choice === "vrma" ? ".vrma" : ".bvh";
          name.value = name.value.replace(/\.(bvh|fbx|zip|vmd|npz|vrma)$/i, "") + extension;
        };
        useMmd.addEventListener("change", syncFormat);
        format.addEventListener("change", syncFormat);
        syncFormat();

        if (project.bvh_current === false) {
          const stale = document.createElement("p");
          stale.className = "dialog-text warn";
          stale.textContent = t("dialog.export.stale");
          body.appendChild(stale);
        }

        // A function cannot live in `dataset` (it stringifies), so the reader is a
        // plain property of the body element the button handler is handed.
        body.read = () => ({format: format.value, profile: profile.value,
                            tpose: tpose.checked, origin: origin.checked,
                            symmetric: symmetric.checked, mesh: mesh.checked,
                            scene: scene.checked, camera: camera.checked,
                            camera_source: cameraSource.value,
                            camera_move: Number(cameraMove.value),
                            mmd: useMmd.checked, model: pmx.value, name: name.value,
                            root_motion: rootMotion.value,
                            character: modelCharacters[pmx.value] || "",
                            face_head: headUploadName, gnm_head: gnmHead.checked,
                            rigify_rig: rigifyRig.checked});
        api.get(`${api.projectPath(project.id)}/export`).then((settings) => {
          profile.value = settings.profile || "generic";
          tpose.checked = Boolean(settings.tpose);
          origin.checked = Boolean(settings.origin);
          symmetric.checked = Boolean(settings.symmetric);
          mesh.checked = Boolean(settings.mesh);
          scene.checked = Boolean(settings.scene);
          gnmHead.checked = Boolean(settings.gnm_head);
          rigifyRig.checked = Boolean(settings.rigify_rig);
          camera.checked = Boolean(settings.camera);
          if (settings.camera_source === "scene") cameraSource.value = "scene";
          useMmd.checked = Boolean(settings.mmd);
          if (typeof settings.camera_move === "number") cameraMove.value = String(settings.camera_move);
          // Reopen where it was left: the format last used, then the name that was typed.
          // Format goes first because `syncFormat` rewrites the extension, and the name is
          // only restored when one was actually saved — a fresh project keeps the take's.
          const saved = settings.format;
          if (saved && saved !== format.value) {
            const option = Array.from(format.options).find((item) => item.value === saved);
            if (option && !option.disabled) {
              format.value = saved;
              syncFormat();
            }
          }
          if (typeof settings.name === "string" && settings.name) name.value = settings.name;
        }).catch(() => {});
      },
      buttons: [
        {labelKey: "dialog.cancel"},
        {labelKey: "dialog.export.run", primary: true, onClick: async (dialog) => {
          const body = dialog.body;
          // A face head picked moments ago may still be in flight; a failed upload keeps the
          // dialog open — its status line already says what went wrong.
          if (body && body.headUpload) {
            try {
              await body.headUpload;
            } catch (problem) {
              return;
            }
          }
          const values = body && typeof body.read === "function" ? body.read() : null;
          dialog.close();
          runExport(project.id, values).catch((problem) => {
            shell.setStatus("message.error", "bad", {message: problem.message});
          });
        }},
      ],
    });
  }

  async function runExport(id, values) {
    const settings = values || {format: "bvh", profile: "generic", tpose: false};
    const format = settings.format === "fbx" ? "fbx"
      : settings.format === "blend" ? "blend"
      : settings.format === "vmd" ? "vmd"
      : settings.format === "npz" ? "npz"
      : settings.format === "vrma" ? "vrma" : "bvh";
    // The run remembers itself: format and name go with the other options, so the next
    // `exportDialog` opens on the same choice. `name` is only sent when there is one.
    const payload = {profile: settings.profile, tpose: settings.tpose,
                     origin: Boolean(settings.origin),
                     symmetric: Boolean(settings.symmetric), fbx: true,
                     mesh: Boolean(settings.mesh), scene: Boolean(settings.scene),
                     camera: Boolean(settings.camera),
                     camera_source: settings.camera_source === "scene" ? "scene" : "source",
                     camera_move: Number.isFinite(Number(settings.camera_move))
                       ? Number(settings.camera_move) : 100,
                     mmd: Boolean(settings.mmd), model: settings.model || "",
                     character: settings.character || "",
                     face_head: settings.face_head || "", gnm_head: Boolean(settings.gnm_head),
                     rigify_rig: Boolean(settings.rigify_rig), format};
    if (settings.name) payload.name = settings.name;
    await api.post(`${api.projectPath(id)}/export`, payload);
    if (format === "vmd") {
      // The VMD writer is a stage of its own: the route writes motion.vmd from the take, the
      // model, the expression track and the root-motion choice, and the browser then downloads
      // what it wrote.
      const request = {model: settings.model,
                       root_motion: settings.root_motion === "in-place" ? "in-place" : "reference"};
      // A model that was assembled into a character is written from that character's take; the
      // route refuses a character whose take does not exist yet rather than falling back quietly.
      if (settings.character) request.character = settings.character;
      const answer = await api.post(`${api.projectPath(id)}/vmd`, request);
      downloadFile(id, "motion.vmd", settings.name || "motion.vmd");
      if (answer && answer.resampled)
        shell.setStatus("dialog.export.vmdResampled",
                        "", {from: Math.round(answer.fps_in || 0),
                             to: Math.round(answer.fps_out || 30)});
      return;
    }
    if (format === "npz") {
      // The archive is the motion itself, written from the prediction the take was decoded
      // from: no retarget, no character, so it is its own stage rather than a pass over the BVH.
      await api.post(`${api.projectPath(id)}/npz`, {});
      downloadFile(id, "motion.npz", settings.name || "motion.npz");
      return;
    }
    if (format === "vrma") {
      // The humanoid animation, written from the prediction: a VRM avatar retargets it, so no
      // character rig is involved.
      await api.post(`${api.projectPath(id)}/vrma`, {});
      downloadFile(id, "motion.vrma", settings.name || "motion.vrma");
      return;
    }
    if (format === "blend") {
      // Blender itself saves the project, so the bundle is a job; the zip follows.
      await startJob("blend", {
        then: (outcome) => {
          if (outcome === "finished") downloadFile(id, "blend.zip", settings.name);
        },
      });
      return;
    }
    const project = await projectDetail(id);
    const delivered = format === "fbx" ? project && project.has_fbx : project && project.has_bvh;
    const stale = !delivered || project.bvh_current === false;
    if (stale) {
      await startJob("export", {
        then: (outcome) => {
          if (outcome === "finished") downloadMotion(id, format, settings.name);
        },
      });
      return;
    }
    downloadMotion(id, format, settings.name);
  }

  function downloadFile(id, file, name) {
    // A headless browser never finishes a pending download, so a self-test
    // records what it would have saved instead of starting one: the page stays
    // loaded and the report survives.
    if (state.selftest) {
      state.lastDownload = `${file} as ${name || file}`;
      shell.setStatus("message.exported", "ok", {name: name || file});
      return;
    }
    const link = document.createElement("a");
    link.href = `${api.projectPath(id)}/${file}`;
    link.download = name || file;
    document.body.appendChild(link);
    link.click();
    link.remove();
    shell.setStatus("message.exported", "ok", {name: link.download});
  }

  function downloadMotion(id, format, name) {
    const extension = format === "fbx" ? "fbx" : "bvh";
    downloadFile(id, `motion.${extension}`, name || `motion.${extension}`);
  }

  // The preview video is the clip and the viewport side by side, one composed
  // frame per request: the server encodes with the OS encoder when the last one
  // arrives.
  function waitForClip(video, timeout) {
    return new Promise((resolve) => {
      if (!video || !video.src) return resolve(false);
      if (video.readyState >= 2) return resolve(true);
      const done = () => {
        video.removeEventListener("loadeddata", done);
        video.removeEventListener("canplay", done);
        resolve(video.readyState >= 2);
      };
      video.addEventListener("loadeddata", done);
      video.addEventListener("canplay", done);
      setTimeout(() => {
        video.removeEventListener("loadeddata", done);
        video.removeEventListener("canplay", done);
        resolve(video.readyState >= 2);
      }, timeout || 5000);
    });
  }

  // Seeks and resolves once the decoder has presented the frame; the fallback
  // timer keeps a stalled clip from hanging the export.
  function seekClip(video, time) {
    return new Promise((resolve) => {
      if (!video || !video.src) return resolve();
      let settled = false;
      const done = () => {
        if (settled) return;
        settled = true;
        video.removeEventListener("seeked", done);
        resolve();
      };
      video.addEventListener("seeked", done);
      try {
        video.currentTime = Math.max(0, Math.min(video.duration || time, time));
      } catch (problem) {
        done();
      }
      if (typeof video.requestVideoFrameCallback === "function") {
        try {
          video.requestVideoFrameCallback(done);
        } catch (problem) { /* the seeked event still resolves it */ }
      }
      setTimeout(done, 800);
    });
  }

  async function exportPreview() {
    if (!state.project) return shell.setStatus("message.noProject", "bad");
    const motion = state.motion;
    const stage = document.getElementById("stage");
    const total = motion ? motion.frameCount() : 0;
    if (!motion || !total || !stage) return shell.setStatus("message.saveFirst", "bad");
    const fps = Number(state.project.fps || 30) || 30;
    const height = 360;
    const video = elements.clip;
    const clipReady = await waitForClip(video, 6000);
    const clipWidth = clipReady && video.videoWidth
      ? Math.round(height * video.videoWidth / video.videoHeight) : 0;
    const viewWidth = Math.round(height * (stage.clientWidth || 640) /
                                 Math.max(1, stage.clientHeight || 360));
    const even = (value) => Math.max(2, Math.round(value / 2) * 2);
    const left = clipWidth ? even(clipWidth) : 0;
    const right = even(viewWidth);
    const width = left + right;
    const outHeight = even(height);
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = outHeight;
    const context = canvas.getContext("2d");
    const frameBytes = width * outHeight * 3;
    const path = `${api.projectPath(state.project.id)}/preview`;
    shell.setProgress(0);
    try {
      for (let index = 0; index < total; index += 1) {
        motion.seek(index);
        state.renderer.setFrame(index);
        state.renderer.draw();
        context.fillStyle = "#202020";
        context.fillRect(0, 0, width, outHeight);
        if (left && video) {
          await seekClip(video, index / fps);
          context.drawImage(video, 0, 0, left, outHeight);
        }
        context.drawImage(stage, left, 0, right, outHeight);
        const pixels = context.getImageData(0, 0, width, outHeight).data;
        const bgr = new Uint8Array(frameBytes);
        for (let from = 0, to = 0; from < pixels.length; from += 4, to += 3) {
          bgr[to] = pixels[from + 2];
          bgr[to + 1] = pixels[from + 1];
          bgr[to + 2] = pixels[from];
        }
        const query = `?width=${width}&height=${outHeight}&frame=${index}&total=${total}` +
                      `&fps_milli=${Math.round(fps * 1000)}`;
        const reply = await fetch(`${path}${query}`, {
          method: "POST", body: bgr, headers: {"Content-Type": "application/octet-stream"},
        });
        if (!reply.ok) {
          let detail = `${reply.status}`;
          try {
            const body = await reply.json();
            if (body && body.error) detail = body.error;
          } catch (problem) { /* keep the status */ }
          throw new Error(detail);
        }
        shell.setProgress((index + 1) / total);
        if (index % 5 === 0)
          shell.setStatus("message.previewEncoding", "", {frame: index + 1, total});
      }
      shell.setProgress(null);
      // A self-test reports; navigating to the download would wipe the report.
      if (!state.selftest) {
        downloadFile(state.project.id, "preview.mp4",
                     `${projectId(state.project.id)}-preview.mp4`);
      }
      shell.setStatus("message.previewExported", "ok", {frames: total});
    } catch (problem) {
      shell.setProgress(null);
      shell.setStatus("message.error", "bad", {message: problem.message});
    }
  }

  function saveAsDialog() {
    if (!state.project) {
      shell.setStatus("message.noProject", "bad");
      return;
    }
    shell.promptDialog("dialog.saveAs", "dialog.saveAs.name", `${projectId(state.project.id)}-copy`)
      .then(async (name) => {
        if (!name) return;
        try {
          const project = await api.post(
            `${api.projectPath(state.project.id)}/copy`,
            {name: RGB.Shell.slugFor(name)});
          shell.setStatus("message.copied", "ok", {id: project.id});
          await openProject(project.id);
        } catch (problem) {
          shell.setStatus("message.error", "bad", {message: problem.message});
        }
      });
  }

  function systemDialog() {
    shell.openDialog({
      titleKey: "dialog.system",
      async render(body) {
        const add = (label, value, kind) => {
          const row = document.createElement("div");
          row.className = "dialog-row" + (kind ? " " + kind : "");
          const left = document.createElement("span");
          left.textContent = label;
          const right = document.createElement("span");
          right.textContent = value;
          row.append(left, right);
          body.appendChild(row);
        };
        try {
          const health = await api.get("/api/health");
          add(t("dialog.system.version"), health.version || "?");
          add(t("dialog.system.root"), health.root || "?");
          if (health.gpu) {
            add(t("dialog.system.gpu"), t("dialog.system.gpuValue", {
              name: health.gpu.name,
              driver: health.gpu.driver,
              free: `${(health.gpu.free_mb / 1024).toFixed(2)} GB`,
              total: `${(health.gpu.total_mb / 1024).toFixed(2)} GB`,
            }));
          } else {
            add(t("dialog.system.gpu"), t("dialog.system.gpuNone"), "warn");
          }
          // The CPU budget each model service pool gets, like the reference's report.
          const settings = await api.get("/api/settings");
          const threads = (settings && settings.threads) || null;
          if (threads && threads.logical) {
            add(t("dialog.system.threads"), t("dialog.system.threadsValue", {
              logical: threads.logical,
              services: threads.flowhmr,
              refine: threads.refine,
            }));
          }
          const assets = await api.get("/api/models");
          const list = document.createElement("div");
          list.className = "dialog-list";
          for (const asset of assets.assets || []) {
            const row = document.createElement("div");
            row.className = "dialog-row" + (asset.ready ? "" : " warn");
            const left = document.createElement("span");
            left.textContent = asset.role;
            const right = document.createElement("span");
            right.textContent = asset.ready ? t("sidebar.ready") : t("sidebar.missing");
            row.append(left, right);
            list.appendChild(row);
          }
          body.appendChild(list);
        } catch (problem) {
          add(t("message.error", {message: problem.message}), "", "warn");
        }
      },
      buttons: [{labelKey: "dialog.close"}],
    });
  }

  function controlsDialog() {
    shell.openDialog({
      titleKey: "dialog.controls",
      render(body) {
        const text = document.createElement("p");
        text.className = "dialog-text";
        text.textContent = t("dialog.controls.text");
        body.appendChild(text);
        for (const key of ["dialog.controls.gnmTitle", "dialog.controls.gnmFast",
                           "dialog.controls.gnmQuality", "dialog.controls.gnmNote"]) {
          const line = document.createElement("p");
          line.className = "dialog-text";
          line.textContent = t(key);
          body.appendChild(line);
        }
      },
      buttons: [{labelKey: "dialog.close"}],
    });
  }

  // Model Manager: what the runtime needs, whether it is the file the last check
  // accepted, and the two ways to fix it — verify in place, or import a file the
  // operator already has on this machine.
  function modelManagerDialog() {
    shell.openDialog({
      titleKey: "sidebar.modelManager",
      async render(body) {
        const note = document.createElement("p");
        note.className = "dialog-text";
        note.textContent = t("note.modelsDownload");
        body.appendChild(note);
        // Which host a download will ask: the first question when one fails, and the route
        // already knows the answer.
        const endpoint = document.createElement("p");
        endpoint.className = "dialog-text mono";
        endpoint.id = "models-endpoint";
        body.appendChild(endpoint);
        let selected = null;
        const target = document.createElement("p");
        target.className = "dialog-text mono";
        const list = document.createElement("div");
        list.className = "dialog-list";
        const path = document.createElement("input");
        path.className = "dialog-input";
        path.placeholder = t("dialog.models.path");
        const link = document.createElement("input");
        link.className = "dialog-input";
        link.placeholder = t("dialog.models.url");
        const digest = document.createElement("input");
        digest.className = "dialog-input";
        digest.placeholder = t("dialog.models.sha");
        const actions = document.createElement("div");
        actions.className = "dialog-actions";
        const importButton = document.createElement("button");
        importButton.textContent = t("dialog.models.import");
        const downloadButton = document.createElement("button");
        downloadButton.textContent = t("dialog.models.download");
        const verifyButton = document.createElement("button");
        verifyButton.textContent = t("dialog.models.verify");

        const describe = (asset) => {
          if (!asset.ready) return t("sidebar.missing");
          const size = asset.size ? ` · ${(asset.size / 1048576).toFixed(1)} MB` : "";
          const state = asset.verified ? t("sidebar.verified") : t("sidebar.unverified");
          return `${t("sidebar.ready")}${size} · ${state}`;
        };

        async function reload() {
          try {
            const models = await api.get("/api/models");
            const folder = document.getElementById("models-folder");
            if (folder) folder.textContent = models.folder || "";
            const host = document.getElementById("models-endpoint");
            if (host) host.textContent = t("dialog.models.endpoint", {host: models.hf_endpoint});
            const job = models.download || {};
            if (job.status === "running") {
              const size = job.bytes ? ` · ${(job.bytes / 1048576).toFixed(1)} MB` : "";
              target.textContent = t("message.modelDownloading", {role: job.role}) + size;
              window.setTimeout(reload, 1000);
            } else if (job.status === "failed") {
              target.textContent = t("message.modelDownloadFailed", {message: job.message});
            }
            list.replaceChildren();
            for (const asset of models.assets || []) {
              const row = document.createElement("div");
              row.className = "dialog-row" + (asset.ready ? (asset.verified ? "" : " warn")
                                                           : " warn");
              if (selected && selected.role === asset.role) row.classList.add("active");
              const left = document.createElement("span");
              left.textContent = asset.role;
              const right = document.createElement("span");
              right.textContent = describe(asset);
              row.append(left, right);
              row.addEventListener("click", () => {
                selected = asset;
                target.textContent = asset.path;
                for (const other of list.children) other.classList.remove("active");
                row.classList.add("active");
              });
              list.appendChild(row);
            }
          } catch (problem) {
            const text = document.createElement("p");
            text.className = "dialog-text warn";
            text.textContent = t("message.error", {message: problem.message});
            list.replaceChildren(text);
          }
        }

        importButton.addEventListener("click", async () => {
          if (!selected) return shell.setStatus("message.modelsPick", "bad");
          const from = path.value.trim();
          if (!from) return shell.setStatus("message.modelsPick", "bad");
          try {
            await api.post("/api/models", {action: "import", role: selected.role, path: from});
            path.value = "";
            shell.setStatus("message.modelImported", "ok", {role: selected.role});
            await reload();
          } catch (problem) {
            shell.setStatus("message.error", "bad", {message: problem.message});
          }
        });
        downloadButton.addEventListener("click", async () => {
          if (!selected) return shell.setStatus("message.modelsPick", "bad");
          try {
            await api.post("/api/models", {action: "download", role: selected.role,
                                           url: link.value.trim(),
                                           sha256: digest.value.trim()});
            shell.setStatus("message.modelDownloading", "", {role: selected.role});
            await reload();
          } catch (problem) {
            shell.setStatus("message.error", "bad", {message: problem.message});
          }
        });
        verifyButton.addEventListener("click", async () => {
          try {
            await api.post("/api/models", {action: "verify"});
            shell.setStatus("message.modelsVerified", "ok");
            await reload();
          } catch (problem) {
            shell.setStatus("message.error", "bad", {message: problem.message});
          }
        });

        const folder = document.createElement("p");
        folder.className = "dialog-text mono";
        folder.id = "models-folder";
        actions.append(importButton, downloadButton, verifyButton);
        body.append(folder, list, target, path, link, digest, actions);
        await reload();
      },
      buttons: [
        {labelKey: "dialog.close"},
        {labelKey: "sidebar.modelManager", primary: true, onClick: () => {
          api.post("/api/models", {open: true}).catch(() => {});
        }},
      ],
    });
  }

  // --- shortcuts ---------------------------------------------------------------
  function initShortcuts() {
    document.addEventListener("keydown", (event) => {
      const target = event.target;
      if (target && (target.tagName === "INPUT" || target.tagName === "SELECT" ||
                     target.tagName === "TEXTAREA")) return;
      const motion = state.motion;
      if (event.ctrlKey && event.shiftKey && event.key.toLowerCase() === "s") {
        event.preventDefault();
        saveAsDialog();
        return;
      }
      if (event.ctrlKey && event.key.toLowerCase() === "z") {
        if (RGB.Timeline.undo) { event.preventDefault(); RGB.Timeline.undo(); }
        return;
      }
      if (event.ctrlKey && (event.key.toLowerCase() === "y" ||
                            (event.shiftKey && event.key.toLowerCase() === "z"))) {
        if (RGB.Timeline.redo) { event.preventDefault(); RGB.Timeline.redo(); }
        return;
      }
      if (event.key === " ") {
        event.preventDefault();
        elements.play.click();
      } else if (event.key === "ArrowLeft") {
        event.preventDefault();
        seekTo(state.frame - 1);
      } else if (event.key === "ArrowRight") {
        event.preventDefault();
        seekTo(state.frame + 1);
      } else if (event.key === "Home") {
        event.preventDefault();
        seekTo(0);
      } else if (event.key === "End") {
        event.preventDefault();
        seekTo(Math.max(0, totalFrames() - 1));
      } else if (event.key.toLowerCase() === "f") {
        if (state.renderer) state.renderer.frameAll();
      } else if (event.key === "Delete" && RGB.Timeline.removeSelected) {
        RGB.Timeline.removeSelected();
      } else if (event.key === "Escape" && RGB.Timeline.cancelDrag) {
        if (RGB.Timeline.cancelDrag()) event.preventDefault();
      }
    });
  }


  // Headless check: drive the timeline the way a pointer would and report.
  async function timelineSelftest() {
    // The contact runs arrive after the clip; let them land before driving.
    await new Promise((resolve) => setTimeout(resolve, 600));
    const canvas = document.getElementById("timeline");
    const rect = canvas.getBoundingClientRect();
    const before = RGB.Timeline.state.runs[3].length;
    const y = rect.top + 28 + 5 * 26 + 13;   // R hand row (empty in the fixture)
    const x = rect.left + 64 + 40;
    const send = (type, extra) => canvas.dispatchEvent(new PointerEvent(type,
      Object.assign({bubbles: true, pointerId: 1, button: 0, clientX: x, clientY: y}, extra)));
    send("pointerdown");
    send("pointermove", {clientX: x + 80});
    send("pointerup");
    const added = RGB.Timeline.state.runs[3].length - before;
    RGB.Timeline.undo();
    const undone = RGB.Timeline.state.runs[3].length === before;
    RGB.Timeline.redo();
    const redone = RGB.Timeline.state.runs[3].length > before;
    // Escape drops the drag in progress, leaving the runs as they were.
    const beforeCancel = RGB.Timeline.state.runs[3].length;
    send("pointerdown");
    send("pointermove", {clientX: x + 120});
    document.dispatchEvent(new KeyboardEvent("keydown", {key: "Escape", bubbles: true}));
    const cancelled = RGB.Timeline.state.runs[3].length === beforeCancel;
    send("pointerup");
    // The speed control drives the motion clock and the clip together.
    const speed = document.getElementById("tl-speed");
    let fast = true;
    if (speed) {
      speed.value = "2";
      speed.dispatchEvent(new Event("change", {bubbles: true}));
      fast = Boolean(state.motion) && state.motion.state.rate === 2;
      speed.value = "1";
      speed.dispatchEvent(new Event("change", {bubbles: true}));
    }
    // The wheel zooms around the pointer; shift-wheel scrolls the same window.
    const spanBefore = RGB.Timeline.state.view.span;
    const wheel = (extra) => canvas.dispatchEvent(new WheelEvent("wheel",
      Object.assign({bubbles: true, cancelable: true, clientX: rect.left + 200,
                     clientY: rect.top + 60, deltaY: -240}, extra)));
    wheel({});
    const zoomed = RGB.Timeline.state.view.span < spanBefore;
    const startBefore = RGB.Timeline.state.view.start;
    wheel({shiftKey: true, deltaY: 240});
    const panned = RGB.Timeline.state.view.start !== startBefore;
    // The playhead: dragging in the ruler seeks, the frame readout follows it and
    // the person's box is redrawn for that frame. This runs before the trim drag,
    // which opens the take and starts over at frame 0.
    const rulerY = rect.top + 10;
    const startX = rect.left + 64 + 120;
    const endX = startX + 60;
    const dragHead = (type, clientX) => canvas.dispatchEvent(new PointerEvent(type,
      {bubbles: true, pointerId: 3, button: 0, clientX, clientY: rulerY}));
    dragHead("pointerdown", startX);
    dragHead("pointermove", endX);
    dragHead("pointerup", endX);
    const expected = Math.max(0, Math.min(RGB.Timeline.state.frames,
      Math.round(RGB.Timeline.frameFor(endX - rect.left))));
    const seeked = RGB.Timeline.state.frame === expected &&
      Number(document.getElementById("tl-frame").value) === expected + 1;
    const overlay = document.getElementById("clip-overlay");
    let boxed = true;
    if (overlay && !overlay.hidden && overlay.width > 0 && overlay.height > 0) {
      const pixels = overlay.getContext("2d")
        .getImageData(0, 0, overlay.width, overlay.height).data;
      boxed = false;
      for (let at = 3; at < pixels.length; at += 4)
        if (pixels[at]) { boxed = true; break; }
    }
    // Trim grips: dragging the right one has to shrink the kept range, which the
    // video row follows.
    const trimBefore = RGB.Timeline.state.trim.end;
    const gripOffset = RGB.Timeline.xFor(RGB.Timeline.state.trim.end - 1);
    const gripY = rect.top + 28 + 13;   // video row centre
    const gripX = rect.left + gripOffset;
    const dragGrip = (type, clientX) => canvas.dispatchEvent(new PointerEvent(type,
      {bubbles: true, pointerId: 2, button: 0, clientX, clientY: gripY}));
    dragGrip("pointerdown", gripX);
    dragGrip("pointermove", gripX - 90);
    dragGrip("pointerup", gripX - 90);
    const trimAfter = RGB.Timeline.state.trim.end;
    const trimmed = trimAfter < trimBefore;
    await new Promise((resolve) => setTimeout(resolve, 700));
    // Reset Trim puts the whole clip back, and the server has to agree.
    const reset = document.getElementById("action-reset-trim");
    if (reset) reset.click();
    await new Promise((resolve) => setTimeout(resolve, 900));
    const full = RGB.Timeline.state.trim.end - RGB.Timeline.state.trim.start;
    const restored = RGB.Timeline.state.trim.start === 0 &&
                     full === RGB.Timeline.state.frames;
    const ok = added === 1 && undone && redone && cancelled && zoomed && panned &&
      fast && trimmed && restored && seeked;
    const clip = elements.clip;
    const label = `timeline-selftest: ${ok ? "ok" : "fail"} ` +
      `added=${added} undo=${undone} redo=${redone} cancel=${cancelled} ` +
      `zoom=${zoomed} pan=${panned} rate=${fast} ` +
      `trim=${trimBefore}->${trimAfter} reset=${restored} ` +
      `frame=${seeked ? expected : "0/" + expected}` +
      ` box=${boxed} video=${clip && !clip.hidden ? "shown" : "hidden"}` +
      `${clip ? "/" + clip.readyState + "/" + clip.videoWidth : ""}`;
    document.getElementById("status").textContent = label;
    document.title = label;
  }


  // Headless check: drop a real clip on the page the way a user would.
  async function uploadSelftest() {
    let label = "upload-selftest: fail";
    try {
      const response = await fetch(`${api.projectPath(state.projectId)}/input.mp4`);
      if (!response.ok) throw new Error(`http-${response.status}`);
      const bytes = await response.arrayBuffer();
      const file = new File([bytes], "selftest-upload.mp4", {type: "video/mp4"});
      const transfer = new DataTransfer();
      transfer.items.add(file);
      for (const type of ["dragover", "drop"]) {
        document.dispatchEvent(new DragEvent(type, {
          bubbles: true, cancelable: true, dataTransfer: transfer,
        }));
      }
      // The handler uploads asynchronously, so wait for the project to appear.
      for (let attempt = 0; attempt < 40; attempt += 1) {
        await new Promise((resolve) => setTimeout(resolve, 500));
        const projects = await api.get("/api/projects");
        const found = (projects || []).find(
          (entry) => String(entry.id).startsWith("selftest-upload"));
        if (found) {
          // The workspace has to adopt the new project: the clip element needs a
          // source even though the project has no motion yet, and the timeline
          // needs its frame count.
          let clip = false;
          let frames = 0;
          for (let probe = 0; probe < 25; probe += 1) {
            await new Promise((resolve) => setTimeout(resolve, 200));
            const element = document.getElementById("clip");
            frames = Number((state.project && state.project.frames) || 0);
            clip = Boolean(element && element.src && element.src.endsWith("/input.mp4"));
            if (clip && frames > 0) break;
          }
          const good = clip && frames > 0;
          label = `upload-selftest: ${good ? "ok" : "fail"} ${found.id} ` +
                  `clip=${clip ? "yes" : "no"} frames=${frames}`;
          break;
        }
      }
    } catch (problem) {
      label = `upload-selftest: fail ${problem.message}`;
    }
    document.getElementById("status").textContent = label;
    document.title = label;
  }



  // Headless walkthrough of the real workflow: every step clicks the control a
  // user would, so a check exercises the page rather than the API.
  async function flowSelftest(query) {
    const step = query.get("step") || "";
    state.selftest = true;
    const report = (text) => {
      const label = `flow-selftest: ${text}`;
      document.getElementById("status").textContent = label;
      document.title = label;
    };
    await new Promise((resolve) => setTimeout(resolve, 400));
    try {
      if (step === "detect" || step === "reconstruct") {
        // The buttons call this same function; taking its result avoids polling
        // timers, which a virtual-time browser fast-forwards past the job.
        const job = await startJob(step === "detect" ? "detect" : "people");
        report(job && job.id ? `${step} ok job=${job.id}` : `${step} fail`);
        return;
      }
      if (step === "trim") {
        const start = Number(query.get("start") || 0);
        const end = Number(query.get("end") || 0);
        await setTrim(start, end);
        const window_ = state.project && state.project.person_frames
          ? state.project.person_frames.join("-") : "none";
        const frames = state.project ? state.project.frames : 0;
        report(`trim ok project=${state.projectId} window=${window_} frames=${frames}`);
        return;
      }
      if (step === "play") {
        // A virtual-time browser produces almost no animation frames, so the
        // clock cannot advance here; what is verifiable is that the transport
        // starts and stops and that the loaded motion spans the take's window.
        const motion = state.motion && state.motion.state;
        document.getElementById("tl-play").click();
        const started = Boolean(motion && motion.playing);
        await new Promise((resolve) => setTimeout(resolve, 1200));
        document.getElementById("tl-play").click();
        const stopped = Boolean(motion && !motion.playing);
        const frames = motion && motion.parsed ? motion.parsed.frames.length : 0;
        report(`${started && stopped ? "play ok" : "play fail"}`
               + ` frames=${frames} started=${started} stopped=${stopped}`
               + ` frame=${motion ? motion.frame : -1}`);
        return;
      }
      if (step === "export") {
        document.getElementById("menu-file-button").click();
        document.getElementById("action-export").click();
        await new Promise((resolve) => setTimeout(resolve, 400));
        const buttons = Array.from(document.querySelectorAll(".dialog-foot .button"));
        const primary = buttons[buttons.length - 1];
        if (!primary) {
          report("export fail no dialog");
          return;
        }
        const label = primary.textContent;
        primary.click();
        await new Promise((resolve) => setTimeout(resolve, 600));
        report(`export ok button=${label} download=${state.lastDownload || "none"}`);
        return;
      }
      if (step === "preview") {
        document.getElementById("menu-file-button").click();
        document.getElementById("action-export-preview").click();
        // Encoding the whole preview is covered by the dedicated checks; here what
        // matters is that the menu item composes frames and the server takes them.
        let reached = 0;
        for (let attempt = 0; attempt < 120; attempt += 1) {
          await new Promise((resolve) => setTimeout(resolve, 500));
          const width = document.getElementById("progress-bar").style.width || "";
          reached = Math.max(reached, parseFloat(width) || 0);
          const head = await fetch(`${api.projectPath(state.projectId)}/preview.mp4`,
                                   {method: "HEAD"});
          if (head.ok) {
            report(`preview ok bytes=${head.headers.get("content-length") || "?"}`);
            return;
          }
          const status = document.getElementById("status").textContent || "";
          if (/error|cannot|failed/i.test(status)) {
            report(`preview fail ${status.slice(0, 60)}`);
            return;
          }
          if (reached > 0) {
            report(`preview ok progress=${Math.round(reached)}%`);
            return;
          }
        }
        report("preview timeout");
        return;
      }
      report(`unknown step ${step}`);
    } catch (problem) {
      report(`error ${step} ${problem.message}`);
    }
  }

  // Headless check: report how many pixels the 3D viewport actually drew.
  async function renderSelftest() {
    await new Promise((resolve) => setTimeout(resolve, 300));
    // The camera overlay is off by default; the check turns it on and looks
    // through the track, which is what Camera Preview does at runtime.
    if (state.renderer.state.cameras) {
      state.renderer.setOverlay("camera", true);
      state.renderer.setView("camera");
    }
    state.renderer.draw();
    const label = state.renderer.selftestReport().replace("selftest:", "render-selftest:");
    // The panels must actually be on screen: the timeline used to sit below the
    // fold of a window whose body was not a flex column.
    const measure = (id) => {
      const element = document.getElementById(id);
      if (!element) return "0x0";
      const box = element.getBoundingClientRect();
      return `${Math.round(box.height)}x${Math.round(box.width)}`;
    };
    const layout = `layout-selftest: timeline=${measure("panel-timeline")} ` +
                   `viewport=${measure("panel-viewport")}`;
    document.getElementById("status").textContent = `${label} · ${layout}`;
    document.title = `${label} · ${layout}`;
  }

  // Headless check: the export dialog switches format, which retargets the file
  // name, greys out the profile that only applies to BVH and opens the two
  // Blender-only options only for the project format.
  // Drives the assembly panel the way an operator does: arm a slot, pick a bone by
  // name, flip the sides, then save and read the map back from the server.
  async function assemblySelftest() {
    // The panel loads through three requests (list, skeleton, map), so the test
    // polls for what it needs instead of sleeping a fixed time and hoping.
    const waitFor = async (probe, limit = 8000) => {
      const start = Date.now();
      while (Date.now() - start < limit) {
        const value = probe();
        if (value) return value;
        await new Promise((resolve) => setTimeout(resolve, 150));
      }
      return null;
    };
    await new Promise((resolve) => setTimeout(resolve, 400));
    RGB.Assembly.open();
    // The column is the body's 22 slots plus the hands' 30 fingers; the body is what the
    // rest of this test reads.
    const ready = await waitFor(() => {
      const found = document.querySelectorAll("#assembly-rows .assembly-slot");
      return found.length >= 22 ? found : null;
    });
    const count = ready ? ready.length
      : document.querySelectorAll("#assembly-rows .assembly-slot").length;
    // Every read goes back to the live DOM: `refresh()` rebuilds the rows, so a
    // captured node would report what the panel used to say.
    const rowFor = (slot) => Array.from(document.querySelectorAll(".assembly-slot")).find(
      (row) => row.querySelector(".assembly-slot-name").textContent === slot);
    const valueOf = (slot) => {
      const row = rowFor(slot);
      const cell = row && row.querySelector(".assembly-slot-bone");
      const text = cell ? cell.textContent : "";
      return text && text !== "—" ? text : null;
    };
    const slots = ["Hips", "LeftUpLeg", "RightUpLeg", "Spine", "LeftLeg", "RightLeg",
                   "Spine1", "LeftFoot", "RightFoot", "Spine2", "LeftToeBase",
                   "RightToeBase", "Neck", "LeftShoulder", "RightShoulder", "Head",
                   "LeftArm", "RightArm", "LeftForeArm", "RightForeArm", "LeftHand",
                   "RightHand"];
    const filled = slots.filter((slot) => valueOf(slot)).length;
    const opened = count >= 22 && filled >= 18;

    // Fill the toe slot (usually empty on a rig without toes) through the joint on the figure,
    // which is what opens that slot's bone menu; the menu is the only name list there is now.
    let assigned = null;
    const save = document.getElementById("assembly-save");
    const toeRow = rowFor("LeftToeBase");
    const figure = document.getElementById("assembly-target");
    if (toeRow && figure && RGB.Assembly.targets()) {
      const segment = RGB.Assembly.targets().find((one) => one.slot === "LeftToeBase");
      if (segment) {
        const box = figure.getBoundingClientRect();
        figure.dispatchEvent(new MouseEvent("click", {
          clientX: box.left + segment.from[0], clientY: box.top + segment.from[1],
          bubbles: true}));
      }
      const match = await waitFor(() => {
        const found = document.querySelector("#assembly-picker .assembly-picker-bone");
        return found || null;
      });
      if (match) {
        const wanted = match.textContent;
        match.click();
        assigned = valueOf("LeftToeBase") === wanted ? wanted : null;
      }
    }
    const dirty = Boolean(save && !save.disabled);

    // The flip swaps a left slot with its right counterpart.
    const beforeLeft = valueOf("LeftUpLeg");
    const beforeRight = valueOf("RightUpLeg");
    const flip = document.getElementById("assembly-flip");
    if (flip) flip.click();
    const flipped = valueOf("LeftUpLeg") === beforeRight &&
                    valueOf("RightUpLeg") === beforeLeft;
    if (flip) flip.click();   // back to what the inference said

    let saved = false;
    if (save && !save.disabled) {
      save.click();
      await new Promise((resolve) => setTimeout(resolve, 900));
      const map = await RGB.Api.get(
        `/api/characters/${encodeURIComponent(RGB.Assembly.state().id)}/map`);
      saved = Boolean(assigned) && map.body.LeftToeBase === assigned;
    }

    // The character take: the panel poses the rig from the project's motion, and turning the
    // hand-alignment box re-targets it. A user sees that on the drawing; the receipt is what
    // the drawing is built from, so that is what this reads. There is no generate button any
    // more — the panel rebuilds the take by itself — so the box is the whole gesture.
    let takeOk = false;
    let takeLabel = "missing";
    const alignBox = document.getElementById("assembly-align");
    if (alignBox) {
      const runs = [];
      for (const want of [false, true]) {
        alignBox.checked = want;
        alignBox.dispatchEvent(new Event("change", {bubbles: true}));
        const take = await waitFor(() => {
          const state = RGB.Assembly.state();
          return state.take && state.take.receipt && state.take.receipt.align_hands === want
            ? state.take : null;
        }, 180000);
        runs.push(take ? `${want}:${take.parsed.frames.length}f` : `${want}:-`);
      }
      const drawn = (document.getElementById("assembly-take-status") || {}).textContent || "";
      // The panel asks for both formats, so the FBX download has to be there.
      const fbxLink = document.getElementById("assembly-take-fbx");
      const shellId = typeof RGB.Shell.state.project === "string"
        ? RGB.Shell.state.project
        : (RGB.Shell.state.project || {}).id;
      const fbxHref = fbxLink ? String(fbxLink.getAttribute("href") || "") : "";
      // An anchor's href is a string whatever it holds, so the flag has to say where it points:
      // this project's take, through the route the check already serves.
      const fbxShown = Boolean(fbxLink && !fbxLink.hidden && shellId &&
                               fbxHref.endsWith("/take.fbx") && fbxHref.includes(`/${shellId}/`));
      takeOk = runs.every((text) => !text.endsWith(":-")) && drawn.trim().length > 0 && fbxShown;
      takeLabel = `${runs.join(",")} status=${drawn.trim() || "-"} fbx=${fbxShown}`;
    }

    // The character's own two-step, driven harmlessly: one click arms it and the character is
    // still there. The select's change handler is what disarms, so nothing is deleted and the
    // panel is left as the rest of the selftest found it.
    const removeButton = document.getElementById("assembly-remove");
    let removeArmed = false;
    let removeKept = false;
    if (removeButton && !removeButton.disabled) {
      const loading = RGB.Assembly.state().id;
      removeButton.click();
      await new Promise((resolve) => setTimeout(resolve, 400));
      removeArmed = removeButton.classList.contains("armed");
      const listed = await RGB.Api.get("/api/characters").catch(() => null);
      removeKept = Boolean(listed
        && (listed.characters || []).some((item) => item.id === loading));
    }
    const removeOk = removeArmed && removeKept;

    // Presets: the panel can keep the character somebody assembled and add it back in one
    // request. Both halves go through the buttons an operator uses, and the check for the
    // second is the sentence the panel puts in its own status line — computed in the page, so
    // it holds in every locale.
    let presetOk = false;
    let presetLabel = "missing";
    const presetSave = document.getElementById("assembly-preset-save");
    const presetAdd = document.getElementById("assembly-preset-add");
    const presetChoose = document.getElementById("assembly-preset");
    if (presetSave && presetAdd && presetChoose) {
      presetSave.click();
      const kept = await waitFor(() => {
        const options = Array.from(presetChoose.options || []);
        return options.some((option) => option.value) ? options : null;
      }, 120000);
      let announced = false;
      if (kept) {
        const card = kept.find((option) => option.value).value;
        presetChoose.value = card;
        // The character is already in the library by now, so the first click arms the
        // replace two-step the shared library requires (409) and a second one confirms it,
        // like the import does.
        presetAdd.click();
        announced = Boolean(await waitFor(() => {
          const shown = ((document.getElementById("assembly-status") || {}).textContent || "").trim();
          return shown === RGB.I18n.t("presets.added", {name: card}).trim() ? shown : null;
        }, 30000));
        if (!announced) {
          presetAdd.click();
          announced = Boolean(await waitFor(() => {
            const shown = ((document.getElementById("assembly-status") || {}).textContent || "").trim();
            return shown === RGB.I18n.t("presets.added", {name: card}).trim() ? shown : null;
          }, 180000));
        }
      }
      // The card's picture is the half only the page can make: saving a preset renders the rig
      // and uploads it, and the panel shows what came back.
      // `src` is set by the page whatever the URL is, so "shown" has to mean the browser
      // fetched it: a wrong route would otherwise look exactly like a right one. The wait rides
      // on the image's own load event — polling would spend the dump's virtual-time budget,
      // which is what the first version of this did.
      const shown = await new Promise((resolve) => {
        const picture = document.getElementById("assembly-preset-image");
        if (!picture || picture.hidden) return resolve(false);
        if (picture.complete) return resolve(picture.naturalWidth > 0);
        let settled = false;
        const finish = (value) => {
          if (settled) return;
          settled = true;
          resolve(value);
        };
        picture.addEventListener("load", () => finish(picture.naturalWidth > 0), {once: true});
        picture.addEventListener("error", () => finish(false), {once: true});
        setTimeout(() => finish(false), 3000);
        return undefined;
      });
      // The list has to be able to shrink as well as grow: the card made above is removed in
      // two clicks, and the select must fall back to its placeholder.
      const presetDelete = document.getElementById("assembly-preset-delete");
      let removed = false;
      if (presetDelete && !presetDelete.disabled) {
        presetDelete.click();
        presetDelete.click();
        removed = Boolean(await waitFor(() => {
          const options = Array.from(presetChoose.options || []);
          return options.length === 1 && options[0].value === "" ? options : null;
        }, 60000));
      }
      presetOk = Boolean(kept) && announced && shown && removed;
      presetLabel = `${presetOk ? "ok" : "fail"} cards=${(presetChoose.options || []).length}`
        + ` announced=${announced} picture=${shown} removed=${removed}`;
    }

    // The staleness warning has to reach the screen, not just the receipt: edit the map through
    // the panel, reload the character, and the take line must say the file no longer matches.
    let staleOk = false;
    let staleLabel = "missing";
    const flipAgain = document.getElementById("assembly-flip");
    const saveAgain = document.getElementById("assembly-save");
    const reloadAgain = document.getElementById("assembly-reload");
    if (flipAgain && saveAgain && reloadAgain &&
        document.getElementById("assembly-take-status")) {
      flipAgain.click();
      await new Promise((resolve) => setTimeout(resolve, 200));
      if (!saveAgain.disabled) saveAgain.click();
      await new Promise((resolve) => setTimeout(resolve, 900));
      reloadAgain.click();
      const warned = RGB.I18n.t("assembly.takeStale");
      staleOk = Boolean(await waitFor(() => {
        const shown = (document.getElementById("assembly-take-status") || {}).textContent || "";
        return shown.includes(warned) ? shown : null;
      }, 180000));
      staleLabel = staleOk ? "ok" : "fail";
    }

    // And a character can be retired from the panel, in two clicks, leaving the select empty.
    let retiredOk = false;
    const removeCharacter = document.getElementById("assembly-remove");
    const chooseAgain = document.getElementById("assembly-choose");
    if (removeCharacter && chooseAgain && !removeCharacter.disabled) {
      removeCharacter.click();
      removeCharacter.click();
      retiredOk = Boolean(await waitFor(() => {
        const options = Array.from(chooseAgain.options || []);
        return options.length === 1 && options[0].value === "" ? options : null;
      }, 60000));
    }


    const ok = opened && Boolean(assigned) && dirty && flipped && saved && takeOk && presetOk &&
      staleOk && retiredOk && removeOk;
    const panel = RGB.Assembly.state();
    // What the panel itself saw: the id it asked for and what the server answered.
    // Shell state carries the id string itself.
    const pid = typeof RGB.Shell.state.project === "string"
      ? RGB.Shell.state.project
      : (RGB.Shell.state.project && RGB.Shell.state.project.id);
    let chars = "?";
    try {
      const probe = await RGB.Api.get("/api/characters");
      chars = (probe.characters || []).length;
    } catch (problem) {
      chars = "err:" + RGB.Api.localize(problem);
    }
    const label = `assembly-selftest: ${ok ? "ok" : "fail"} slots=${filled}/22 ` +
                  `assigned=${assigned} dirty=${dirty} flip=${flipped} saved=${saved}` +
                  ` take=${takeLabel} preset=${presetLabel} stale=${staleLabel} ` +
                  `retired=${retiredOk} remove=${removeArmed}/${removeKept}` +
                  ` dis=${Boolean(removeButton && removeButton.disabled)}` +
                  ` container=${Boolean(document.getElementById("assembly-slots"))}` +
                  ` skeleton=${Boolean(panel.skeleton)} map=${Boolean(panel.map)}` +
                  ` id=${panel.id || "-"} status=${panel.status || "-"}` +
                  ` pid=${pid} server=${chars}`;
    document.getElementById("status").textContent = label;
    document.title = label;
  }

  async function exportSelftest() {
    await new Promise((resolve) => setTimeout(resolve, 500));
    exportDialog();
    await new Promise((resolve) => setTimeout(resolve, 700));
    const format = document.getElementById("export-format");
    const profile = document.getElementById("export-profile");
    const name = document.getElementById("export-name");
    const mesh = document.getElementById("export-mesh");
    const scene = document.getElementById("export-scene");
    const bvh = Boolean(name && name.value.endsWith(".bvh"));
    const blenderOff = Boolean(mesh && mesh.disabled && scene && scene.disabled);
    if (format) {
      format.value = "fbx";
      format.dispatchEvent(new Event("change", {bubbles: true}));
    }
    const fbx = Boolean(name && name.value.endsWith(".fbx"));
    const profileOff = Boolean(profile && profile.disabled);
    // A deployment without Blender greys the option out, so the check reports that
    // case instead of demanding a project it cannot build.
    const blendOption = format &&
      Array.from(format.options).find((option) => option.value === "blend");
    const canBlend = !blendOption || !blendOption.disabled;
    if (format && canBlend) {
      format.value = "blend";
      format.dispatchEvent(new Event("change", {bubbles: true}));
    }
    const blend = !canBlend ? "skipped" : String(
      Boolean(name && name.value.endsWith(".zip") && mesh && !mesh.disabled &&
              scene && !scene.disabled));
    if (format) {
      format.value = "bvh";
      format.dispatchEvent(new Event("change", {bubbles: true}));
    }
    const back = Boolean(name && name.value.endsWith(".bvh") && profile && !profile.disabled);
    // The MMD deliverable is a format now, not a second button: choosing it has to rewrite the
    // extension to .vmd and enable the model picker's own controls — the root-motion choice is
    // the one this format owns outright. The row's status line belongs to the receipt (stale or
    // not), and `vmdSelftest` is where that is asserted.
    const pmx = document.getElementById("export-pmx");
    const rootMotion = document.getElementById("export-root-motion");
    const vmdStatus = document.getElementById("export-vmd-status");
    const offered = Boolean(pmx && rootMotion && vmdStatus);
    if (format) {
      format.value = "vmd";
      format.dispatchEvent(new Event("change", {bubbles: true}));
    }
    await new Promise((resolve) => setTimeout(resolve, 250));
    const vmd = Boolean(offered && name && name.value.endsWith(".vmd") &&
                        rootMotion && !rootMotion.disabled);
    const ok = bvh && fbx && blend !== "false" && blenderOff && profileOff && back && vmd;
    const label = `export-selftest: ${ok ? "ok" : "fail"} bvh=${bvh} fbx=${fbx} ` +
                  `blend=${blend} blenderOff=${blenderOff} profileOff=${profileOff} ` +
                  `back=${back} vmd=${offered}/${vmd}`;
    document.getElementById("status").textContent = label;
    document.title = label;
  }

  // Headless check: the VMD row says the file is out of date when the receipt does. The
  // route answers `stale`; a row that never renders it is a feature nobody sees.
  async function vmdSelftest() {
    exportDialog();
    const expected = RGB.I18n.t("dialog.export.vmdStale");
    let status = null;
    for (let attempt = 0; attempt < 40; attempt += 1) {
      await new Promise((resolve) => setTimeout(resolve, 250));
      status = document.getElementById("export-vmd-status");
      if (status && status.textContent.trim()) break;
    }
    const said = status ? status.textContent.trim() : "";
    // The row fills its PMX field from the same receipt: that path remembered the choice and
    // was dead for the same reason, so it is asserted here too. The picker only offers the
    // characters assembled from a PMX, so a project with none has nothing to remember and
    // nothing to export — the note above is then the whole claim, and the label says which
    // half was not exercised instead of reading a fixture gap as a page failure.
    const field = document.getElementById("export-pmx");
    const offered = Boolean(field && Array.from(field.options || [])
      .some((option) => option.value));
    const remembered = offered && Boolean(field.value.trim());
    // The click half is deliberately not driven from here: a real MMD export through the dialog
    // leaves the page scheduling work that a virtual-time headless session never finishes
    // (measured — Chrome did not return within three times the budget), and
    // `check_vmd_route_cpp.py` drives the same export end to end over HTTP, character take and
    // all. What the page owes the user is the note above and the model it remembered.
    const ok = Boolean(expected) && said === expected && (!offered || remembered);
    const label = `vmd-selftest: ${ok ? "ok" : "fail"} ` +
                  `remembered=${offered ? remembered : "n/a"} ` +
                  `status=${JSON.stringify(said)}`;
    document.getElementById("status").textContent = label;
    document.title = label;
  }

  // Headless check: switching the language re-renders the chrome, the sidebar,
  // the People strip, the timeline and the status line.
  async function languageSelftest(query) {
    await new Promise((resolve) => setTimeout(resolve, 500));
    const target = (query && query.get("to")) || "ja";
    const applied = RGB.I18n.setLanguage(target);
    await new Promise((resolve) => setTimeout(resolve, 400));
    const lang = document.documentElement.lang;
    const missing = RGB.I18n.missing();
    // Compare against the dictionary rather than "did it change": the browser may
    // already start in the target language.
    const menu = document.getElementById("menu-file-button").textContent ===
      RGB.I18n.t("menu.file");
    const heading = document.querySelector(".sidebar h3").textContent ===
      RGB.I18n.t("sidebar.model");
    // The People strip and its help text are rebuilt by the languagechange hook.
    const help = document.getElementById("people-help").title === RGB.I18n.t("people.help");
    const ok = applied && menu && heading && help && lang === target && missing.length === 0;
    const label = `lang-selftest: ${ok ? "ok" : "fail"} to=${target} lang=${lang} ` +
                  `missing=${missing.length} menu=${menu} heading=${heading} help=${help}`;
    document.getElementById("status").textContent = label;
    document.title = label;
  }

  // Headless check: dragging a foot lock must not disturb the hand locks. The
  // contacts payload carries `hands` only when a hand track was edited, so a
  // foot-only edit leaves the automatic palm contacts alone.
  async function footLockSelftest() {
    await new Promise((resolve) => setTimeout(resolve, 700));
    const canvas = document.getElementById("timeline");
    const rect = canvas.getBoundingClientRect();
    // Ask the timeline which y belongs to the left-foot row instead of guessing.
    let local = -1;
    for (let probe = 0; probe < rect.height && local < 0; probe += 2)
      if (RGB.Timeline.rowAt(probe) === 3) local = probe;
    if (local < 0) local = 28 + 3 * 26 + 13;
    const y = rect.top + local + 2;
    const x = rect.left + 64 + 30;
    const send = (type, extra) => canvas.dispatchEvent(new PointerEvent(type,
      Object.assign({bubbles: true, pointerId: 7, button: 0, clientX: x, clientY: y},
                    extra)));
    const before = JSON.stringify(RGB.Timeline.state.runs[0]);
    send("pointerdown");
    send("pointermove", {clientX: x + 60});
    send("pointerup");
    // The save is debounced by 250 ms; give it time to land.
    await new Promise((resolve) => setTimeout(resolve, 1200));
    const after = JSON.stringify(RGB.Timeline.state.runs[0]);
    // The fixture already carries an automatic range, so the edit may move it
    // rather than add one: what matters is that the foot track changed.
    const changed = after !== before;
    const ok = changed && !RGB.Timeline.state.handsDirty;
    const label = `footlock-selftest: ${ok ? "ok" : "fail"} feet=${changed} ` +
                  `handsDirty=${RGB.Timeline.state.handsDirty}`;
    document.getElementById("status").textContent = label;
    document.title = label;
  }

  // Headless check: the Model Manager lists the assets the runtime needs.
  async function modelSelftest(query) {
    await new Promise((resolve) => setTimeout(resolve, 300));
    modelManagerDialog();
    await new Promise((resolve) => setTimeout(resolve, 600));
    // `?import=<path>` drives the dialog itself: pick the slot, paste the file's
    // path and press Import, then read the row back.
    let imported = "";
    const source = (query && query.get("import")) || "";
    // `?download=<url>&sha=<hex>` drives the Download button the same way.
    const remote = (query && query.get("download")) || "";
    let remoteState = "";
    if (remote) {
      const overlay = document.querySelector(".dialog-overlay");
      const row = overlay && Array.from(overlay.querySelectorAll(".dialog-row"))
        .find((element) => element.firstChild &&
                            element.firstChild.textContent === "yolo_model");
      const fields = overlay && overlay.querySelectorAll(".dialog-input");
      const buttons = overlay && overlay.querySelectorAll(".dialog-actions button");
      if (row && fields && fields.length >= 3 && buttons && buttons.length >= 3) {
        row.click();
        fields[1].value = remote;
        fields[2].value = query.get("sha") || "";
        buttons[1].click();
        // The server reports the download; wait for it instead of guessing from
        // the row, which stays "ready" from a previous file.
        remoteState = "pending";
        for (let attempt = 0; attempt < 60; attempt += 1) {
          await new Promise((resolve) => setTimeout(resolve, 250));
          const models = await api.get("/api/models").catch(() => null);
          const job = (models && models.download) || {};
          if (job.status === "done" || job.status === "failed") {
            remoteState = job.status;
            break;
          }
        }
      } else {
        remoteState = "failed";
      }
    }
    if (source) {
      const overlay = document.querySelector(".dialog-overlay");
      const row = overlay && Array.from(overlay.querySelectorAll(".dialog-row"))
        .find((element) => element.firstChild &&
                            element.firstChild.textContent === "yolo_model");
      const field = overlay && overlay.querySelector(".dialog-input");
      const button = overlay && overlay.querySelector(".dialog-actions button");
      if (row && field && button) {
        row.click();
        field.value = source;
        button.click();
        await new Promise((resolve) => setTimeout(resolve, 1200));
        const after = Array.from(overlay.querySelectorAll(".dialog-row"))
          .find((element) => element.firstChild &&
                              element.firstChild.textContent === "yolo_model");
        imported = after && !after.classList.contains("warn") ? "ok" : "fail";
      } else {
        imported = "fail";
      }
    }
    const rows = Array.from(
      document.querySelectorAll(".dialog-overlay .dialog-row"));
    const warn = rows.filter((row) => row.classList.contains("warn")).length;
    // Import, download and verify must all be reachable from the dialog.
    const buttons = document.querySelectorAll(".dialog-overlay .dialog-actions button").length;
    // The dialog has to show the host the route says it will ask, not a string of its own.
    const shownHost = ((document.getElementById("models-endpoint") || {}).textContent || "").trim();
    let askedHost = "";
    try {
      const answer = await RGB.Api.get("/api/models");
      askedHost = answer.hf_endpoint || "";
    } catch (problem) {
      askedHost = "";
    }
    const hosted = Boolean(askedHost) && shownHost.includes(askedHost);
    const ok = rows.length > 0 && buttons >= 3 && imported !== "fail" && hosted &&
               remoteState !== "failed" && remoteState !== "pending";
    const label = `models-selftest: ${ok ? "ok" : "fail"} rows=${rows.length} warn=${warn}` +
                  ` buttons=${buttons} host=${hosted}` +
                  (imported ? ` import=${imported}` : "") +
                  (remoteState ? ` remote=${remoteState}` : "");
    document.getElementById("status").textContent = label;
    document.title = label;
  }

  // Headless check: every ticked person is posed and drawn, not only the actor
  // the timeline edits.
  async function actorSelftest() {
    await new Promise((resolve) => setTimeout(resolve, 600));
    const project = state.project || {};
    const people = project.people || [];
    const active = Number(project.active) || 1;
    const owner = Number(project.root_person) || active;
    const expected = people.filter(
      (person) => Number(person.id) !== owner && RGB.People.isChecked(person));
    const others = (state.renderer.state.others || []).slice();
    const posed = others.filter((actor) => actor.parsed && actor.parsed.frames.length);
    state.renderer.setOverlay("bones", true);
    state.renderer.draw();
    const withOthers = state.renderer.state.boneCount || 0;
    state.renderer.setOtherActors([]);
    state.renderer.draw();
    const without = state.renderer.state.boneCount || 0;
    state.renderer.setOtherActors(others);
    state.renderer.draw();
    const ok = posed.length === expected.length && withOthers > without;
    const names = (state.renderer.state.actorBadges || []).length;
    const slots = [owner].concat(others.map((actor) => actor.slot)
      .filter((slot) => Number.isFinite(Number(slot)))).join("-");
    const label = `actors-selftest: ${ok ? "ok" : "fail"} others=${posed.length}/` +
                  `${expected.length} bones=${without}->${withOthers} names=${names} ` +
                  `slots=${slots}`;
    document.getElementById("status").textContent = label;
    document.title = label;
  }

  // Headless check: exercise the viewport and transport controls so a handler
  // that throws (or a control that does nothing) fails here instead of in the
  // field.
  async function interactionSelftest() {
    await new Promise((resolve) => setTimeout(resolve, 500));
    const problems = [];
    const toggle = (id) => {
      const element = document.getElementById(id);
      if (!element) {
        problems.push(`missing ${id}`);
        return;
      }
      try {
        element.checked = !element.checked;
        element.dispatchEvent(new Event("change", {bubbles: true}));
      } catch (problem) {
        problems.push(`${id}: ${problem.message}`);
      }
    };
    // Each control is toggled twice: the handler runs, and the panel is left the
    // way it was so the pixel count below still measures the rendered actor.
    for (const id of ["toggle-bones", "toggle-grid", "toggle-floor", "toggle-path",
                      "toggle-lock", "toggle-names", "toggle-follow", "toggle-overlays"]) {
      toggle(id);
      toggle(id);
    }

    const view = document.getElementById("view-combo");
    for (const value of ["front", "top", "right", "perspective"]) {
      try {
        view.value = value;
        view.dispatchEvent(new Event("change", {bubbles: true}));
      } catch (problem) {
        problems.push(`view ${value}: ${problem.message}`);
      }
    }

    for (const id of ["action-frame-all", "action-reset-locks", "tl-first", "tl-next",
                      "tl-last", "tl-play"]) {
      try {
        document.getElementById(id).click();
      } catch (problem) {
        problems.push(`${id}: ${problem.message}`);
      }
    }
    await new Promise((resolve) => setTimeout(resolve, 400));
    document.getElementById("tl-play").click();   // stop playback again

    // The camera: dragging orbits, the wheel zooms, a gizmo endpoint switches the
    // preset, and a double click reframes. All of it is pointer-driven.
    const stage = document.getElementById("stage");
    const stageBox = stage.getBoundingClientRect();
    const camera = state.renderer.state;
    const pointer = (type, extra) => stage.dispatchEvent(new PointerEvent(type,
      Object.assign({bubbles: true, pointerId: 9, button: 0,
                     clientX: stageBox.left + stageBox.width / 2,
                     clientY: stageBox.top + stageBox.height / 2}, extra)));
    const yawBefore = camera.orbit.yaw;
    pointer("pointerdown");
    pointer("pointermove", {clientX: stageBox.left + stageBox.width / 2 + 40});
    pointer("pointerup");
    if (Math.abs(camera.orbit.yaw - yawBefore) < 0.01) problems.push("orbit did not turn");
    const distanceBefore = camera.orbit.distance;
    stage.dispatchEvent(new WheelEvent("wheel", {bubbles: true, cancelable: true,
                                                 deltaY: -120}));
    if (Math.abs(camera.orbit.distance - distanceBefore) < 1e-3) problems.push("wheel did not zoom");
    const gizmo = (camera.gizmo || []).find((entry) => entry[2] === "Front");
    if (!gizmo) {
      problems.push("gizmo endpoint missing");
    } else {
      stage.dispatchEvent(new PointerEvent("pointerdown", {
        bubbles: true, pointerId: 10, button: 0,
        clientX: stageBox.left + gizmo[0], clientY: stageBox.top + gizmo[1],
      }));
      if (camera.view !== "front") problems.push(`gizmo left view ${camera.view}`);
      const view = document.getElementById("view-combo");
      view.value = "perspective";
      view.dispatchEvent(new Event("change", {bubbles: true}));
    }
    stage.dispatchEvent(new MouseEvent("dblclick", {bubbles: true}));

    // The trim reset must restore the whole clip and the timeline must still paint.
    RGB.Timeline.state.trim = {start: 2, end: Math.max(3, RGB.Timeline.state.frames - 2)};
    RGB.Timeline.repaint();
    document.getElementById("action-reset-trim").click();
    const trim = RGB.Timeline.state.trim;
    const reset = trim.start === 0 && trim.end >= RGB.Timeline.state.frames;
    if (!reset) problems.push(`trim reset left ${trim.start}..${trim.end}`);

    state.renderer.draw();
    const report = state.renderer.selftestReport();
    const lit = Number((report.match(/(\d+) lit pixels/) || [0, "0"])[1]);
    if (!lit) problems.push("viewport stopped drawing");
    const ok = problems.length === 0;
    const label = `interaction-selftest: ${ok ? "ok" : "fail"} lit=${lit} ` +
                  `problems=${problems.slice(0, 3).join(" | ") || "none"}`;
    document.getElementById("status").textContent = label;
    document.title = label;
  }

  // --- boot --------------------------------------------------------------------
  async function refreshHealth() {
    try {
      const health = await api.get("/api/health");
      state.health = health;
      shell.setGpu(health.gpu || null);
    } catch (problem) {
      state.health = null;
      shell.setGpu(null);
    }
    try {
      state.assets = (await api.get("/api/models")).assets || [];
      RGB.Sidebar.setModels(state.assets);
    } catch (problem) {
      state.assets = [];
    }
  }

  // Resource Safety belongs to this installation, not to a project, so it loads
  // once and is written through /api/settings.
  async function loadLocalSettings() {
    const toggle = document.getElementById("resource-safety");
    if (!toggle) return;
    try {
      const body = await api.get("/api/settings");
      if (body && typeof body.resource_safety === "boolean")
        toggle.checked = body.resource_safety;
      const hint = document.getElementById("sampling-hint");
      if (hint && body && body.camera_views)
        hint.textContent = t("sidebar.samplingHint", {views: body.camera_views});
    } catch (problem) {
      /* an older server has no settings route; the guard defaults on */
    }
    if (toggle.dataset.wired) return;
    toggle.dataset.wired = "1";
    toggle.addEventListener("change", async () => {
      try {
        const body = await api.post("/api/settings", {resource_safety: toggle.checked});
        if (body && typeof body.resource_safety === "boolean")
          toggle.checked = body.resource_safety;
        const hint = document.getElementById("sampling-hint");
        if (hint && body && body.camera_views)
          hint.textContent = t("sidebar.samplingHint", {views: body.camera_views});
        shell.setStatus("message.settingsSaved", "ok");
      } catch (problem) {
        toggle.checked = !toggle.checked;
        shell.setStatus("message.error", "bad", {message: problem.message});
      }
    });
  }

  // Headless check: retiring a project asks twice, and the first click must be the one that
  // only arms it. The second click is never made here — this asserts the guard, not the deletion.
  async function retireSelftest() {
    const id = state.projectId;
    openProjectDialog();
    let button = null;
    for (let attempt = 0; attempt < 20 && !button; attempt += 1) {
      await new Promise((resolve) => setTimeout(resolve, 250));
      button = document.querySelector(`button[data-project="${id}"]`);
    }
    let armed = false;
    if (button) {
      button.click();
      await new Promise((resolve) => setTimeout(resolve, 600));
      armed = button.classList.contains("armed");
    }
    let kept = false;
    try {
      const answer = await RGB.Api.get(`${RGB.Api.projectPath(id)}`);
      kept = Boolean(answer && answer.id === id);
    } catch (problem) {
      kept = false;
    }
    const ok = Boolean(button) && armed && kept;
    const label = `retire-selftest: ${ok ? "ok" : "fail"} armed=${armed} kept=${kept}`;
    document.getElementById("status").textContent = label;
    document.title = label;
  }

  // Headless check: a sidebar button that asks for one stage on its own. The stages need
  // models this fixture does not carry, and nothing else proves the click reaches the route,
  // so the request it makes is what gets recorded.
  async function stageButtonSelftest(buttonId, wanted) {
    const button = document.getElementById(buttonId);
    const original = RGB.Api.post;
    let sent = null;
    RGB.Api.post = async (path, payload) => {
      sent = {path, payload};
      return {id: "selftest", state: "queued"};
    };
    try {
      if (button) button.click();
    } finally {
      RGB.Api.post = original;
    }
    // The job poller that click started writes the footer a second later; the report goes
    // last so the dump carries it.
    await new Promise((resolve) => setTimeout(resolve, 1600));
    const from = sent && sent.payload ? sent.payload.from : "none";
    const project = sent && sent.payload ? sent.payload.project : "none";
    const expected = state.project && state.project.id;
    const ok = Boolean(button) && Boolean(sent) && sent.path === "/api/jobs" &&
               from === wanted && project === expected;
    const label = `${wanted}-selftest: ${ok ? "ok" : "fail"} from=${from} project=${project}`;
    document.getElementById("status").textContent = label;
    document.title = label;
  }

  async function faceSelftest() {
    return stageButtonSelftest("action-face", "face");
  }

  async function handsSelftest() {
    return stageButtonSelftest("action-hands", "hands");
  }

  async function boot() {
    shell.init();
    state.renderer = RGB.StageRenderer(document.getElementById("stage"), {
      labels: document.getElementById("viewport-labels"),
      onCamera: () => saveWorkspace(),
      // Dragging leaves the fixed presets; the combo has to follow.
      onView: (name) => {
        const combo = document.getElementById("view-combo");
        if (combo && combo.value !== name) combo.value = name;
      },
    });
    // The page owns a translated empty state (#viewport-empty); the viewport HUD
    // must not draw a second one underneath it.
    state.renderer.setEmptyHint(false);
    // Ticking a row changes who is reconstructed and therefore what the viewport
    // shows; picking the active row only moves the editing focus.
    RGB.People.init({onChange: (project) => {
      state.project = project;
      applyActorStyle();
      if (!state.projectId) return;
      RGB.Timeline.setProject(project, windowRange(project));
      loadOtherActors(state.projectId, project);
    }});
    RGB.Sidebar.init({
      callbacks: {
        reconstruct: () => startJob("people"),
        applyCorrection: () => startJob("correct"),
        preparePreview: () => startJob("export"),
        // The face stage reads the tracking table and nothing else, so it can run on its own
        // without invalidating the motion cache.
        runFace: () => startJob("face"),
        // The native FLAME head is a run + download: the forward runs over the take and the
        // head is built into a `.blend`. It does not touch the motion cache or the viewport.
        runFlame: () => runFlame(),
        // Same head, driven from this take's ARKit-52 weights through the fitted map instead
        // of the SMIRK coefficients — so a take with only ARKit data still yields a head.
        runFlameArkit: () => runFlame("arkit"),
        // The unified face track: one file carrying the ARKit-52 weights, the head-pose values
        // and a reference to the FLAME coeffs, so a rig/ARKit/FLAME consumer reads one source.
        runFaceTrack: () => runFaceTrack(),
        // The two face deliverables are written from the stage's own artifact, on demand: the
        // ARKit weight track, and the rig a control point drives.
        exportFaceArkit: () => exportFace("face/arkit", "face_arkit.json"),
        exportFaceRig: () => exportFace("face/rig", "face_rig.json"),
        // The hand pass does feed placement and the delivery, so this one runs the rest of the
        // chain — it is the SAM pass it saves, not the correction.
        runHands: () => startJob("hands"),
        cancel: cancelJob,
        modelManager: modelManagerDialog,
      },
    });
    // The character foot lock is a correction setting and is saved there, debounced;
    // the take is judged stale against the stored setting, so the rebuild waits for
    // the save to land before it asks.
    const characterFoot = document.getElementById("corr-character-foot");
    if (characterFoot)
      characterFoot.addEventListener("change", () => {
        window.setTimeout(refreshStaleCharacter, 600);
      });
    initShortcuts();
    loadLocalSettings();
    const hamer = document.getElementById("toggle-hamer");
    if (hamer) {
      hamer.addEventListener("change", async () => {
        if (!state.projectId) {
          hamer.checked = !hamer.checked;
          shell.setStatus("message.noProject", "bad");
          return;
        }
        try {
          await api.post(`${api.projectPath(state.projectId)}/hands`, {hamer: hamer.checked});
          shell.setStatus("message.handsSaved", "ok");
        } catch (problem) {
          hamer.checked = !hamer.checked;
          shell.setStatus("message.error", "bad", {message: problem.message});
        }
      });
    }

    document.getElementById("action-open-project").addEventListener("click", () => {
      shell.closeMenus();
      openProjectDialog();
    });
    document.getElementById("action-import-character").addEventListener("click", () => {
      shell.closeMenus();
      // The panel imports, lists and maps a character rig; it needs an open project.
      RGB.Assembly.open();
    });
    document.getElementById("action-export").addEventListener("click", () => {
      shell.closeMenus();
      exportDialog();
    });
    document.getElementById("action-export-preview").addEventListener("click", () => {
      shell.closeMenus();
      exportPreview();
    });
    document.getElementById("action-save-as").addEventListener("click", () => {
      shell.closeMenus();
      saveAsDialog();
    });
    document.getElementById("action-open-folder").addEventListener("click", () => {
      shell.closeMenus();
      if (!state.project) return shell.setStatus("message.noProject", "bad");
      api.post(`${api.projectPath(state.project.id)}/open`, {}).catch((problem) => {
        shell.setStatus("message.error", "bad", {message: problem.message});
      });
    });
    document.getElementById("action-check-system").addEventListener("click", () => {
      shell.closeMenus();
      systemDialog();
    });
    document.getElementById("action-controls").addEventListener("click", () => {
      shell.closeMenus();
      controlsDialog();
    });
    document.getElementById("action-find-people").addEventListener("click", () => {
      if (!state.project) return shell.setStatus("message.noProject", "bad");
      startJob("detect");
    });
    document.getElementById("action-reset-locks").addEventListener("click", () => {
      if (RGB.Timeline.clearLocks) RGB.Timeline.clearLocks();
    });
    document.getElementById("action-reset-trim").addEventListener("click", () => {
      if (RGB.Timeline.resetTrim) RGB.Timeline.resetTrim();
    });
    document.getElementById("take-combo").addEventListener("change", (event) => {
      if (event.target.value) openProject(event.target.value);
    });

    const query = new URLSearchParams(location.search);
    const initial = query.get("project");
    await refreshHealth();
    if (initial) await openProject(initial);
    else shell.setStatus("footer.noProject", "");
    const selftest = query.get("selftest");
    // The Model Manager needs no project, so it runs either way.
    if (selftest === "models") await modelSelftest(query);
    else if (initial && selftest === "footlock") await footLockSelftest();
    else if (initial && selftest === "lang") await languageSelftest(query);
    else if (initial && selftest === "export") await exportSelftest();
    else if (initial && selftest === "assembly") await assemblySelftest();
    else if (initial && selftest === "face") await faceSelftest();
    else if (initial && selftest === "hands") await handsSelftest();
    else if (initial && selftest === "retire") await retireSelftest();
    else if (initial && selftest === "vmd") await vmdSelftest();
    else if (initial && selftest === "timeline") await timelineSelftest();
    else if (initial && selftest === "upload") await uploadSelftest();
    else if (initial && selftest === "render") await renderSelftest();
    else if (initial && selftest === "interactions") await interactionSelftest();
    else if (initial && selftest === "actors") await actorSelftest();
    else if (initial && selftest === "flow") await flowSelftest(query);
  }

  // The assembly panel rebuilds a character's take whenever its map changes; when that
  // character is the one the viewport is showing, its animation and baked surface were just
  // rewritten under it and the selection is re-run.
  async function reloadCharacter(id) {
    const select = document.getElementById("select-character");
    if (!select || !id || select.value !== id) return;
    await selectCharacter(id);
  }

  window.RGB.App = {
    openProject,
    reloadCharacter,
    refreshProject,
    startJob,
    openProjectDialog,
    exportDialog,
    saveAsDialog,
    systemDialog,
    refreshStatus: () => shell.setProjectTitle(describeLabel(state.project)),
    state,
  };

  boot().catch((problem) => {
    shell.setStatus("message.error", "bad", {message: problem.message});
  });
})();
