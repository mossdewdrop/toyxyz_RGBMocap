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
  // The slots as the body is built, so the list reads down a chain instead of as one flat
  // column: the hips carry the spine and the legs, the spine carries the neck and the arms.
  const SLOT_PARENT = {
    Spine: "Hips", LeftUpLeg: "Hips", RightUpLeg: "Hips",
    Spine1: "Spine", Spine2: "Spine1", Neck: "Spine2",
    Head: "Neck", LeftShoulder: "Spine2", RightShoulder: "Spine2",
    LeftArm: "LeftShoulder", RightArm: "RightShoulder",
    LeftForeArm: "LeftArm", RightForeArm: "RightArm",
    LeftHand: "LeftForeArm", RightHand: "RightForeArm",
    LeftLeg: "LeftUpLeg", RightLeg: "RightUpLeg",
    LeftFoot: "LeftLeg", RightFoot: "RightLeg",
    LeftToeBase: "LeftFoot", RightToeBase: "RightFoot",
  };
  // The hands carry fifteen slots each, the same way the export does: five fingers of three
  // phalanges, hanging off the hand slot they belong to.
  const FINGERS = ["Thumb", "Index", "Middle", "Ring", "Pinky"];
  const FINGER_SLOTS = [];
  for (const side of ["Left", "Right"])
    for (const finger of FINGERS)
      for (let segment = 1; segment <= 3; segment += 1)
        FINGER_SLOTS.push(`${side}Hand${finger}${segment}`);
  for (const slot of FINGER_SLOTS) {
    const match = /^(Left|Right)Hand(Thumb|Index|Middle|Ring|Pinky)([123])$/.exec(slot);
    const side = match[1];
    const finger = match[2];
    const segment = Number(match[3]);
    SLOT_PARENT[slot] = segment === 1 ? `${side}Hand`
      : `${side}Hand${finger}${segment - 1}`;
  }
  // Trunk first, then each limb outward, then the legs.
  const BODY_ORDER = ["Hips", "Spine", "Spine1", "Spine2", "Neck", "Head",
                      "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
                      "RightShoulder", "RightArm", "RightForeArm", "RightHand",
                      "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase",
                      "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase"];
  // The list shows each hand followed by its fingers; the A-pose figure is the body only,
  // because a finger has no canonical position on a mannequin.
  const SLOT_ORDER = [];
  for (const slot of BODY_ORDER) {
    SLOT_ORDER.push(slot);
    if (slot !== "LeftHand" && slot !== "RightHand") continue;
    const side = slot.slice(0, slot.length - 4);
    for (const finger of FINGERS)
      for (let segment = 1; segment <= 3; segment += 1)
        SLOT_ORDER.push(`${side}Hand${finger}${segment}`);
  }
  // Same order the reference walks: trunk first, then the limbs, then the fingers.
  const GUIDE = SLOT_ORDER;

  function slotDepth(slot) {
    let depth = 0;
    for (let walk = slot; SLOT_PARENT[walk] && depth < 12; walk = SLOT_PARENT[walk])
      depth += 1;
    return depth;
  }

  const state = {
    characters: [],
    id: null,
    skeleton: null,
    // Bone name → index in the skeleton, for the row hover's viewport highlight.
    boneIndex: null,
    map: null,
    // The character's own take, once one exists: `{parsed, frame, receipt}`. With it the
    // panel draws the character posed instead of at rest, which is the only way a choice
    // about the hands can be *seen* rather than read about.
    take: null,
    // The project the loaded take belongs to: switching projects while the panel
    // is open must re-read the take, not keep the previous project's motion.
    takeProject: null,
    // `align_hands` is a request option on the retarget: the source's hand-bone rotations
    // are applied to the character's hand rest directions as-is, or its rest directions are
    // first turned onto the source's. Both are kept, because the second straightens the
    // fingers but turns the palm.
    alignHands: true,
    // How the take's root travels: the original's scaled path, the source's own translation,
    // or no horizontal travel at all. `retarget_rig --root-motion` in a word.
    rootMotion: "reference",
    presets: [],
    thumbnailTries: 0,
    armed: GUIDE[0],
    // The slot a click on a bone in the viewport should fill, when the pipette put the panel in
    // picking mode — null when a click just selects.
    picking: null,
    // `{positions, indices}` of the character's own mesh at rest, and the drawable skeleton
    // derived from `skeleton` (kept until the skeleton or the pose changes).
    mesh: null,
    // The rasterised surface (`meshLayer`) and the view it was drawn for, so pointer moves only
    // repaint the bones.
    meshLayer: null,
    meshLayerKey: "",
    meshVersion: 0,
    turning: false,
    rows: null,
    rowsFor: null,
    geometry: null,
    geometryFor: null,
    geometryKey: "",
    yaw: -0.35,
    pitch: 0,
    panX: 0,
    panY: 0,
    zoom: 1,
    // What the viewport draws: the rig itself at rest, or the character posed by its own take.
    // The slots have their own picture beside it.
    display: "rest",
    // The slots drawn as an A-pose figure next to the rig: the target list in its own shape.
    targets: true,
    // Which figure the target panel shows: the body, or one open hand, and which hand.
    targetMode: "body",
    targetHand: "Left",
    targetHover: -1,
    dropSlot: null,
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

  // The character library is shared by every project, so its routes hang off the
  // root, not off a project; only the take is per project.
  function base() {
    return "/api/characters";
  }

  // Body and finger slots live in two groups of the same map; one lookup reads both.
  function project(slot) {
    if (!state.map) return null;
    if (state.map.fingers && slot in state.map.fingers) return state.map.fingers[slot];
    return state.map.body ? state.map.body[slot] : null;
  }

  // The rows live in their own scroller inside the slot column, and the bone menu is an
  // overlay of the column: an absolutely positioned child of a scrolling box travels with the
  // content, so a menu opened for row 46 would scroll out of sight the moment the list moved.
  function slotRows() {
    return document.getElementById("assembly-rows") ||
      document.getElementById("assembly-slots");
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
      frame: document.getElementById("assembly-frame"),
      takeStatus: document.getElementById("assembly-take-status"),
      presetChoose: document.getElementById("assembly-preset"),
      presetAdd: document.getElementById("assembly-preset-add"),
      presetDelete: document.getElementById("assembly-preset-delete"),
      removeCharacter: document.getElementById("assembly-remove"),
      presetSave: document.getElementById("assembly-preset-save"),
    };
  }

  // What the viewport draws: the rig itself at rest, or the character posed by its own take.
  // The slots have their own picture beside it (`drawTargets`), never instead of the rig.
  function geometry() {
    const skeleton = state.skeleton;
    if (!skeleton) return null;
    const key = `${state.display}|${state.take ? state.take.frame || 0 : -1}`;
    if (state.geometryFor === skeleton && state.geometryKey === key && state.geometry)
      return state.geometry;
    const rig = boneGeometry();
    state.geometry = rig;
    state.geometryFor = skeleton;
    state.geometryKey = key;
    return rig;
  }

  // The skeleton as drawable geometry: a bone runs from its own point to where its children
  // are. This is the viewport's own rule — `buildBones` in renderer.js sizes each octahedron
  // by the mean of its children's offsets — and it is why the scene's skeleton reads as one
  // connected figure. A bone with a single child ends exactly on that child, a joint with
  // several ends between them, and a leaf has nothing to point at.
  function boneGeometry() {
    const bones = state.skeleton.bones;
    // At rest the panel edits the rig against the pose the descriptor defines. With the take
    // switched on it draws the character as its own delivered motion poses it — the only way
    // to see what a mapping does to the body rather than to a T-pose.
    const posed = state.display === "take" ? posedPositions() : null;
    const head = bones.map((bone) => {
      const point = posed && posed.get(bone.name);
      return point ? point.slice(0, 3) : bone.rest.slice(0, 3);
    });
    const kids = bones.map(() => []);
    for (let index = 0; index < bones.length; index += 1) {
      const parent = bones[index].parent;
      if (parent >= 0 && parent < bones.length) kids[parent].push(index);
    }
    const lengths = [];
    for (const bone of bones) if (bone.length > 0) lengths.push(bone.length);
    lengths.sort((a, b) => a - b);
    const median = lengths.length ? lengths[Math.floor(lengths.length / 2)] : 0.1;
    const mean = lengths.length ? lengths.reduce((sum, value) => sum + value, 0) / lengths.length : 0.1;
    const spread = lengths.length
      ? Math.sqrt(lengths.reduce((sum, value) => sum + (value - mean) ** 2, 0) / lengths.length)
      : median * 0.5;
    // A leaf is a nub about as long as a typical joint gap — where the next joint would
    // be — because that is the only length that follows the rig. A joint-only FBX hands
    // Blender the same default for every bone, and on a rig that arrived at the wrong
    // scale that default was most of the body: the declared number never sizes a leaf.
    const diagonal = (() => {
      const low = [Infinity, Infinity, Infinity];
      const high = [-Infinity, -Infinity, -Infinity];
      for (const point of head)
        for (let axis = 0; axis < 3; axis += 1) {
          if (point[axis] < low[axis]) low[axis] = point[axis];
          if (point[axis] > high[axis]) high[axis] = point[axis];
        }
      return Math.hypot(high[0] - low[0], high[1] - low[1], high[2] - low[2]) || 1;
    })();
    const leafLength = Math.max(median, mean - spread * 0.5, diagonal * 0.01);
    const bones_ = bones.map((bone, index) => {
      const from = head[index];
      // The tail is wherever the children are, averaged. One child makes it land on that child
      // exactly, which is what "the bones are connected" means; several make it point between
      // them. Measuring the bone's own length away from its *parent* instead put every tail
      // somewhere no child sits, and the skeleton read as a pile of loose diamonds.
      let tail = null;
      if (kids[index].length) {
        let mx = 0, my = 0, mz = 0;
        for (const kid of kids[index]) {
          mx += head[kid][0] - from[0];
          my += head[kid][1] - from[1];
          mz += head[kid][2] - from[2];
        }
        mx /= kids[index].length;
        my /= kids[index].length;
        mz /= kids[index].length;
        if (Math.hypot(mx, my, mz) > 1e-4) tail = [from[0] + mx, from[1] + my, from[2] + mz];
      }
      if (!tail) {
        // Nothing to point at, or every child sits on the joint itself: point away from
        // the parent by one joint gap of *this* chain — the distance to the parent's
        // joint is where the bone it hangs off ends. A leaf's declared length is never
        // used: it is a default on a joint-only rig, and a stray helper on the rest.
        let direction = [0, 0, 1];
        let gap = 0;
        if (bone.parent >= 0 && bone.parent < head.length) {
          const parentFrom = head[bone.parent];
          const delta = [from[0] - parentFrom[0], from[1] - parentFrom[1], from[2] - parentFrom[2]];
          const size = Math.hypot(delta[0], delta[1], delta[2]);
          if (size > 1e-6) direction = [delta[0] / size, delta[1] / size, delta[2] / size];
          gap = size;
        }
        const declared = Number(bone.length) > 1e-4 ? bone.length : leafLength;
        // Capped at a typical segment for the whole rig, so a helper bone parked far
        // from its parent cannot stretch a nub across the body.
        const usable = Math.max(
          kids[index].length ? declared : Math.min(gap || leafLength, leafLength), 1e-4);
        tail = [from[0] + direction[0] * usable, from[1] + direction[1] * usable,
                from[2] + direction[2] * usable];
      }
      const span = Math.hypot(tail[0] - from[0], tail[1] - from[1], tail[2] - from[2]);
      return {name: bone.name, parent: bone.parent, depth: bone.depth, head: from, tail,
              length: span, width: span * 0.12, leaf: kids[index].length === 0, assigned: false};
    });
    // Widths in a second pass, because a leaf takes its parent's thickness and the parent has
    // to be settled first: a rig hands a leaf whatever length it likes, and a nub sized from
    // that length covers the bones around it. A bone with no parent to inherit from takes the
    // rig's ten thinnest bones as its own.
    const thinnest = bones_.filter((entry) => !entry.leaf).map((entry) => entry.width)
      .sort((a, b) => a - b).slice(0, 10);
    const thinWidth = thinnest.length
      ? thinnest.reduce((sum, value) => sum + value, 0) / thinnest.length : 0.01;
    for (const entry of bones_) {
      if (!entry.leaf) continue;
      const parent = entry.parent >= 0 ? bones_[entry.parent] : null;
      entry.width = parent && parent.width > 0 ? parent.width : thinWidth;
    }
    return {bones: bones_, median, spread};
  }

  // The body's own layout, in metres for a 1.7 m figure: every slot where a human has it, in
  // A-pose. Drawn instead of the rig, it answers "what got mapped where" at a glance, which a
  // rig of three hundred helper bones cannot.
  const SLOT_POSE = {
    Hips: [0, 0, 0.56], Spine: [0, 0, 0.64], Spine1: [0, 0, 0.72], Spine2: [0, 0, 0.80],
    Neck: [0, 0, 0.86], Head: [0, 0, 0.92],
    LeftShoulder: [0.07, 0, 0.82], LeftArm: [0.17, 0, 0.77],
    LeftForeArm: [0.35, 0, 0.59], LeftHand: [0.51, 0, 0.43],
    LeftUpLeg: [0.12, 0, 0.54], LeftLeg: [0.12, 0, 0.30],
    LeftFoot: [0.12, -0.02, 0.05], LeftToeBase: [0.12, -0.12, 0.02],
  };

  function slotPose() {
    const at = new Map();
    for (const [slot, point] of Object.entries(SLOT_POSE)) {
      at.set(slot, point);
      // +x is the character's left, the same convention the map is written in.
      if (slot.startsWith("Left"))
        at.set("Right" + slot.slice(4), [-point[0], point[1], point[2]]);
    }
    // Body slots only: a finger has no position on the figure, and its parent link would
    // point the hand's tail at nothing.
    const kids = new Map();
    for (const slot of BODY_ORDER) {
      const parent = SLOT_PARENT[slot];
      if (!parent) continue;
      if (!kids.has(parent)) kids.set(parent, []);
      kids.get(parent).push(slot);
    }
    const bones_ = BODY_ORDER.map((slot) => {
      const from = at.get(slot);
      const order = kids.get(slot) || [];
      // The tail is the child that carries the figure onward — the trunk before a limb, the
      // index finger before the others — so every octahedron ends on a joint that exists.
      let tail = null;
      if (order.length && at.get(order[0])) {
        tail = at.get(order[0]).slice();
      } else if (slot === "Head") {
        tail = [from[0], from[1], from[2] + 0.09];
      } else if (slot === "LeftToeBase" || slot === "RightToeBase") {
        tail = [from[0], from[1] - 0.06, from[2]];
      } else {
        tail = [from[0], from[1], from[2] + 0.04];
      }
      return {name: slot, slot, parent: -1, depth: slotDepth(slot), head: from, tail,
              length: Math.hypot(tail[0] - from[0], tail[1] - from[1], tail[2] - from[2]),
              width: 0.012, leaf: order.length === 0, assigned: Boolean(project(slot))};
    });
    return {bones: bones_, median: 0.012, spread: 0.004, slots: true};
  }

  // The palm's own layout: one hand's fifteen finger slots, laid out flat. Fingers are five
  // straight chains of three, so every phalanx has a joint of its own to drop a bone on. The
  // body figure leaves them out on purpose — a mannequin has no room for them, and a fingertip
  // is a centimetre of screen — which is why they get a page of their own.
  const HAND_LAYOUT = [
    // finger, base x, base z, the three segment lengths, how far the finger leans out
    ["Thumb", 0.032, 0.030, [0.030, 0.026, 0.020], 0.62],
    ["Index", 0.030, 0.086, [0.032, 0.026, 0.019], 0.0],
    ["Middle", 0.010, 0.088, [0.036, 0.029, 0.021], 0.0],
    ["Ring", -0.011, 0.085, [0.033, 0.026, 0.019], 0.0],
    ["Pinky", -0.030, 0.080, [0.026, 0.020, 0.016], 0.0],
  ];

  function handPose(side) {
    const sign = side === "Left" ? 1 : -1;
    const mirror = (point) => [point[0] * sign, point[1], point[2]];
    const bones_ = [{
      name: `${side}Hand`, slot: `${side}Hand`, label: "Hand", parent: -1,
      depth: slotDepth(`${side}Hand`), head: mirror([0, 0, 0]), tail: mirror([0, 0, 0.086]),
      length: 0.086, width: 0.012, leaf: false, assigned: Boolean(project(`${side}Hand`)),
    }];
    for (const [finger, baseX, baseZ, lengths, lean] of HAND_LAYOUT) {
      // Every finger stays in the picture's plane: x across, z up, the thumb leaning out
      // instead of standing straight like the rest.
      const direction = [lean, 0, Math.sqrt(1 - lean * lean)];
      let head = [baseX, 0, baseZ];
      for (let segment = 1; segment <= 3; segment += 1) {
        const step = lengths[segment - 1];
        const tail = [head[0] + direction[0] * step, 0, head[2] + direction[2] * step];
        const slot = `${side}Hand${finger}${segment}`;
        bones_.push({
          name: slot, slot, label: `${finger[0]}${segment}`, parent: -1,
          depth: slotDepth(slot), head: mirror(head), tail: mirror(tail),
          length: step, width: 0.010, leaf: segment === 3,
          assigned: Boolean(project(slot)),
        });
        head = tail;
      }
    }
    return {bones: bones_, median: 0.010, spread: 0.003, slots: true, palm: true};
  }

  // Every mesh the character carries, at rest: positions and triangles in one world-space pair
  // of arrays. The assembly panel needs the silhouette to judge a mapping, not a deformer.
  function buildMesh(document_, buffer) {
    if (!document_ || !buffer || !Array.isArray(document_.buffers) || !Array.isArray(document_.meshes))
      return null;
    const named = new Map();
    for (const entry of document_.buffers) named.set(entry.name, entry);
    // Byte-accurate slices: `new Float32Array(buffer, offset, count)` also demands that the
    // offset be a multiple of the element size, and a descriptor packs its buffers tightly.
    const view_ = (entry) => {
      if (!entry) return null;
      const width = entry.dtype === "u16" ? 2 : entry.dtype === "u8" ? 1 : 4;
      const start = entry.offset;
      const end = start + entry.count * width;
      if (!(end <= buffer.byteLength)) return null;
      const bytes = buffer.slice(start, end);
      if (entry.dtype === "u32") return new Uint32Array(bytes);
      if (entry.dtype === "i32") return new Int32Array(bytes);
      if (entry.dtype === "u16") return new Uint16Array(bytes);
      if (entry.dtype === "u8") return new Uint8Array(bytes);
      return new Float32Array(bytes);
    };
    const positions = [];
    const indices = [];
    let base = 0;
    for (const mesh of document_.meshes) {
      const buffers = mesh.buffers || {};
      // Only the skinned geometry: a stage scene also carries a floor, a backdrop and a logo,
      // and their boxes would set the size of everything that follows the skeleton.
      const weights = named.get(buffers.weights);
      const pairs = named.get(buffers.pairs);
      if (!weights || !pairs || !weights.count || !pairs.count) continue;
      const position = view_(named.get(buffers.positions));
      const index = view_(named.get(buffers.indices));
      if (!position || !index) continue;
      // No `matrix_world`: a skinned mesh's positions are already in the armature's bind space,
      // which is the space the skeleton's rest positions are in — measured on a real character,
      // its bind-space box (-0.442..0.442 x, 0..1.555 z) is the bone box (-0.415..0.415,
      // 0..1.517). Applying the mesh node's world transform was what put the two in different
      // frames and made the model not match the skeleton.
      const count = Math.floor(position.length / 3);
      for (let vertex = 0; vertex < count; vertex += 1) {
        positions.push(position[vertex * 3], position[vertex * 3 + 1], position[vertex * 3 + 2]);
      }
      for (let cell = 0; cell < index.length; cell += 1) indices.push(base + index[cell]);
      base += count;
    }
    if (!positions.length || !indices.length) return null;
    return {positions: new Float32Array(positions), indices: new Uint32Array(indices)};
  }

  // The surface is rasterised into its own canvas: 31k triangles are cheap once, and ruinous
  // on every pointer move. The triangles cannot be handed to `fill` as one path — a closed
  // surface cancels itself out under the nonzero rule, every ray that goes in comes back out,
  // which is why the silhouette drew almost nothing. They also cannot be filled one by one:
  // 31k calls take most of a second. So coverage is accumulated directly into an image, one
  // span per row: overlapping triangles simply cover the same pixels, and the whole thing is a
  // few milliseconds. `positions` is already in layer pixels; the canvas that comes back is
  // opaque and is drawn at a third of an opacity, which is what keeps the surface translucent.
  function rasteriseMesh(positions, width, height, coarse) {
    if (!state.mesh) return null;
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(width));
    canvas.height = Math.max(1, Math.round(height));
    const context = canvas.getContext("2d");
    const image = context.createImageData(canvas.width, canvas.height);
    const pixels = image.data;
    const columns = canvas.width;
    const rows = canvas.height;
    const indices = coarse ? state.mesh.coarse : state.mesh.indices;
    const xs = [0, 0, 0];
    const ys = [0, 0, 0];
    for (let cell = 0; cell + 2 < indices.length; cell += 3) {
      for (let corner = 0; corner < 3; corner += 1) {
        const at = indices[cell + corner] * 3;
        xs[corner] = positions[at];
        ys[corner] = positions[at + 1];
      }
      const first = Math.max(0, Math.floor(Math.min(ys[0], ys[1], ys[2])));
      const last = Math.min(rows - 1, Math.ceil(Math.max(ys[0], ys[1], ys[2])));
      if (first > last) continue;
      const leftmost = Math.min(xs[0], xs[1], xs[2]);
      const rightmost = Math.max(xs[0], xs[1], xs[2]);
      if (rightmost < 0 || leftmost > columns) continue;
      for (let row = first; row <= last; row += 1) {
        const y = row + 0.5;
        let low = Infinity;
        let high = -Infinity;
        for (let edge = 0; edge < 3; edge += 1) {
          const ax = xs[edge];
          const ay = ys[edge];
          const bx = xs[(edge + 1) % 3];
          const by = ys[(edge + 1) % 3];
          if ((ay <= y && by > y) || (by <= y && ay > y)) {
            const x = ax + (y - ay) * (bx - ax) / (by - ay);
            if (x < low) low = x;
            if (x > high) high = x;
          }
        }
        if (!(low <= high)) continue;
        const from = Math.max(0, Math.ceil(low - 0.5));
        const to = Math.min(columns - 1, Math.floor(high - 0.5));
        for (let column = from; column <= to; column += 1) {
          const at = (row * columns + column) * 4;
          pixels[at] = 206;
          pixels[at + 1] = 214;
          pixels[at + 2] = 226;
          pixels[at + 3] = 255;
        }
      }
    }
    context.putImageData(image, 0, 0);
    return canvas;
  }

  // Redraws coalesce to one per animation frame: hover and drag both fire far more often than
  // the panel can usefully repaint.
  let pendingFrame = 0;
  function requestDraw() {
    if (pendingFrame) return;
    const run = () => {
      pendingFrame = 0;
      draw();
    };
    if (typeof requestAnimationFrame === "function") pendingFrame = requestAnimationFrame(run);
    else run();
  }

  // The scene's own camera model — an orbit around a target followed by a pinhole
  // projection, the same one `renderer.js` feeds its GL camera — with the descriptor's Z up
  // instead of the scene's Y. Sharing it is what makes the panel read like the viewport: a
  // bone nearer the camera is longer and thicker, and the surface recedes with it.
  const FOV = (45 * Math.PI) / 180;
  // The surface is rasterised into a layer larger than the canvas so panning can move it
  // without rebuilding it; the gesture clamps the pan to keep it inside.
  const MESH_PAD = 420;

  function unit(value) {
    const length = Math.hypot(value[0], value[1], value[2]) || 1;
    return [value[0] / length, value[1] / length, value[2] / length];
  }

  function crossOf(a, b) {
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  }

  // The sphere the camera is fitted to: the figure's own bounding box.
  function figureFit(rig) {
    const low = [Infinity, Infinity, Infinity];
    const high = [-Infinity, -Infinity, -Infinity];
    for (const bone of rig.bones)
      for (const point of [bone.head, bone.tail])
        for (let axis = 0; axis < 3; axis += 1) {
          if (point[axis] < low[axis]) low[axis] = point[axis];
          if (point[axis] > high[axis]) high[axis] = point[axis];
        }
    const centre = [0, 1, 2].map((axis) =>
      Number.isFinite(low[axis]) ? (low[axis] + high[axis]) * 0.5 : 0);
    const radius = Math.max(1e-3, Math.hypot(
      high[0] - low[0], high[1] - low[1], high[2] - low[2]) * 0.5);
    return {centre, radius};
  }

  // `fit` is the sphere around the figure. Zoom dollies the camera rather than scaling the
  // picture, so the perspective stays the scene's.
  function cameraFor(width, height, fit) {
    const cy = Math.cos(state.yaw), sy = Math.sin(state.yaw);
    const cp = Math.cos(state.pitch), sp = Math.sin(state.pitch);
    const focal = (height * 0.5) / Math.tan(FOV / 2);
    const distance = Math.max(1e-3,
      (fit.radius / Math.tan(FOV / 2)) * 1.05 / Math.max(0.05, state.zoom));
    const offset = [sy * cp * distance, -cy * cp * distance, sp * distance];
    const eye = [fit.centre[0] + offset[0], fit.centre[1] + offset[1],
                 fit.centre[2] + offset[2]];
    const forward = unit([-offset[0], -offset[1], -offset[2]]);
    const right = unit(crossOf(forward, [0, 0, 1]));
    const up = crossOf(right, forward);
    const lead = (point) => {
      const rel = [point[0] - eye[0], point[1] - eye[1], point[2] - eye[2]];
      return {
        across: (rel[0] * right[0] + rel[1] * right[1] + rel[2] * right[2]) * focal,
        rise: (rel[0] * up[0] + rel[1] * up[1] + rel[2] * up[2]) * focal,
        depth: Math.max(rel[0] * forward[0] + rel[1] * forward[1] + rel[2] * forward[2],
                        1e-3),
      };
    };
    return {
      focal,
      // Canvas coordinates, pan included.
      project(point) {
        const at = lead(point);
        return [width / 2 + at.across / at.depth + state.panX,
                height / 2 - at.rise / at.depth + state.panY, at.depth];
      },
      // The padded raster layer the surface is built in: no pan, offset by MESH_PAD.
      projectPadded(point) {
        const at = lead(point);
        return [width / 2 + at.across / at.depth + MESH_PAD,
                height / 2 - at.rise / at.depth + MESH_PAD, at.depth];
      },
    };
  }

  function meshProjected(camera) {
    const source = state.mesh.positions;
    const flat = new Float32Array(source.length);
    for (let index = 0; index < source.length; index += 3) {
      const point = camera.projectPadded(
        [source[index], source[index + 1], source[index + 2]]);
      flat[index] = point[0];
      flat[index + 1] = point[1];
      flat[index + 2] = point[2];
    }
    return flat;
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

    const rig = geometry();
    if (!rig) return;
    const fit = figureFit(rig);
    const camera = cameraFor(width, height, fit);

    // The character's own surface, translucent and behind the bones — only against the rig at
    // rest, which is the only pose the unskinned surface exists in. Thirty-one thousand
    // triangles are cheap *once* and impossible sixty times a second: the drag paints bones
    // only and the surface is rebuilt when the view comes to rest, one frame later.
    if (state.mesh && (state.display === "rest" || (state.display === "take" && !state.take))) {
      const meshKey = [state.yaw.toFixed(4), state.pitch.toFixed(4), state.zoom.toFixed(4),
                       width, height, fit.radius.toFixed(4),
                       fit.centre.map((value) => value.toFixed(4)).join(","),
                       state.meshVersion].join("|");
      if (state.meshLayerKey !== meshKey) {
        state.meshLayerKey = meshKey;
        // Whole triangles even while the view turns: the decimated copy one-in-eight was a
        // hedge against an 880 ms rasteriser, and the scanline one costs 10 ms. It also read
        // as loose shards of triangles rather than as a surface.
        state.meshLayer = rasteriseMesh(meshProjected(camera), width + 2 * MESH_PAD,
                                        height + 2 * MESH_PAD, false);
      }
      if (state.meshLayer) {
        context.save();
        context.globalAlpha = 0.3;
        context.drawImage(state.meshLayer, state.panX - MESH_PAD, state.panY - MESH_PAD);
        context.restore();
      }
    }

    const assigned = new Set();
    for (const slot of BODY_SLOTS) {
      const name = project(slot);
      if (name) assigned.add(name);
    }
    // A bone a finger slot names is mapped too, and the viewport colours by that.
    for (const slot of FINGER_SLOTS) {
      const name = project(slot);
      if (name) assigned.add(name);
    }
    for (const bone of rig.bones) bone.assigned = assigned.has(bone.name);

    const screen = rig.bones.map((bone) => ({from: camera.project(bone.head),
                                             to: camera.project(bone.tail)}));
    view.screen = screen;
    // Far bones first, so the near side of the skeleton reads on top; the surfaces are already
    // behind everything, which is what "bones always on top" means here.
    const order = rig.bones.map((_, index) => index)
      .sort((a, b) => (screen[a].from[2] + screen[a].to[2]) -
                      (screen[b].from[2] + screen[b].to[2]));
    for (const index of order) {
      const bone = rig.bones[index];
      const ends = screen[index];
      // A world-unit width projected at this bone's depth: a bone further away is thinner.
      const depth = Math.max(1e-3, (ends.from[2] + ends.to[2]) * 0.5);
      drawOctahedron(context, ends.from, ends.to,
                     Math.max(1.2, bone.width * 0.5 * camera.focal / depth),
                     bone.assigned, index === view.hover,
                     state.picking !== null && index === view.hover);
    }
    if (view.hover >= 0) {
      const ends = screen[view.hover];
      context.fillStyle = "#e8eaed";
      context.font = "12px system-ui, sans-serif";
      context.fillText(rig.bones[view.hover].name, ends.from[0] + 9, ends.from[1] + 14);
    }
    drawTargets();
  }

  // -- the targets -----------------------------------------------------------
  // The 22 slots laid out as a human figure in A-pose: the target list in its own shape,
  // beside the rig rather than instead of it, so a bone can be matched by where it sits on a
  // body. It is a fixed front view — a diagram, not a model to orbit — and each joint is a
  // drop target and opens its slot's bone menu when clicked.
  function drawTargets() {
    if (!view || !view.target) return;
    const canvas = view.target;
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
    if (!state.targets) {
      view.targetScreen = null;
      return;
    }
    const pose = state.targetMode === "palm" ? handPose(state.targetHand) : slotPose();
    let left = Infinity, right = -Infinity, low = Infinity, high = -Infinity;
    for (const bone of pose.bones)
      for (const point of [bone.head, bone.tail]) {
        if (point[0] < left) left = point[0];
        if (point[0] > right) right = point[0];
        if (point[2] < low) low = point[2];
        if (point[2] > high) high = point[2];
      }
    const scale = Math.min(width / Math.max(right - left, 1e-3) * 0.82,
                           height / Math.max(high - low, 1e-3) * 0.9);
    const originX = width / 2 - ((left + right) / 2) * scale;
    const originY = height / 2 + ((low + high) / 2) * scale;
    const at = (point) => [originX + point[0] * scale, originY - point[2] * scale];
    const segments = pose.bones.map((bone) => ({slot: bone.slot, from: at(bone.head),
                                                to: at(bone.tail)}));
    view.targetScreen = segments;
    for (let index = 0; index < pose.bones.length; index += 1) {
      const bone = pose.bones[index];
      const ends = segments[index];
      const hovered = state.targetHover === index || state.dropSlot === bone.slot ||
        state.armed === bone.slot;
      const name = project(bone.slot);
      // The same octahedron the rig is drawn with: the figure is the target skeleton, and a
      // stick reads as a diagram rather than as the thing a bone has to be dropped on.
      drawOctahedron(context, ends.from, ends.to, hovered ? 5 : 3.4,
                     Boolean(name), hovered, false);
    }
    context.font = "9px system-ui, sans-serif";
    for (let index = 0; index < segments.length; index += 1) {
      const bone = pose.bones[index];
      const ends = segments[index];
      const name = project(bone.slot);
      const label = bone.label || bone.slot.replace(/^Left/, "L·").replace(/^Right/, "R·");
      // The trunk sits on the midline, so its labels alternate sides instead of stacking.
      const side = Math.abs(bone.head[0]) < 1e-6 ? (index % 2 ? -1 : 1)
                                                 : (bone.head[0] < 0 ? -1 : 1);
      context.textAlign = side < 0 ? "right" : "left";
      context.fillStyle = name ? "rgba(206, 232, 255, 0.9)" : "rgba(150, 158, 170, 0.5)";
      // The slot is the target, so the slot is what is written on the figure; what it got is
      // the second line, and only while the pointer is on it.
      context.fillText(label, ends.from[0] + side * 6, ends.from[1] + 3);
      if (state.targetHover === index && name)
        context.fillText(name, ends.from[0] + side * 6, ends.from[1] + 12);
    }
    context.textAlign = "left";
  }

  // Which target joint the pointer is over, if any. `null` outside the figure.
  function targetSlotAt(clientX, clientY) {
    if (!state.targets || !view || !view.target || !view.targetScreen) return null;
    const box = view.target.getBoundingClientRect();
    if (clientX < box.left || clientX > box.right ||
        clientY < box.top || clientY > box.bottom) return null;
    const x = clientX - box.left;
    const y = clientY - box.top;
    let best = null;
    let bestDistance = 12;
    view.targetScreen.forEach((segment, index) => {
      const ax = segment.from[0];
      const ay = segment.from[1];
      const bx = segment.to[0];
      const by = segment.to[1];
      const dx = bx - ax;
      const dy = by - ay;
      const lengthSquared = dx * dx + dy * dy || 1;
      const t = Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / lengthSquared));
      const distance = Math.hypot(x - (ax + dx * t), y - (ay + dy * t));
      if (distance <= bestDistance) {
        bestDistance = distance;
        best = {index, slot: segment.slot};
      }
    });
    return best;
  }

  // One bone as the familiar octahedron: a point at each end and a diamond belly, filled so the
  // whole segment — not just the joint — is something the pointer can land on.
  function drawOctahedron(context, from, to, halfWidth, assigned, hovered, picking) {
    const dx = to[0] - from[0];
    const dy = to[1] - from[1];
    const length = Math.hypot(dx, dy);
    if (!(length > 0.5)) return;
    const ux = dx / length;
    const uy = dy / length;
    const nx = -uy * halfWidth;
    const ny = ux * halfWidth;
    const belly = 0.16;
    const bx = from[0] + dx * belly;
    const by = from[1] + dy * belly;
    context.beginPath();
    context.moveTo(from[0], from[1]);
    context.lineTo(bx + nx, by + ny);
    context.lineTo(to[0], to[1]);
    context.lineTo(bx - nx, by - ny);
    context.closePath();
    context.fillStyle = hovered
      ? (picking ? "rgba(255, 209, 102, 0.95)" : "rgba(255, 236, 176, 0.95)")
      : assigned ? "rgba(96, 176, 255, 0.92)" : "rgba(150, 158, 170, 0.78)";
    context.fill();
    // The joint cap the viewport's overlay puts on every tail (`pushSphere` in renderer.js):
    // without it a run of octahedra still reads as a row of diamonds that only nearly touch.
    context.beginPath();
    context.arc(to[0], to[1], Math.max(1, halfWidth * 0.8), 0, Math.PI * 2);
    context.fill();
    context.lineWidth = hovered ? 2 : 1;
    context.strokeStyle = picking || hovered ? "#ffd166"
      : assigned ? "rgba(206, 232, 255, 0.9)" : "rgba(96, 104, 116, 0.9)";
    context.stroke();
  }

  // The whole segment is the target: the closest bone centre-line within reach wins, so a
  // forearm answers everywhere along it.
  function nearest(clientX, clientY) {
    if (!view || !view.screen) return -1;
    const box = view.canvas.getBoundingClientRect();
    const x = clientX - box.left;
    const y = clientY - box.top;
    let best = -1;
    let bestDistance = 14;
    view.screen.forEach((segment, index) => {
      const ax = segment.from[0];
      const ay = segment.from[1];
      const bx = segment.to[0];
      const by = segment.to[1];
      const dx = bx - ax;
      const dy = by - ay;
      const lengthSquared = dx * dx + dy * dy || 1;
      const t = Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / lengthSquared));
      const distance = Math.hypot(x - (ax + dx * t), y - (ay + dy * t));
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
    // The slot's name says which group it belongs to, and the export reads both. A map built
    // before the finger slots existed carries no `fingers` group at all, so the name decides
    // rather than the group's presence — otherwise a finger lands in `body` and the export
    // never sees it.
    const group = FINGER_SLOTS.includes(state.armed) ? "fingers" : "body";
    if (group === "fingers" && !state.map.fingers) state.map.fingers = {};
    state.map[group][state.armed] = name || null;
    const confidence = state.map.confidence || (state.map.confidence = {});
    confidence[state.armed] = name ? 1 : 0;
    state.dirty = true;
    if (state.picking) state.picking = null;
    state.status = "";
    refresh();
    scheduleSave();
  }

  // Emptying a slot is its own gesture, not a bone with an empty name: the entry goes to null
  // and its confidence with it, so the map says "nothing here" and the take fills nothing for
  // it. The slot keeps its place in the list and stays armed, one gesture from being refilled.
  function clearSlot(slot) {
    if (!state.map) return;
    const group = FINGER_SLOTS.includes(slot) ? "fingers" : "body";
    if (state.map[group]) state.map[group][slot] = null;
    const confidence = state.map.confidence || (state.map.confidence = {});
    confidence[slot] = 0;
    state.dirty = true;
    state.status = "";
    refresh();
    scheduleSave();
  }

  // Move the armed highlight without rebuilding the list. The figure beside it is the same
  // mapping seen by position, so it follows: a hovered row lights its joint, and a finger row
  // of the other hand turns the palm page to that hand rather than leaving the highlight off
  // screen.
  function markArmed() {
    const host = slotRows();
    if (host)
      for (const row of host.querySelectorAll(".assembly-slot"))
        row.classList.toggle("armed", row.dataset.slot === state.armed);
    const arm = document.getElementById("assembly-armed");
    if (arm) arm.textContent = t("assembly.armed", {slot: state.armed});
    if (state.targetMode === "palm" && FINGER_SLOTS.includes(state.armed)) {
      const side = state.armed.startsWith("Right") ? "Right" : "Left";
      if (side !== state.targetHand) {
        state.targetHand = side;
        if (view && view.handButtons)
          for (const [key, button] of Object.entries(view.handButtons))
            button.classList.toggle("on", key === side);
      }
    }
    drawTargets();
  }

  // A click on the figure names a slot; the list is where that slot's menu opens, and the
  // column is long enough (52 rows) that the row may be scrolled out of sight. Bring it into
  // view and flash it, so the menu and the row it belongs to are visibly the same thing.
  function revealSlot(slot) {
    const host = slotRows();
    if (!host) return;
    const row = [...host.querySelectorAll(".assembly-slot")]
      .find((one) => one.dataset.slot === slot);
    if (!row) return;
    row.scrollIntoView({block: "center"});
    row.classList.add("located");
    setTimeout(() => row.classList.remove("located"), 1200);
  }

  // -- the view --------------------------------------------------------------
  function resetView() {
    state.yaw = -0.35;
    state.pitch = 0;
    state.panX = 0;
    state.panY = 0;
    state.zoom = 1;
    state.meshLayerKey = "";
    requestDraw();
  }

  function setDisplay(mode) {
    if (mode === "take" && !state.take) {
      state.status = t("assembly.noTake");
      if (view && view.status) view.status.textContent = state.status;
      return;
    }
    state.display = mode;
    state.picking = null;
    state.meshLayerKey = "";
    state.status = "";
    if (view && view.status) view.status.textContent = "";
    if (view && view.modes)
      for (const [key, button] of Object.entries(view.modes))
        button.classList.toggle("on", key === mode);
    draw();
  }

  function toggleTargets() {
    state.targets = !state.targets;
    // The figure and its two button rows are one block: hidden together, so the buttons never
    // float over a panel that is drawing nothing.
    if (view && view.targetWrap) view.targetWrap.hidden = !state.targets;
    if (view && view.targetButton) view.targetButton.classList.toggle("on", state.targets);
    draw();
  }

  // The figure's two pages: the whole body, or one open palm. The finger slots have their own
  // page because three segments of a finger cannot be read on a mannequin — at that size the
  // whole hand is two centimetres of screen — and that is where a hand's mapping gets decided.
  function setTargetMode(mode) {
    if (state.targetMode === mode) return;
    state.targetMode = mode;
    state.targetHover = -1;
    state.dropSlot = null;
    if (view && view.targetModes)
      for (const [key, button] of Object.entries(view.targetModes))
        button.classList.toggle("on", key === mode);
    if (view && view.handGroup) view.handGroup.hidden = mode !== "palm";
    armFigure();
    drawTargets();
  }

  function setTargetHand(side) {
    if (state.targetHand === side) return;
    state.targetHand = side;
    state.targetHover = -1;
    state.dropSlot = null;
    if (view && view.handButtons)
      for (const [key, button] of Object.entries(view.handButtons))
        button.classList.toggle("on", key === side);
    armFigure();
    drawTargets();
  }

  // The figure in view decides what is armed: the first slot it draws that no bone fills yet,
  // so switching pages leaves the operator one Enter away from the next empty joint.
  function armFigure() {
    const slots = state.targetMode === "palm"
      ? FINGER_SLOTS.filter((slot) => slot.startsWith(`${state.targetHand}Hand`))
      : BODY_ORDER;
    state.armed = slots.find((slot) => !project(slot)) || slots[0] || state.armed;
    markArmed();
  }

  // The name plate that follows the pointer while a bone is carried, and the slot row under
  // it: the drop target has to look like one before the button comes up, not after.
  function showDragLabel(x, y, text) {
    if (!view || !view.dragLabel) return;
    const label = view.dragLabel;
    label.textContent = text;
    label.hidden = false;
    label.style.left = `${Math.round(x + 14)}px`;
    label.style.top = `${Math.round(y + 12)}px`;
  }

  function hideDragLabel() {
    if (view && view.dragLabel) view.dragLabel.hidden = true;
    markDrop(null);
  }

  function markDrop(slot) {
    if (state.dropSlot === slot) return;
    state.dropSlot = slot;
    const host = slotRows();
    if (host)
      for (const row of host.querySelectorAll(".assembly-slot"))
        row.classList.toggle("drop", row.dataset.slot === slot);
    // The figure beside the list is the other half of the same target: a carried bone that
    // reaches a joint has to make that joint light up, or the operator cannot tell which one
    // the button will land on.
    drawTargets();
  }

  function boneIndex(name) {
    if (!state.boneIndex) return -1;
    const index = state.boneIndex.get(name);
    return index === undefined ? -1 : index;
  }

  function slotConfidence(slot) {
    return (state.map && state.map.confidence && state.map.confidence[slot]) || 0;
  }

  // How many filled slots came from geometry with low confidence, for the status line.
  function uncertainSlots() {
    let count = 0;
    for (const slot of SLOT_ORDER) {
      const confidence = slotConfidence(slot);
      if (project(slot) && confidence > 0 && confidence < 0.6) ++count;
    }
    return count;
  }

  // -- picking and the bone list ---------------------------------------------
  // The pipette arms one slot, and the next click on a bone anywhere in the viewport fills it:
  // the fast path for a mapping built from the picture rather than from a list of names.
  function beginPicking(slot) {
    // Picking means clicking a bone of the rig, so the view has to be showing the rig.
    if (state.display !== "rest") setDisplay("rest");
    state.picking = slot;
    state.armed = slot;
    state.status = t("assembly.picking", {slot});
    refresh();
    draw();
  }

  function slotUnder(clientX, clientY) {
    const element = document.elementFromPoint(clientX, clientY);
    const row = element && element.closest ? element.closest(".assembly-slot") : null;
    return row ? row.dataset.slot || null : null;
  }

  // Every bone of this model, in the skeleton's own parent-before-child order and indented by
  // depth: a flat alphabetical list hides which "Bone_17" is the left hand.
  function boneTree() {
    const bones = state.skeleton ? state.skeleton.bones : [];
    if (state.rowsFor === state.skeleton && state.rows) return state.rows;
    // The depth is walked here rather than trusted from the descriptor: rigs disagree about
    // `depth` (several report 0 for every bone), and a flat list is what makes a 300-bone rig
    // unusable in the first place.
    const depth = bones.map((_, index) => {
      let cursor = index;
      let steps = 0;
      while (steps < 64 && cursor >= 0 && cursor < bones.length && bones[cursor].parent >= 0) {
        cursor = bones[cursor].parent;
        steps += 1;
      }
      return steps;
    });
    state.rows = bones.map((bone, index) => ({name: bone.name, index, depth: depth[index]}));
    state.rowsFor = state.skeleton;
    return state.rows;
  }

  function closeBonePicker() {
    const panel = document.getElementById("assembly-picker");
    if (panel) panel.remove();
  }

  function openBonePicker(slot) {
    closeBonePicker();
    const host = document.getElementById("assembly-slots");
    if (!host || !state.skeleton) return;
    const panel = document.createElement("div");
    panel.className = "assembly-picker";
    panel.id = "assembly-picker";
    const head = document.createElement("div");
    head.className = "assembly-picker-head";
    const search = document.createElement("input");
    search.type = "search";
    search.className = "assembly-picker-search";
    search.placeholder = t("assembly.search");
    const pipette = document.createElement("button");
    pipette.type = "button";
    pipette.className = "assembly-pipette";
    pipette.title = t("assembly.pick");
    pipette.textContent = "◉";
    pipette.addEventListener("click", () => {
      closeBonePicker();
      beginPicking(slot);
    });
    const shut = document.createElement("button");
    shut.type = "button";
    shut.className = "assembly-picker-close";
    shut.textContent = "✕";
    shut.addEventListener("click", closeBonePicker);
    head.append(search, pipette, shut);
    const list = document.createElement("div");
    list.className = "assembly-picker-list";
    const rows = boneTree();
    const fill = () => {
      const needle = search.value.trim().toLowerCase();
      list.replaceChildren();
      let shown = 0;
      for (const row of rows) {
        if (needle && !row.name.toLowerCase().includes(needle)) continue;
        if (++shown > 400) break;
        const choice = document.createElement("button");
        choice.type = "button";
        choice.className = "assembly-picker-bone" +
          (project(slot) === row.name ? " current" : "");
        choice.style.paddingLeft = `${6 + row.depth * 10}px`;
        choice.textContent = row.name;
        choice.addEventListener("click", () => {
          state.armed = slot;
          assign(row.name);
          closeBonePicker();
        });
        list.appendChild(choice);
      }
      if (!shown) {
        const none = document.createElement("div");
        none.className = "assembly-match empty";
        none.textContent = t("assembly.noMatch");
        list.appendChild(none);
      }
    };
    search.addEventListener("input", fill);
    search.addEventListener("keydown", (event) => {
      if (event.key === "Escape") closeBonePicker();
    });
    fill();
    panel.append(head, list);
    host.appendChild(panel);
    // Without `preventScroll`, focusing the search box scrolls the list so the box is in
    // view — which drags the column back to the top the moment a click on the figure scrolled
    // it to a row further down.
    search.focus({preventScroll: true});
  }

  function flip() {
    if (!state.map) return;
    const swap = (group, slots) => {
      if (!group) return;
      for (const slot of slots) {
        if (!slot.startsWith("Left")) continue;
        const other = "Right" + slot.slice(4);
        const mine = group[slot];
        group[slot] = group[other];
        group[other] = mine;
      }
    };
    swap(state.map.body, BODY_SLOTS);
    swap(state.map.fingers, FINGER_SLOTS);
    state.dirty = true;
    refresh();
    scheduleSave();
  }

  function refresh() {
    if (!view) return;
    const live = nodes();
    if (!live.slots) return;
    const rowsHost = slotRows();
    rowsHost.replaceChildren();
    for (const slot of SLOT_ORDER) {
      const depth = slotDepth(slot);
      const row = document.createElement("div");
      row.className = "assembly-slot" + (depth ? " child" : "") +
        (state.armed === slot ? " armed" : "") +
        (state.picking === slot ? " picking" : "") +
        (state.dropSlot === slot ? " drop" : "");
      row.dataset.slot = slot;
      row.style.setProperty("--depth", String(depth));
      const label = document.createElement("span");
      label.className = "assembly-slot-name";
      label.textContent = slot;
      label.style.paddingLeft = `${4 + depth * 12}px`;
      const dot = document.createElement("span");
      const confidence = (state.map && state.map.confidence && state.map.confidence[slot]) || 0;
      dot.className = "assembly-slot-confidence";
      dot.style.opacity = String(0.15 + confidence * 0.85);
      dot.style.background = confidence >= 0.8 ? "#4caf7d"
        : confidence >= 0.5 ? "#d8a13a" : "#8a929c";
      dot.title = `${Math.round(confidence * 100)}%`;
      const bone = document.createElement("button");
      bone.type = "button";
      bone.className = "assembly-slot-bone" + (project(slot) ? "" : " empty");
      bone.textContent = project(slot) || "—";
      if (project(slot)) {
        // A filled slot opens the whole bone list of this model, ordered the way the skeleton
        // is: a mapping is a choice among the rig's own bones, not a name to type.
        bone.addEventListener("click", () => {
          state.armed = slot;
          openBonePicker(slot);
        });
      } else {
        bone.addEventListener("click", () => beginPicking(slot));
      }
      const pipette = document.createElement("button");
      pipette.type = "button";
      pipette.className = "assembly-pipette" + (state.picking === slot ? " on" : "");
      pipette.title = t("assembly.pick");
      pipette.setAttribute("aria-label", t("assembly.pick"));
      pipette.textContent = "◉";
      pipette.addEventListener("click", () => beginPicking(slot));
      row.append(label, bone, dot, pipette);
      // Only a filled slot can be emptied, so only a filled row carries the X. It is the
      // third gesture on the row and stops there: clearing must not also arm the picker.
      if (project(slot)) {
        const clear = document.createElement("button");
        clear.type = "button";
        clear.className = "assembly-slot-clear";
        clear.textContent = "✕";
        clear.title = t("assembly.clearSlot");
        clear.setAttribute("aria-label", t("assembly.clearSlot"));
        clear.addEventListener("click", (event) => {
          event.stopPropagation();
          clearSlot(slot);
        });
        row.append(clear);
      }
      row.addEventListener("pointerenter", () => {
        if (state.armed !== slot) {
          state.armed = slot;
          // Hovering a slot only moves the highlight: a full `refresh` rebuilds the skeleton
          // list (hundreds of buttons) and made the pointer stutter across the slot column.
          markArmed();
        }
        // A mapped row also lights the bone it holds, whole and in place: the mapping is
        // easier to judge against the rig than against a name.
        const mapped = project(slot);
        const index = mapped ? boneIndex(mapped) : -1;
        if (view.hover !== index) {
          view.hover = index;
          requestDraw();
        }
      });
      row.addEventListener("pointerleave", () => {
        if (view.hover < 0) return;
        view.hover = -1;
        requestDraw();
      });
      rowsHost.appendChild(row);
    }
    const uncertain = uncertainSlots();
    if (live.status)
      live.status.textContent = state.status ||
        (uncertain ? t("assembly.needsCheck", {count: uncertain}) : "");
    if (live.takeStatus)
      live.takeStatus.textContent = state.take
        ? t("assembly.takeReady", {frames: state.take.parsed.frames.length,
                                   bones: state.take.parsed.joints.length}) +
          (state.take.receipt && state.take.receipt.align_hands ? " · " + t("assembly.aligned")
                                                                : "") +
          // The map or the motion changed since this file was written: it is still on disk and
          // still draws, which is exactly why it has to say so.
          (state.take.receipt && state.take.receipt.stale ? " · " + t("assembly.takeStale") : "")
        : currentProject() ? t("assembly.takeMissing")
                           : t("assembly.takeNeedsProject");
    if (live.arm) live.arm.textContent = t("assembly.armed", {slot: state.armed});
    if (live.save) live.save.disabled = !state.dirty;
    if (live.presetSave) live.presetSave.disabled = !state.id || !state.map;
    if (live.presetAdd)
      live.presetAdd.disabled = !state.presets.some((card) => card.source_exists);
    if (live.presetDelete) live.presetDelete.disabled = !state.presets.length;
    if (live.removeCharacter) live.removeCharacter.disabled = !state.id;
    // The bone list is a menu a slot opens; nothing here lists the rig by default.
    if (live.matches) live.matches.replaceChildren();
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
    return `${RGB.Api.projectPath(project)}/characters/${encodeURIComponent(id)}/take`;
  }

  async function loadTake() {
    const project = currentProject();
    state.takeProject = project || null;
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
    if (view && view.takeFbx) {
      const written = Boolean(state.take && state.take.receipt && state.take.receipt.fbx);
      view.takeFbx.hidden = !written;
      if (written)
        view.takeFbx.href =
          `${RGB.Api.projectPath(project)}/characters/${encodeURIComponent(state.id)}/take.fbx`;
    }
  }

  // The dialog stays open across a project switch; the take is per project, so the
  // workspace tells the panel and it re-reads whichever take the new project holds.
  async function projectChanged() {
    if (!api || !state.id) return;
    if (state.takeProject === (currentProject() || null)) return;
    await loadTake();
    refresh();
  }

  // The retarget reads `map.json`, and the motion is only produced when the character is
  // played, so an edit is written down as it is made — quietly, because the status line
  // belongs to what the operator did, not to bookkeeping.
  let saveTimer = 0;
  function scheduleSave() {
    if (saveTimer) clearTimeout(saveTimer);
    saveTimer = setTimeout(() => { saveTimer = 0; save(true); }, 500);
  }

  // The take is not assembled here. Retargeting is what playing the character does: the
  // viewport asks for the motion when the character is put on screen, builds it if the rig, the
  // map or the solver changed since it was written, and plays it. Assembling is editing the
  // map; this panel only reads whatever take exists, for the pose preview and the download —
  // with one exception: the hand-alignment box is a retarget choice, so turning it re-asks for
  // the take at once, and what is drawn below answers rather than promises.
  async function rebuildTake() {
    const project = currentProject();
    if (!project || !state.id || !state.take) return;
    const receipt = state.take.receipt || {};
    try {
      await RGB.Api.post(takeUrl(project, state.id), {
        align_hands: state.alignHands,
        fbx: Boolean(receipt.fbx),
        root_motion: receipt.root_motion || "reference",
      });
    } catch (problem) {
      state.status = RGB.Api.localize(problem);
    }
    await loadTake();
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

  // Importing a name that is already in the library replaces it for every project,
  // so the first press only says so and arms the button; the second one confirms.
  // Both import entry points (a picked file, a preset card) share the state.
  let replaceArmed = false;
  function armReplace(button) {
    replaceArmed = true;
    if (button) {
      button.classList.add("armed");
      button.textContent = t("assembly.replaceConfirm");
    }
  }
  function disarmReplace() {
    replaceArmed = false;
    if (view && view.importButton) {
      view.importButton.classList.remove("armed");
      view.importButton.textContent = t("assembly.import");
    }
    if (view && view.presetAdd) {
      view.presetAdd.classList.remove("armed");
      view.presetAdd.textContent = t("presets.add");
    }
  }

  async function addFromPreset(id) {
    if (!id || !view || !view.presetAdd) return;
    state.status = t("presets.adding");
    refresh();
    try {
      const answer = await RGB.Api.post(base(),
                                        replaceArmed ? {preset: id, replace: true}
                                                     : {preset: id});
      disarmReplace();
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
      // The library already holds a character of that name: arming turns the next
      // click into the replacement that touches every project.
      if (problem && problem.status === 409 && !replaceArmed)
        armReplace(view.presetAdd);
      refresh();
    }
  }

  async function removeCharacter() {
    if (!state.id) return;
    const id = state.id;
    try {
      await RGB.Api.del(`${base()}/${encodeURIComponent(id)}`);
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
    if (!state.id) return;
    try {
      const saved = await RGB.Api.post("/api/presets", {from_character: state.id});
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
    try {
      const answer = await RGB.Api.get(base());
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
    state.skeleton = null;
    state.map = null;
    state.mesh = null;
    state.geometry = null;
    state.geometryFor = null;
    state.picking = null;
    state.dirty = false;
    state.status = "";
    try {
      const [skeleton, map] = await Promise.all([
        RGB.Api.get(`${base()}/${encodeURIComponent(id)}/skeleton`),
        RGB.Api.get(`${base()}/${encodeURIComponent(id)}/map`),
      ]);
      state.skeleton = skeleton;
      // Row → bone lookups by name: the list highlights the bone a mapped slot holds.
      state.boneIndex = new Map();
      for (const [index, bone] of (skeleton.bones || []).entries())
        state.boneIndex.set(bone.name, index);
      state.map = map;
      // Start on the first slot the inference could not fill, if there is one.
      const missing = GUIDE.find((slot) => !project(slot));
      state.armed = missing || GUIDE[0];
    } catch (problem) {
      state.status = RGB.Api.localize(problem);
    }
    // The character's own surface, for the silhouette behind the bones. Optional: an older
    // character folder has no descriptor buffers and the panel simply draws sticks.
    try {
      const [document_, buffer] = await Promise.all([
        RGB.Api.get(`${base()}/${encodeURIComponent(id)}/rig.json`),
        fetch(`${base()}/${encodeURIComponent(id)}/rig.bin`)
          .then((reply) => (reply.ok ? reply.arrayBuffer() : null)),
      ]);
      state.mesh = buildMesh(document_, buffer);
    } catch (problem) {
      state.mesh = null;
    }
    state.meshVersion += 1;
    state.meshLayer = null;
    state.meshLayerKey = "";
    await loadTake();
    refresh();
  }

  async function importCharacter() {
    const picked = view.file && view.file.files && view.file.files[0];
    if (!picked) return;
    // The page never learns where the file lands on the server: it names the file it picked
    // and says how big it is, and the server answers whether that same file is already there
    // and whether a character was already assembled from it. Only then does anything travel.
    state.status = t("assembly.checking", {name: picked.name});
    if (view.status) view.status.textContent = state.status;
    let found = null;
    try {
      found = await RGB.Api.get(
        `${base()}/lookup?name=${encodeURIComponent(picked.name)}&size=${picked.size}`);
    } catch (problem) {
      state.status = RGB.Api.localize(problem);
      refresh();
      return;
    }
    if (found && Array.isArray(found.characters) && found.characters.length) {
      const id = found.characters[0].id;
      state.status = t("assembly.alreadyImported", {id});
      disarmReplace();
      await adoptCharacter(id);
      return;
    }
    // The library already holds a character of that name: importing replaces it for
    // every project, so the first press only says so and arms the button.
    if (found && found.replaces && !replaceArmed) {
      state.status = t("assembly.replaceWarning", {id: found.replaces});
      if (view.status) view.status.textContent = state.status;
      armReplace(view.importButton);
      return;
    }
    if (!found || !found.uploaded) {
      state.status = t("assembly.uploading", {name: picked.name});
      if (view.status) view.status.textContent = state.status;
      try {
        await uploadCharacter(picked);
      } catch (problem) {
        state.status = problem.message || String(problem);
        refresh();
        return;
      }
    } else {
      state.status = t("assembly.alreadyUploaded", {name: picked.name});
      if (view.status) view.status.textContent = state.status;
    }
    state.status = t("assembly.importing");
    if (view.status) view.status.textContent = state.status;
    try {
      const answer = await RGB.Api.post(base(),
                                        replaceArmed ? {name: picked.name, replace: true}
                                                     : {name: picked.name});
      disarmReplace();
      state.status = t("assembly.imported", {bones: answer.bones});
      await adoptCharacter(answer.id);
    } catch (problem) {
      state.status = RGB.Api.localize(problem);
      if (problem && problem.status === 409 && !replaceArmed)
        armReplace(view.importButton);
      refresh();
    }
  }

  // Open a character the import flow settled on, and clear the picker: the file that was
  // chosen has been dealt with, one way or the other.
  async function adoptCharacter(id) {
    state.id = id;
    if (view.file) view.file.value = "";
    if (view.fileName) view.fileName.textContent = t("assembly.noFile");
    await loadList();
    await loadCharacter(id);
  }

  // Streams the chosen file to the library's upload folder. The answer names the file; the
  // path it was written to stays on the server.
  async function uploadCharacter(file) {
    const target = `${base()}?name=${encodeURIComponent(file.name)}`;
    const reply = await fetch(target, {method: "POST", body: file});
    if (!reply.ok) {
      const text = (await reply.text()).trim();
      let message = text;
      try {
        message = JSON.parse(text).error || text;
      } catch (problem) { /* a plain-text refusal is already the message */ }
      throw new Error(message || `upload failed (${reply.status})`);
    }
    const answer = await reply.json();
    if (!answer || !answer.name) throw new Error("the upload answered no name");
    return answer.name;
  }

  async function save(quiet) {
    if (!state.id || !state.map) return false;
    try {
      const answer = await RGB.Api.post(
        `${base()}/${encodeURIComponent(state.id)}/map`,
        {body: state.map.body, fingers: state.map.fingers});
      state.map = answer;
      state.dirty = false;
      if (!quiet) state.status = t("assembly.saved");
      refresh();
      return true;
    } catch (problem) {
      state.status = RGB.Api.localize(problem);
      refresh();
      return false;
    }
  }

  // -- the panel -------------------------------------------------------------
  function open() {
    // A library shared by every project opens with no project required; the take
    // row says when a project is needed to build one.
    disarmReplace();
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
          rebuildTake();
        });
        // The root's travel is a choice the operator can see: the reference scales the path
        // by the leg-length ratio, `exact` copies the source's, `in-place` freezes it.
        const rootSelect = document.createElement("select");
        rootSelect.id = "assembly-root-motion";
        rootSelect.className = "compact";
        rootSelect.title = t("assembly.rootMotionNote");
        for (const [value, key] of [["reference", "assembly.rootReference"],
                                    ["exact", "assembly.rootExact"],
                                    ["in-place", "assembly.rootInPlace"]]) {
          const option = document.createElement("option");
          option.value = value;
          option.textContent = t(key);
          rootSelect.appendChild(option);
        }
        rootSelect.value = state.rootMotion;
        rootSelect.addEventListener("change", () => {
          state.rootMotion = rootSelect.value;
        });
        const takeFbx = document.createElement("a");
        takeFbx.className = "button";
        takeFbx.id = "assembly-take-fbx";
        takeFbx.textContent = t("assembly.takeFbx");
        takeFbx.title = t("assembly.takeFbxNote");
        takeFbx.download = "take.fbx";
        takeFbx.hidden = true;
        // The character as a skinned glTF. It is written on demand — a rewrite of rig.bin — and
        // then handed to the browser as a download, the same way the FBX beside it is.
        const characterGlb = document.createElement("a");
        characterGlb.className = "button";
        characterGlb.id = "assembly-character-glb";
        characterGlb.textContent = t("assembly.characterGlb");
        characterGlb.title = t("assembly.characterGlbNote");
        characterGlb.download = "character.glb";
        characterGlb.href = "#";
        characterGlb.addEventListener("click", async (event) => {
          event.preventDefault();
          if (!state.id) return;
          const url = `${base()}/${encodeURIComponent(state.id)}/glb`;
          const file = `${base()}/${encodeURIComponent(state.id)}/character.glb`;
          try {
            await RGB.Api.post(url, {});
          } catch (problem) {
            RGB.Shell.setStatus("message.error", "bad",
                                {message: RGB.Api.localize(problem)});
            return;
          }
          if (RGB.Shell.state.selftest) {
            RGB.Shell.state.lastDownload = "character.glb";
            RGB.Shell.setStatus("message.exported", "ok", {name: "character.glb"});
            return;
          }
          const link = document.createElement("a");
          link.href = file;
          link.download = "character.glb";
          link.click();
        });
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
        takeRow.append(takeFbx, characterGlb, alignLabel, rootSelect, frame, takeStatus);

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
        // The view controls sit on the picture: what is drawn (rig at rest, the take's pose, or
        // the slots in A-pose) and where the camera stands.
        const tools = document.createElement("div");
        tools.className = "assembly-tools";
        const modeBar = document.createElement("div");
        modeBar.className = "assembly-modes";
        const modeButtons = {};
        for (const [mode, key] of [["rest", "assembly.displayRest"],
                                   ["take", "assembly.displayTake"]]) {
          const button = document.createElement("button");
          button.type = "button";
          button.className = "button" + (state.display === mode ? " on" : "");
          button.id = `assembly-display-${mode}`;
          button.textContent = t(key);
          button.addEventListener("click", () => setDisplay(mode));
          modeButtons[mode] = button;
          modeBar.append(button);
        }
        const targetButton = document.createElement("button");
        targetButton.type = "button";
        targetButton.className = "button" + (state.targets ? " on" : "");
        targetButton.id = "assembly-targets";
        targetButton.textContent = t("assembly.targets");
        targetButton.title = t("assembly.targetsNote");
        targetButton.addEventListener("click", toggleTargets);
        const resetButton = document.createElement("button");
        resetButton.type = "button";
        resetButton.className = "button";
        resetButton.id = "assembly-reset";
        resetButton.textContent = t("assembly.resetView");
        resetButton.title = t("assembly.resetViewNote");
        resetButton.addEventListener("click", resetView);
        tools.append(modeBar, targetButton, resetButton);
        // The name plate a carried bone follows the pointer with. It must not eat the pointer:
        // the drop target is found with `elementFromPoint` underneath it.
        const dragLabel = document.createElement("div");
        dragLabel.className = "assembly-drag-label";
        dragLabel.id = "assembly-drag-label";
        dragLabel.hidden = true;
        left.append(canvas, arm, tools, dragLabel);

        const right = document.createElement("div");
        right.className = "assembly-side";
        // No rig list up here: a slot opens the bone menu, and the menu carries its own search.
        // A permanently visible list of three hundred names is what made the panel unreadable.
        const slots = document.createElement("div");
        slots.className = "assembly-slots";
        slots.id = "assembly-slots";
        const rows = document.createElement("div");
        rows.className = "assembly-rows";
        rows.id = "assembly-rows";
        slots.append(rows);
        const status = document.createElement("div");
        status.className = "assembly-status";
        status.id = "assembly-status";
        right.append(slots, status);
        // The targets in their own shape, above the list: the same 22 slots, laid out as a
        // body, so a bone can be matched by where it sits rather than by its name. It sits
        // beside the rig — the imported character's own bones are never replaced by it.
        const target = document.createElement("canvas");
        target.className = "assembly-target";
        target.id = "assembly-target";
        // The page switch sits on the figure's bottom-right corner: body, or the palm of one
        // hand — and, on the palm, which hand. A finger has no place on the mannequin, so the
        // fifteen slots a hand carries are only reachable from here.
        const targetWrap = document.createElement("div");
        targetWrap.className = "assembly-target-wrap";
        targetWrap.id = "assembly-target-wrap";
        targetWrap.hidden = !state.targets;
        const targetTools = document.createElement("div");
        targetTools.className = "assembly-target-tools";
        const targetModes = {};
        for (const [mode, key] of [["body", "assembly.targetBody"],
                                   ["palm", "assembly.targetPalm"]]) {
          const button = document.createElement("button");
          button.type = "button";
          button.className = "button" + (state.targetMode === mode ? " on" : "");
          button.id = `assembly-target-${mode}`;
          button.textContent = t(key);
          button.addEventListener("click", () => setTargetMode(mode));
          targetModes[mode] = button;
          targetTools.append(button);
        }
        const handGroup = document.createElement("div");
        handGroup.className = "assembly-hand-group";
        handGroup.id = "assembly-hand-group";
        handGroup.hidden = state.targetMode !== "palm";
        const handButtons = {};
        for (const [side, key] of [["Left", "assembly.handLeft"],
                                   ["Right", "assembly.handRight"]]) {
          const button = document.createElement("button");
          button.type = "button";
          button.className = "button" + (state.targetHand === side ? " on" : "");
          button.id = `assembly-hand-${side.toLowerCase()}`;
          button.textContent = t(key);
          button.addEventListener("click", () => setTargetHand(side));
          handButtons[side] = button;
          handGroup.append(button);
        }
        targetTools.append(handGroup);
        targetWrap.append(target, targetTools);
        right.insertBefore(targetWrap, slots);
        middle.append(left, right);

        const bottom = document.createElement("div");
        bottom.className = "assembly-import";
        // Pick a file, then press import: the chosen name is all the page knows about it, and
        // pressing import is what asks the server whether that file is already there.
        const file = document.createElement("input");
        file.type = "file";
        file.className = "assembly-file";
        file.id = "assembly-file";
        file.accept = ".fbx,.pmx,.vrm,.glb,.gltf,.blend,.zip";
        const fileName = document.createElement("span");
        fileName.className = "assembly-file-name";
        fileName.id = "assembly-file-name";
        fileName.textContent = t("assembly.noFile");
        const importButton = document.createElement("button");
        importButton.type = "button";
        importButton.className = "button";
        importButton.id = "assembly-import";
        importButton.textContent = t("assembly.import");
        importButton.addEventListener("click", importCharacter);
        file.addEventListener("change", () => {
          const picked = file.files && file.files[0];
          fileName.textContent = picked ? picked.name : t("assembly.noFile");
          disarmReplace();
        });
        bottom.append(file, fileName, importButton);

        // The import runs a Blender script on the server, so a deployment without Blender can
        // only refuse. Saying that before the file picker is opened is cheaper than a failed
        // upload, and the reason lives in `/api/health` since the server started reporting it.
        RGB.Api.get("/api/health").then((health) => {
          const blender = health && health.tools && health.tools.blender;
          if (!blender || blender.ready) return;
          status.textContent = t("assembly.needBlender");
          importButton.disabled = true;
          file.disabled = true;
        }).catch(() => { /* an older server answers nothing here; the import reports it */ });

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

        Object.assign(view, {canvas, arm, slots, status, choose, save: saveButton,
                             file, fileName, importButton, align: alignBox, frame,
                             takeStatus, takeFbx, presets: presetChoose, presetAdd,
                             presetSave,
                             presetImage, presetDelete, removeButton,
                             modes: modeButtons, dragLabel, target, targetButton,
                             targetWrap, targetModes, handGroup, handButtons,
                             targetScreen: null,
                             hover: -1, screen: null});

        // Left drag turns the view (yaw across, pitch up and down); shift-drag or the middle
        // button pans it; a drag that starts on a bone carries that bone to a slot row.
        let downAt = null;
        let turning = false;
        let grabbed = -1;
        canvas.addEventListener("pointerdown", (event) => {
          downAt = {x: event.clientX, y: event.clientY, yaw: state.yaw, pitch: state.pitch,
                    panX: state.panX, panY: state.panY,
                    pan: event.button === 1 || event.shiftKey};
          turning = false;
          state.turning = false;
          grabbed = downAt.pan ? -1 : nearest(event.clientX, event.clientY);
          canvas.setPointerCapture(event.pointerId);
          if (downAt.pan) event.preventDefault();
        });
        // The gesture is followed on the window, not the canvas: a drag that leaves the canvas
        // never comes back to it (pointer capture is not guaranteed across browsers, and a
        // release over the slot column has to end the drag where it lands).
        window.addEventListener("pointermove", (event) => {
          if (downAt) {
            const dx = event.clientX - downAt.x;
            const dy = event.clientY - downAt.y;
            if (Math.hypot(dx, dy) > 3) {
              if (downAt.pan) {
                // The surface layer only reaches MESH_PAD beyond the canvas: panning further
                // would slide it away from its own raster.
                const limit = MESH_PAD * 0.8;
                state.panX = Math.max(-limit, Math.min(limit, downAt.panX + dx));
                state.panY = Math.max(-limit, Math.min(limit, downAt.panY + dy));
                requestDraw();
                return;
              }
              if (grabbed >= 0) {
                // A drag that started on a bone carries that bone: turning the view from it
                // would make the drop target move under the pointer. The name plate and the
                // highlighted row are what tell the operator the drop will land.
                const name = state.skeleton.bones[grabbed].name;
                state.status = t("assembly.dragging", {bone: name});
                if (view.status) view.status.textContent = state.status;
                showDragLabel(event.clientX, event.clientY, name);
                const target = targetSlotAt(event.clientX, event.clientY);
                markDrop(target ? target.slot : slotUnder(event.clientX, event.clientY));
                return;
              }
              turning = true;
              // The surface is left out of the frames drawn while the view is turning: its
              // thirty-one thousand triangles come back on release.
              state.turning = true;
              // Negated: dragging right turns the model right, which is what the hand
              // expects; adding it turned the model against the pointer.
              state.yaw = downAt.yaw - dx * 0.01;
              state.pitch = Math.max(-1.35, Math.min(1.35, downAt.pitch + dy * 0.01));
              requestDraw();
            }
          }
        });
        canvas.addEventListener("pointermove", (event) => {
          if (downAt) return;
          const hover = nearest(event.clientX, event.clientY);
          if (hover !== view.hover) {
            view.hover = hover;
            requestDraw();
          }
        });
        window.addEventListener("pointerup", (event) => {
          const wasTurning = turning;
          const wasPanning = Boolean(downAt && downAt.pan);
          const grabbedBone = grabbed;
          downAt = null;
          turning = false;
          grabbed = -1;
          state.turning = false;
          hideDragLabel();
          requestDraw();
          if (wasTurning || wasPanning) return;
          const index = nearest(event.clientX, event.clientY);
          // An armed pipette owns the canvas: every click lands on the bone under it. This has
          // to come before the grab below — every press over the figure starts on *some* bone,
          // and the grab would otherwise swallow the pick.
          if (state.picking) {
            if (index >= 0 && state.skeleton) {
              state.armed = state.picking;
              assign(state.skeleton.bones[index].name);
            }
            return;
          }
          if (grabbedBone >= 0) {
            // One gesture, one meaning: the bone that was picked up lands on the slot it is
            // dropped on, and nowhere else — a row in the list or a joint of the A-pose figure.
            const target = targetSlotAt(event.clientX, event.clientY);
            const slot = target ? target.slot : slotUnder(event.clientX, event.clientY);
            if (slot && state.skeleton) {
              state.armed = slot;
              assign(state.skeleton.bones[grabbedBone].name);
              return;
            }
            state.status = "";
            if (view.status) view.status.textContent = "";
          }
        });
        window.addEventListener("pointercancel", () => {
          if (!downAt) return;
          downAt = null;
          turning = false;
          grabbed = -1;
          state.turning = false;
          state.status = "";
          hideDragLabel();
          requestDraw();
        });
        canvas.addEventListener("contextmenu", (event) => {
          // A right click leaves picking mode without touching the mapping.
          if (!state.picking) return;
          event.preventDefault();
          state.picking = null;
          state.status = "";
          refresh();
        });
        canvas.addEventListener("pointerleave", () => {
          if (view.hover >= 0) {
            view.hover = -1;
            requestDraw();
          }
        });
        canvas.addEventListener("wheel", (event) => {
          event.preventDefault();
          state.zoom = Math.min(4, Math.max(0.4, state.zoom * (event.deltaY < 0 ? 1.1 : 0.9)));
          requestDraw();
        }, {passive: false});

        // The target figure: hovering names the joint, clicking opens that slot's bone menu.
        // Carrying a bone onto it is handled by the window handlers above.
        target.addEventListener("pointermove", (event) => {
          const found = targetSlotAt(event.clientX, event.clientY);
          const hover = found ? found.index : -1;
          if (hover !== state.targetHover) {
            state.targetHover = hover;
            // The joint and the row are one choice seen twice: the pointer moves the armed
            // highlight here as it does over the list. The row may be scrolled away, but the
            // plate under the figure names the slot either way.
            if (found && state.armed !== found.slot) {
              state.armed = found.slot;
              markArmed();
            } else {
              drawTargets();
            }
          }
          // And the bone this slot holds lights in the rig, the same way a hovered row lights
          // it: the pairing is judged by seeing both bones at once.
          const mapped = found ? project(found.slot) : null;
          const index = mapped ? boneIndex(mapped) : -1;
          if (view.hover !== index) {
            view.hover = index;
            requestDraw();
          }
        });
        target.addEventListener("pointerleave", () => {
          if (state.targetHover < 0 && view.hover < 0) return;
          state.targetHover = -1;
          drawTargets();
          if (view.hover >= 0) {
            view.hover = -1;
            requestDraw();
          }
        });
        target.addEventListener("click", (event) => {
          const found = targetSlotAt(event.clientX, event.clientY);
          if (!found) return;
          state.armed = found.slot;
          markArmed();
          revealSlot(found.slot);
          openBonePicker(found.slot);
        });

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

  // `nearest` and `screen` are exposed for the harness: a drag can only start on a bone, and a
  // browser test has no other way to find where one is on screen.
  return {open, refresh, projectChanged, state: state_, nearest,
          screen: () => (view && view.screen) || null,
          targets: () => (view && view.targetScreen) || null};
})();
