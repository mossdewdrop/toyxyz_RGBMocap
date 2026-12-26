// WebGL stage for the exported motion.
//
// Mirrors the original desktop viewport: a world grid and reference axes, the
// correction floor, the actor's recent path, the soft ground shadows, the foot
// and hand contact discs, the facing arrow, the skinned mesh, an octahedral bone
// overlay, and a 2D HUD with a clickable axis gizmo and name badges.
//
// The workspace and the standalone preview page share it, so it owns no DOM
// beyond its canvas plus the optional label canvas, and never fetches anything.
window.RGB = window.RGB || {};

RGB.StageRenderer = function (canvas, options) {
  "use strict";
  const settings = options || {};
  const view = window.BvhView;
  // The drawing buffer has to survive the frame: the preview export copies this
  // canvas into a 2D one after `draw` returns, and without this the copy is empty.
  const gl = canvas.getContext("webgl", {
    antialias: true, preserveDrawingBuffer: true, alpha: false,
  });
  // HUD text, name badges and the axis gizmo need a 2D layer: WebGL cannot draw
  // text without a texture atlas and the original paints this on top anyway.
  const labels = settings.labels || null;

  const FOV = (40 * Math.PI) / 180;
  const NEAR = 0.03;
  const FAR = 2000;
  const GRID_HALF = 10;
  const GRID_STEP = 0.25;
  const GRID_MAJOR = 4;
  const PATH_FRAMES = 90;

  const COLOURS = {
    background: [0x38 / 255, 0x38 / 255, 0x38 / 255],
    gridMinor: [0x45 / 255, 0x45 / 255, 0x45 / 255],
    gridMajor: [0x51 / 255, 0x51 / 255, 0x51 / 255],
    axisZ: [0x99 / 255, 0x51 / 255, 0x5b / 255],
    axisX: [0x4c / 255, 0x75 / 255, 0x9c / 255],
    path: [0x92 / 255, 0xa4 / 255, 0xb8 / 255],
    foot: [[0x56 / 255, 0xb6 / 255, 0xa7 / 255], [0xc7 / 255, 0x8f / 255, 0x5f / 255]],
    hand: [[0x79 / 255, 0xa9 / 255, 0xdb / 255], [0xbf / 255, 0x8d / 255, 0xcf / 255]],
    arrow: [0x66 / 255, 0xba / 255, 1.0],
    boneFill: [0.40, 0.64, 0.70],
    boneEdge: [0.36, 0.88, 1.00],
    // The imported character's own skeleton and surface, so they read apart from the motion's.
    characterBone: [0.94, 0.71, 0.42],
    characterBody: [0.76, 0.72, 0.68],
    floor: [0xe8 / 255, 0xb6 / 255, 0x6b / 255],
    camera: [0x8f / 255, 0xa6 / 255, 0xc4 / 255],
    floorLine: [0x9c / 255, 0x80 / 255, 0x58 / 255],
    hud: "#dedede",
    hudDim: "#bebebe",
    hudFaint: "#999999",
    hudLegend: "#a8a8a8",
    badge: "rgba(24,27,31,0.84)",
    badgeEdge: "rgba(255,255,255,0.25)",
    badgeText: "#f4f4f4",
    warn: "#e0b06c",
  };

  // --- shaders ---------------------------------------------------------------
  const FLAT_VERTEX = `
    attribute vec3 aPosition;
    attribute vec3 aColor;
    attribute float aAlpha;
    uniform mat4 uMvp;
    varying vec3 vColor;
    varying float vAlpha;
    void main() {
      gl_Position = uMvp * vec4(aPosition, 1.0);
      vColor = aColor;
      vAlpha = aAlpha;
    }`;
  const FLAT_FRAGMENT = `
    precision mediump float;
    varying vec3 vColor;
    varying float vAlpha;
    void main() { gl_FragColor = vec4(vColor, vAlpha); }`;

  const LIT_VERTEX = `
    attribute vec3 aPosition;
    attribute vec3 aNormal;
    uniform mat4 uMvp;
    varying vec3 vNormal;
    void main() {
      gl_Position = uMvp * vec4(aPosition, 1.0);
      vNormal = aNormal;
    }`;
  // Two lights, exactly like the original: a key light from the front left and a
  // fill light from behind right, with a generous ambient so nothing goes black.
  const LIT_FRAGMENT = `
    precision mediump float;
    varying vec3 vNormal;
    uniform vec3 uColor;
    void main() {
      vec3 n = normalize(vNormal);
      float key = max(0.0, dot(n, normalize(vec3(-0.4, 0.8, -0.6))));
      float fill = max(0.0, dot(n, normalize(vec3(0.6, 0.3, 0.7))));
      gl_FragColor = vec4(uColor * (0.40 + 0.55 * key + 0.20 * fill), 1.0);
    }`;

  // The lit pass again, textured: the character's baked surface carries a uv layer and a
  // material per triangle, so what is drawn can be the model's own skin instead of a tint.
  const TEXTURED_VERTEX = `
    attribute vec3 aPosition;
    attribute vec3 aNormal;
    attribute vec2 aUv;
    uniform mat4 uMvp;
    varying vec3 vNormal;
    varying vec2 vUv;
    void main() {
      gl_Position = uMvp * vec4(aPosition, 1.0);
      vNormal = aNormal;
      vUv = aUv;
    }`;
  const TEXTURED_FRAGMENT = `
    precision mediump float;
    varying vec3 vNormal;
    varying vec2 vUv;
    uniform sampler2D uTexture;
    uniform vec3 uTint;
    void main() {
      vec3 n = normalize(vNormal);
      float key = max(0.0, dot(n, normalize(vec3(-0.4, 0.8, -0.6))));
      float fill = max(0.0, dot(n, normalize(vec3(0.6, 0.3, 0.7))));
      // ImageBitmap uploads ignore UNPACK_FLIP_Y_WEBGL, so the rig's bottom-origin uvs sample
    // the image top-down unless the flip happens here.
    vec4 tex = texture2D(uTexture, vec2(vUv.x, 1.0 - vUv.y));
      vec3 shaded = tex.rgb * uTint * (0.55 + 0.50 * key + 0.20 * fill);
      gl_FragColor = vec4(shaded, 1.0);
    }`;

  const SHADOW_VERTEX = `
    attribute vec3 aPosition;
    attribute vec2 aUv;
    uniform mat4 uMvp;
    varying vec2 vUv;
    void main() {
      gl_Position = uMvp * vec4(aPosition, 1.0);
      vUv = aUv;
    }`;
  const SHADOW_FRAGMENT = `
    precision mediump float;
    varying vec2 vUv;
    uniform sampler2D uTexture;
    void main() { gl_FragColor = vec4(0.0, 0.0, 0.0, 0.373 * texture2D(uTexture, vUv).a); }`;

  function compile(type, source) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS))
      throw new Error(gl.getShaderInfoLog(shader) || "shader error");
    return shader;
  }

  function link(vertexSource, fragmentSource, attributes, uniforms) {
    const program = gl.createProgram();
    gl.attachShader(program, compile(gl.VERTEX_SHADER, vertexSource));
    gl.attachShader(program, compile(gl.FRAGMENT_SHADER, fragmentSource));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS))
      throw new Error(gl.getProgramInfoLog(program) || "link error");
    const at = {};
    for (const name of attributes) at[name] = gl.getAttribLocation(program, name);
    const un = {};
    for (const name of uniforms) un[name] = gl.getUniformLocation(program, name);
    return { program, at, un };
  }

  let flat = null;
  let lit = null;
  let shadow = null;
  let textured = null;
  if (gl) {
    flat = link(FLAT_VERTEX, FLAT_FRAGMENT, ["aPosition", "aColor", "aAlpha"], ["uMvp"]);
    lit = link(LIT_VERTEX, LIT_FRAGMENT, ["aPosition", "aNormal"], ["uMvp", "uColor"]);
    shadow = link(SHADOW_VERTEX, SHADOW_FRAGMENT, ["aPosition", "aUv"], ["uMvp"]);
    textured = link(TEXTURED_VERTEX, TEXTURED_FRAGMENT, ["aPosition", "aNormal", "aUv"],
                    ["uMvp", "uTint"]);
    // `uTexture` is sampler 0; the fragments above reference it once.
    gl.useProgram(shadow.program);
    gl.uniform1i(gl.getUniformLocation(shadow.program, "uTexture"), 0);
    gl.useProgram(textured.program);
    gl.uniform1i(gl.getUniformLocation(textured.program, "uTexture"), 0);
  }

  const flatBuffer = gl ? gl.createBuffer() : null;
  const litBuffer = gl ? gl.createBuffer() : null;
  const normalBuffer = gl ? gl.createBuffer() : null;
  const shadowBuffer = gl ? gl.createBuffer() : null;
  const texturedBuffer = gl ? gl.createBuffer() : null;
  // What a material without an image draws with: opaque white, so the tint carries it.
  const whiteTexture = gl ? makeSolidTexture([255, 255, 255, 255]) : null;

  function makeSolidTexture(rgba) {
    const texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE,
                  new Uint8Array(rgba));
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.bindTexture(gl.TEXTURE_2D, null);
    return texture;
  }

  // A decoded image the page handed over, as a texture. The page owns the decoding (it has
  // `createImageBitmap`); the renderer owns the GL object. ImageBitmap uploads ignore
  // UNPACK_FLIP_Y_WEBGL, so the textured pass flips v in its shader instead.
  function uploadTexture(bitmap) {
    const texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, bitmap);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.bindTexture(gl.TEXTURE_2D, null);
    return texture;
  }
  const shadowTexture = gl ? makeShadowTexture() : null;

  function makeShadowTexture() {
    const size = 64;
    const data = new Uint8Array(size * size * 4);
    const centre = (size - 1) / 2;
    for (let y = 0; y < size; y += 1) {
      for (let x = 0; x < size; x += 1) {
        const dx = (x - centre) / centre;
        const dy = (y - centre) / centre;
        const radius = Math.sqrt(dx * dx + dy * dy);
        const alpha = Math.max(0, 1 - radius);
        const at = (y * size + x) * 4;
        data[at] = 255;
        data[at + 1] = 255;
        data[at + 2] = 255;
        data[at + 3] = Math.round(255 * alpha);
      }
    }
    const texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, size, size, 0, gl.RGBA, gl.UNSIGNED_BYTE, data);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return texture;
  }

  const state = {
    parsed: null,
    frame: 0,
    surface: null,
    surfaceOn: true,
    bodyColor: [0xb5 / 255, 0xb5 / 255, 0xb5 / 255],
    actorName: "",
    contacts: null,
    floor: null,          // correction floor height; the grid stays at zero
    locked: false,
    view: "perspective",
    autoFit: true,
    overlays: {grid: true, bones: true, correctionFloor: false, motionPath: true,
               locks: true, names: true, camera: false, followActor: true, face: false,
               gnmHead: false, gnmPoints: false},
    // The face stage's tracked mesh, laid over the head when `overlays.face` is on.
    faceTrack: null,
    faceScreen: null,
    // GNM head preview: mesh topology from the server, posed vertices per frame, and the
    // projected sample points for the 2-D overlay layer.
    gnmMesh: null,
    gnmFrames: new Map(),
    gnmScreen: null,
    gnmLitCache: null,
    gnmHeadOffset: 1.0,
    gnmHeadScale: 1.0,
    center: [0, 0.9, 0],
    span: 2.2,
    bodyHeight: 1.7,
    pan: [0, 0, 0],
    orbit: {yaw: -2.76, pitch: 0.2, distance: 3.2},
    others: [],
    // A character imported into this project, posed by its retargeted take: `{name, parsed}`.
    // Drawn beside the motion rather than instead of it — the point of looking at it is to see
    // what the retarget did to the rig the motion was mapped onto.
    character: null,
    // A rig carries most of its bones as helpers; with this on, the character's overlay keeps
    // only the bones a slot was mapped to.
    hideUnmapped: false,
    // Off draws the character's baked surface as a plain tint, even when its textures are in.
    characterTextured: true,
    actorBadges: [],
    cameras: null,
    cameraFrustums: 0,
    emptyHint: true,
    gizmo: [],
    warnings: "",
  };

  // --- small maths -----------------------------------------------------------
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  const scale = (a, k) => [a[0] * k, a[1] * k, a[2] * k];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
  const lengthOf = (a) => Math.hypot(a[0], a[1], a[2]);
  function normalize(a) {
    const length = lengthOf(a) || 1;
    return [a[0] / length, a[1] / length, a[2] / length];
  }
  const clamp = (value, low, high) => Math.min(high, Math.max(low, value));

  function perspective(fov, aspect, near, far) {
    const f = 1 / Math.tan(fov / 2);
    const m = new Array(16).fill(0);
    m[0] = f / aspect;
    m[5] = f;
    m[10] = (far + near) / (near - far);
    m[11] = (2 * far * near) / (near - far);
    m[14] = -1;
    return m;
  }

  // --- camera (the original's orbit: yaw/pitch around a followed target) ------
  function bodyCentre() {
    return [state.center[0], (state.floor === null ? 0 : state.floor) + state.bodyHeight * 0.5,
            state.center[2]];
  }

  function targetPoint() {
    const target = bodyCentre();
    if (state.overlays.followActor && state.parsed && state.parsed.frames.length) {
      const world = view.poseAt(state.parsed, Math.min(state.frame, state.parsed.frames.length - 1));
      const root = view.position(world[0]);
      target[0] = root[0];
      target[2] = root[2];
    }
    return add(target, state.pan);
  }

  // One camera per draw: every thick segment asks for it, and rebuilding it per
  // segment would run the whole BVH pose again hundreds of times.
  let drawCamera = null;

  // Camera Preview: look through the sampled camera nearest this frame. The
  // track is world-to-camera (OpenCV axes), so the eye is -R^T t and the axes are
  // the rows of R; the field of view comes from the intrinsics.
  function cameraOverride() {
    if (state.view !== "camera") return null;
    const doc = state.cameras;
    if (!doc || !Array.isArray(doc.track) || !doc.track.length) return null;
    const samples = Array.isArray(doc.samples) ? doc.samples : [];
    let index = 0;
    if (samples.length) {
      let best = Infinity;
      for (let at = 0; at < Math.min(samples.length, doc.track.length); at += 1) {
        const distance = Math.abs(Number(samples[at]) - state.frame);
        if (distance < best) {
          best = distance;
          index = at;
        }
      }
    } else {
      // An older track names no sample frames: spread them over the motion, which
      // keeps a 12-view track useful on a long clip.
      const total = Math.max(1, (state.parsed && state.parsed.frames.length) ||
                                   doc.track.length);
      index = Math.max(0, Math.min(doc.track.length - 1,
                                   Math.round((state.frame / Math.max(1, total - 1)) *
                                              (doc.track.length - 1))));
    }
    const matrix = doc.track[Math.min(index, doc.track.length - 1)];
    if (!Array.isArray(matrix) || matrix.length < 12) return null;
    const right = [matrix[0], matrix[1], matrix[2]];
    const down = [matrix[4], matrix[5], matrix[6]];
    const forward = [matrix[8], matrix[9], matrix[10]];
    const eye = [
      -(matrix[0] * matrix[3] + matrix[4] * matrix[7] + matrix[8] * matrix[11]),
      -(matrix[1] * matrix[3] + matrix[5] * matrix[7] + matrix[9] * matrix[11]),
      -(matrix[2] * matrix[3] + matrix[6] * matrix[7] + matrix[10] * matrix[11]),
    ];
    const up = scale(down, -1);
    const fov = overrideFov(doc, index);
    return { eye, target: add(eye, forward), basis: [right, up, forward], fov };
  }

  // A 35 mm-ish default stands in when a project carries no intrinsics.
  function overrideFov(doc, view) {
    const perView = Array.isArray(doc.intrinsics) ? doc.intrinsics[view] : null;
    const intrinsic = Array.isArray(perView) ? perView
      : (Array.isArray(doc.intrinsic) ? doc.intrinsic : null);
    const fy = intrinsic && intrinsic[4] > 1 ? intrinsic[4] : 0;
    const cy = intrinsic && intrinsic[5] > 1 ? intrinsic[5] : 0;
    if (!(fy > 1) || !(cy > 1)) return (52 * Math.PI) / 180;
    return Math.max((20 * Math.PI) / 180,
                    Math.min((100 * Math.PI) / 180, 2 * Math.atan(cy / fy)));
  }

  function currentFov() {
    const override = cameraOverride();
    return override ? override.fov : FOV;
  }

  function camera() {
    if (drawCamera) return drawCamera;
    const override = cameraOverride();
    if (override) {
      drawCamera = override;
      return drawCamera;
    }
    const target = targetPoint();
    const orbit = state.orbit;
    const offset = scale([
      Math.sin(orbit.yaw) * Math.cos(orbit.pitch),
      Math.sin(orbit.pitch),
      Math.cos(orbit.yaw) * Math.cos(orbit.pitch),
    ], orbit.distance);
    const eye = add(target, offset);
    const forward = normalize(scale(offset, -1));
    const right = normalize(cross(forward, [0, 1, 0]));
    const up = cross(right, forward);
    drawCamera = { eye, target, basis: [right, up, forward] };
    return drawCamera;
  }

  function viewMatrix(eye, basis) {
    const [right, up, forward] = basis;
    return [
      right[0], right[1], right[2], -dot(right, eye),
      up[0], up[1], up[2], -dot(up, eye),
      -forward[0], -forward[1], -forward[2], dot(forward, eye),
      0, 0, 0, 1,
    ];
  }

  function multiply4(a, b) {
    const out = new Array(16).fill(0);
    for (let row = 0; row < 4; row += 1) {
      for (let column = 0; column < 4; column += 1) {
        let total = 0;
        for (let k = 0; k < 4; k += 1) total += a[row * 4 + k] * b[k * 4 + column];
        out[row * 4 + column] = total;
      }
    }
    return out;
  }

  function cameraMatrix(width, height) {
    const { eye, basis } = camera();
    const projection = perspective(currentFov(), width / Math.max(1, height), NEAR, FAR);
    return view.columnMajor(multiply4(projection, viewMatrix(eye, basis)));
  }

  // Screen projection for the 2D layer; identical to the GL camera above.
  function project(points) {
    const { eye, basis } = camera();
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    const focal = height * 0.5 / Math.tan(currentFov() / 2);
    return points.map((point) => {
      const relative = sub(point, eye);
      const depth = Math.max(dot(relative, basis[2]), NEAR);
      return [
        width / 2 + (dot(relative, basis[0]) * focal) / depth,
        height / 2 - (dot(relative, basis[1]) * focal) / depth,
        dot(relative, basis[2]),
      ];
    });
  }

  function focalLength() {
    return canvas.clientHeight * 0.5 / Math.tan(FOV / 2);
  }

  // World width of one screen pixel at the given camera depth.
  function worldPerPixel(depth, pixels) {
    return (pixels * 2 * Math.tan(currentFov() / 2) * Math.max(depth, NEAR)) /
           Math.max(1, canvas.clientHeight);
  }

  // --- frame measurements ----------------------------------------------------
  function measure() {
    const parsed = state.parsed;
    if (!parsed || !parsed.frames.length) return;
    const first = view.poseAt(parsed, 0);
    let height = 0;
    for (const matrix of first) height = Math.max(height, view.position(matrix)[1]);
    state.bodyHeight = Math.max(0.6, height + 0.16);
    let lowX = Infinity, highX = -Infinity, lowZ = Infinity, highZ = -Infinity;
    for (let frame = 0; frame < parsed.frames.length; frame += 1) {
      const root = view.position(view.poseAt(parsed, frame)[0]);
      lowX = Math.min(lowX, root[0]);
      highX = Math.max(highX, root[0]);
      lowZ = Math.min(lowZ, root[2]);
      highZ = Math.max(highZ, root[2]);
    }
    state.center = [(lowX + highX) / 2, 0, (lowZ + highZ) / 2];
    state.span = Math.max(1.0, highX - lowX, highZ - lowZ);
  }

  function fitView() {
    state.pan = [0, 0, 0];
    const span = Math.max(state.bodyHeight, state.overlays.followActor ? 0 : state.span);
    const aspect = Math.max(0.4, canvas.clientWidth / Math.max(1, canvas.clientHeight));
    state.orbit.distance = Math.max(1.0, (span * 0.6) / Math.tan(FOV / 2) / Math.min(1, aspect));
    state.autoFit = true;
  }

  // --- geometry builders -----------------------------------------------------
  const flatSink = { positions: [], colours: [], alphas: [] };
  const litSink = { positions: [], normals: [] };
  const shadowSink = { positions: [], uvs: [] };

  function resetSinks() {
    flatSink.positions.length = 0;
    flatSink.colours.length = 0;
    flatSink.alphas.length = 0;
    litSink.positions.length = 0;
    litSink.normals.length = 0;
    shadowSink.positions.length = 0;
    shadowSink.uvs.length = 0;
  }

  function pushVertex(sink, point, colour, alpha) {
    sink.positions.push(point[0], point[1], point[2]);
    if (sink === flatSink) {
      sink.colours.push(colour[0], colour[1], colour[2]);
      sink.alphas.push(alpha);
    }
  }

  function pushTriangle(a, b, c, colour, alpha) {
    pushVertex(flatSink, a, colour, alpha);
    pushVertex(flatSink, b, colour, alpha);
    pushVertex(flatSink, c, colour, alpha);
  }

  // A world-space quad for a segment, so line weights survive without relying on
  // gl.lineWidth, which most drivers clamp to one pixel.
  function pushThickSegment(a, b, pixels, colour, alpha) {
    const { eye, basis } = camera();
    const mid = scale(add(a, b), 0.5);
    const depth = Math.max(dot(sub(mid, eye), basis[2]), NEAR);
    const radius = worldPerPixel(depth, pixels) * 0.5;
    const direction = sub(b, a);
    const facing = sub(mid, eye);
    let side = normalize(cross(direction, facing));
    if (!Number.isFinite(side[0]) || lengthOf(side) < 1e-6)
      side = basis[0];
    const offset = scale(side, radius);
    const a0 = sub(a, offset), a1 = add(a, offset);
    const b0 = sub(b, offset), b1 = add(b, offset);
    pushTriangle(a0, a1, b1, colour, alpha);
    pushTriangle(a0, b1, b0, colour, alpha);
  }

  function pushPolyline(points, pixels, colour, alpha, closed) {
    for (let index = 0; index + 1 < points.length; index += 1)
      pushThickSegment(points[index], points[index + 1], pixels, colour, alpha);
    if (closed && points.length > 2)
      pushThickSegment(points[points.length - 1], points[0], pixels, colour, alpha);
  }

  function pushDisc(centre, radius, colour, alpha, borderPixels) {
    const segments = 64;
    const ring = [];
    for (let step = 0; step < segments; step += 1) {
      const angle = (step / segments) * Math.PI * 2;
      ring.push([centre[0] + Math.cos(angle) * radius, centre[1],
                 centre[2] + Math.sin(angle) * radius]);
    }
    for (let step = 0; step < segments; step += 1)
      pushTriangle(centre, ring[step], ring[(step + 1) % segments], colour, alpha);
    pushPolyline(ring, borderPixels, colour, 1, true);
  }

  function pushShadow(centre, size) {
    // The original draws a radial gradient ellipse, 2s wide and 0.6s tall.
    const half = size;
    const depthHalf = size * 0.3;
    const corners = [
      [centre[0] - half, centre[1], centre[2] - depthHalf],
      [centre[0] + half, centre[1], centre[2] - depthHalf],
      [centre[0] + half, centre[1], centre[2] + depthHalf],
      [centre[0] - half, centre[1], centre[2] + depthHalf],
    ];
    const uv = [[0, 0], [1, 0], [1, 1], [0, 1]];
    for (const index of [0, 1, 2, 0, 2, 3]) {
      shadowSink.positions.push(corners[index][0], corners[index][1], corners[index][2]);
      shadowSink.uvs.push(uv[index][0], uv[index][1]);
    }
  }

  // --- scene geometry --------------------------------------------------------
  function drawGrid() {
    if (!state.overlays.grid) return;
    const y = 0.0;
    const steps = Math.round(GRID_HALF / GRID_STEP);
    for (let tick = -steps; tick <= steps; tick += 1) {
      const value = tick * GRID_STEP;
      const major = tick % GRID_MAJOR === 0;
      const colour = major ? COLOURS.gridMajor : COLOURS.gridMinor;
      const pixels = major ? 1.0 : 0.65;
      pushThickSegment([value, y, -GRID_HALF], [value, y, GRID_HALF], pixels, colour, 1);
      pushThickSegment([-GRID_HALF, y, value], [GRID_HALF, y, value], pixels, colour, 1);
    }
    // Reference axes: Z red, X blue, a hair above the grid.
    pushThickSegment([-GRID_HALF, y + 0.001, 0], [GRID_HALF, y + 0.001, 0],
                     1.1, COLOURS.axisX, 1);
    pushThickSegment([0, y + 0.001, -GRID_HALF], [0, y + 0.001, GRID_HALF],
                     1.1, COLOURS.axisZ, 1);
  }

  function floorHeight() {
    return state.floor === null ? 0 : state.floor;
  }

  function drawCorrectionFloor() {
    if (!state.overlays.correctionFloor || state.floor === null) return;
    const centre = state.parsed && state.parsed.frames.length
      ? view.position(view.poseAt(state.parsed, Math.min(state.frame,
                                                          state.parsed.frames.length - 1))[0])
      : bodyCentre();
    const y = floorHeight();
    const half = 1.0;
    const corners = [
      [centre[0] - half, y, centre[2] - half], [centre[0] + half, y, centre[2] - half],
      [centre[0] + half, y, centre[2] + half], [centre[0] - half, y, centre[2] + half],
    ];
    const tint = COLOURS.floor;
    pushTriangle(corners[0], corners[1], corners[2], tint, 24 / 255);
    pushTriangle(corners[0], corners[2], corners[3], tint, 24 / 255);
    for (let tick = -1; tick <= 1.0001; tick += 0.25) {
      pushThickSegment([centre[0] + tick, y + 0.002, centre[2] - half],
                       [centre[0] + tick, y + 0.002, centre[2] + half],
                       0.75, COLOURS.floorLine, 1);
      pushThickSegment([centre[0] - half, y + 0.002, centre[2] + tick],
                       [centre[0] + half, y + 0.002, centre[2] + tick],
                       0.75, COLOURS.floorLine, 1);
    }
    pushPolyline(corners, 1.8, tint, 1, true);
    // Vertical ruler beside the actor, from the correction floor to the grid.
    const foot = [centre[0] + 0.55, 0, centre[2] + 0.1];
    const low = [foot[0], y, foot[2]];
    const high = [foot[0], 0, foot[2]];
    pushThickSegment(low, high, 1.7, tint, 1);
    pushThickSegment([low[0] - 0.06, low[1], low[2]], [low[0] + 0.06, low[1], low[2]],
                     1.7, tint, 1);
    pushThickSegment([high[0] - 0.06, high[1], high[2]], [high[0] + 0.06, high[1], high[2]],
                     1.7, tint, 1);
  }

  function drawPath() {
    if (!state.overlays.motionPath) return;
    const parsed = state.parsed;
    if (!parsed || !parsed.frames.length) return;
    const last = Math.min(state.frame, parsed.frames.length - 1);
    const first = Math.max(0, last - PATH_FRAMES);
    let previous = null;
    for (let frame = first; frame <= last; frame += 1) {
      const root = view.position(view.poseAt(parsed, frame)[0]);
      const point = [root[0], floorHeight() + 0.006, root[2]];
      if (previous) pushThickSegment(previous, point, 1.4, COLOURS.path, 1);
      previous = point;
    }
  }

  function drawShadows(joints) {
    if (!joints) return;
    const focal = focalLength();
    for (let side = 0; side < 2; side += 1) {
      const index = state.jointMap && state.jointMap.ankles[side] >= 0
        ? state.jointMap.ankles[side] : (side ? 8 : 7);
      const foot = joints[index];
      if (!foot) continue;
      const projected = project([[foot[0], floorHeight() + 0.005, foot[2]]])[0];
      if (projected[2] <= NEAR) continue;
      pushShadow([foot[0], floorHeight() + 0.005, foot[2]],
                 (focal * 0.13) / Math.max(projected[2], NEAR));
    }
  }

  function lockState() {
    const doc = state.contacts;
    const frame = state.frame;
    const covers = (runs) => (runs || []).some(
      (run) => Array.isArray(run) && frame >= run[0] && frame < run[1]);
    const feet = [false, false];
    const hands = [false, false];
    if (!doc) return { feet, hands };
    const manual = doc.manual || null;
    const source = manual || doc.automatic || {};
    feet[0] = covers(source.left);
    feet[1] = covers(source.right);
    if (manual && manual.hands) {
      hands[0] = covers(manual.hands.left);
      hands[1] = covers(manual.hands.right);
    }
    return { feet, hands };
  }

  function resolveJoints(parsed) {
    const map = { ankles: [-1, -1], toes: [-1, -1], wrists: [-1, -1],
                  knuckles: [[], []] };
    if (!parsed) return map;
    const sides = ["Left", "Right"];
    for (let side = 0; side < 2; side += 1) {
      const prefix = sides[side];
      map.ankles[side] = jointIndex(parsed, [
        new RegExp(`^${prefix}Foot$`, "i"), new RegExp(`^${prefix}Ankle$`, "i")]);
      map.toes[side] = jointIndex(parsed, [
        new RegExp(`^${prefix}ToeBase$`, "i"), new RegExp(`^${prefix}Toe`, "i"),
        new RegExp(`^${prefix}Toes$`, "i")]);
      map.wrists[side] = jointIndex(parsed, [
        new RegExp(`^${prefix}Hand$`, "i"), new RegExp(`^${prefix}Wrist$`, "i")]);
      for (const finger of ["Index", "Middle", "Ring", "Pinky"]) {
        const index = jointIndex(parsed, [new RegExp(`^${prefix}Hand${finger}1$`, "i")]);
        if (index >= 0) map.knuckles[side].push(index);
      }
    }
    return map;
  }

  // The reference's box avatar: a small posed cuboid rig that stands in for the
  // body when a project has no exported surface. Same joints, same tinting.
  const AVATAR_COLOURS = {
    body: [229 / 255, 237 / 255, 245 / 255],
    left: [128 / 255, 211 / 255, 196 / 255],
    right: [239 / 255, 183 / 255, 143 / 255],
  };

  function avatarRig(parsed) {
    const find = (names) =>
      jointIndex(parsed, names.map((name) => new RegExp(`^${name}$`, "i")));
    return {
      hips: find(["Hips", "Pelvis"]),
      spine: find(["Spine"]),
      chest: find(["Spine2", "Chest", "Spine1"]),
      neck: find(["Neck"]),
      head: find(["Head"]),
      shoulder: [find(["LeftArm", "LeftShoulder"]), find(["RightArm", "RightShoulder"])],
      elbow: [find(["LeftForeArm"]), find(["RightForeArm"])],
      wrist: [find(["LeftHand", "LeftWrist"]), find(["RightHand", "RightWrist"])],
      hip: [find(["LeftUpLeg"]), find(["RightUpLeg"])],
      knee: [find(["LeftLeg"]), find(["RightLeg"])],
      ankle: [find(["LeftFoot", "LeftAnkle"]), find(["RightFoot", "RightAnkle"])],
    };
  }

  // The tracked face, laid on the head: the face stage's landmarks are 2-D in clip pixels while
  // the head is a point and a direction in this scene, so the mesh is placed on the head's own
  // plane and turns with it. It shows the tracked expression on the model — a display of the
  // track, not a reconstruction of the head's surface.
  const FACE_STRIDE = 478 * 3;

  // The skeleton's head frame from the BODY axes only: `up` from hips to head and `front`
  // from the shoulder line (hips line as fallback). The head joint's own rotation is
  // deliberately ignored: a head bone that turns with the camera must not drag the face
  // or head overlay around; the overlay stays aligned with the skeleton's forward.
  function skeletonHeadFrame(parsed, joints) {
    const rig = parsed && joints ? avatarRig(parsed) : null;
    const head = rig && rig.head >= 0 && joints[rig.head] ? joints[rig.head] : null;
    const hips = rig && rig.hips >= 0 && joints[rig.hips] ? joints[rig.hips] : null;
    let up = head && hips ? sub(head, hips) : [0, 1, 0];
    if (lengthOf(up) < 1e-5) up = [0, 1, 0];
    up = normalize(up);
    let across = null;
    if (rig) {
      if (rig.shoulder[0] >= 0 && rig.shoulder[1] >= 0 &&
          joints[rig.shoulder[0]] && joints[rig.shoulder[1]])
        across = sub(joints[rig.shoulder[1]], joints[rig.shoulder[0]]);
      else if (rig.hip[0] >= 0 && rig.hip[1] >= 0 &&
               joints[rig.hip[0]] && joints[rig.hip[1]])
        across = sub(joints[rig.hip[1]], joints[rig.hip[0]]);
    }
    if (across && lengthOf(across) > 1e-5) {
      across = normalize(sub(across, scale(up, dot(across, up))));
    } else {
      across = [1, 0, 0];
    }
    const front = normalize(cross(up, across));
    const right = normalize(cross(up, front));
    return {head, up, front, right, subjectRight: scale(right, -1)};
  }

  function facePointsOnHead(parsed, joints, frame) {
    const track = state.faceTrack;
    if (!track || !track.points) return null;
    const frames = Math.floor(track.points.length / FACE_STRIDE);
    if (frame < 0 || frame >= frames) return null;
    const frameAxes = skeletonHeadFrame(parsed, joints);
    const head = frameAxes.head;
    if (!head) return null;
    const { up, front, right } = frameAxes;
    const points = track.points;
    const base = frame * FACE_STRIDE;
    let lowX = Infinity, highX = -Infinity, lowY = Infinity, highY = -Infinity;
    for (let index = 0; index < 478; index += 1) {
      const x = points[base + index * 3];
      const y = points[base + index * 3 + 1];
      if (x < lowX) lowX = x;
      if (x > highX) highX = x;
      if (y < lowY) lowY = y;
      if (y > highY) highY = y;
    }
    // A frame before the first detection is all zeros: drawing it would put every point on
    // one pixel and stain the head with a dot.
    if (!(highX - lowX > 1e-3) || !(highY - lowY > 1e-3)) return null;
    const height = Math.max(1e-3, highY - lowY);
    // The head joint sits at the base of the skull, so the face's centre is a third of a head
    // above it and the mesh is about four fifths of a head tall. Head size comes from the body's
    // own height (a head is ~0.145 of it), not from the bone length — the Head bone is short and
    // would give a face a third of its real size.
    const headSize = Math.max(0.12, (state.bodyHeight || 1.7) * 0.145);
    const k = (0.72 * headSize) / height;
    const centre = add(head, scale(up, 0.42 * headSize));
    const out = [];
    for (let index = 0; index < 478; index += 1) {
      const x = points[base + index * 3] - (lowX + highX) * 0.5;
      const y = points[base + index * 3 + 1] - (lowY + highY) * 0.5;
      const z = points[base + index * 3 + 2];
      // The stage writes z towards its camera, and `front` is towards this one, so the nose
    // comes out of the head instead of sinking into it.
    out.push(add(centre, add(scale(right, x * k),
                  add(scale(up, -y * k), scale(front, z * k * 0.5)))));
    }
    return out;
  }

  // --- GNM head preview ------------------------------------------------------
  // The server computes each frame's posed GNM vertices from the fitted parameters
  // (face_gnm.npz) with the C++ GNM forward; they arrive in the fitter camera frame
  // (x right, y down, z away from the viewer). The head is laid on the actor's head
  // the same way the tracked face is: the head joint gives the centre and the axes.
  // Reference head box of the GNM Head v4 template (metres): the head vertices sit
  // above the neck; the mesh also carries a neck/shoulder bust. Scaling the head to
  // the avatar's head size uses this box, not the whole mesh bounding box.
  const GNM_HEAD_CENTRE = [0.0, 0.2836, 0.0388];
  const GNM_HEAD_HEIGHT = 0.2471;
  const GNM_HEAD_WIDTH = 0.1828;

  function gnmPlacement(parsed, joints) {
    const headSize = Math.max(0.12, (state.bodyHeight || 1.7) * 0.145);
    const scaleFactor = state.gnmHeadScale > 0 ? state.gnmHeadScale : 1.0;
    const offset = Number.isFinite(state.gnmHeadOffset) ? state.gnmHeadOffset : 1.0;
    const frameAxes = skeletonHeadFrame(parsed, joints);
    const up = frameAxes.up;
    const front = frameAxes.front;
    const subjectRight = frameAxes.subjectRight;
    const k = (headSize * scaleFactor) / GNM_HEAD_HEIGHT;
    let centre = [0, 1.0, 0];
    if (frameAxes.head) centre = add(frameAxes.head, scale(up, 0.42 * headSize));
    centre = add(centre, scale(subjectRight, offset * GNM_HEAD_WIDTH * k));
    return {centre, up, front, subjectRight, k};
  }

  function gnmWorldVertices(vertices, placement) {
    // The server returns the head in canonical template coordinates (no head-pose
    // rotation or translation): +x is the subject's left, +y up, +z forward.
    const k = placement.k;
    const { centre, up, front, subjectRight } = placement;
    const cx = GNM_HEAD_CENTRE[0], cy = GNM_HEAD_CENTRE[1], cz = GNM_HEAD_CENTRE[2];
    const out = new Float32Array(vertices.length);
    for (let index = 0; index < vertices.length; index += 3) {
      const rx = (vertices[index] - cx) * k;
      const ry = (vertices[index + 1] - cy) * k;
      const rz = (vertices[index + 2] - cz) * k;
      out[index] = centre[0] - subjectRight[0] * rx + up[0] * ry + front[0] * rz;
      out[index + 1] = centre[1] - subjectRight[1] * rx + up[1] * ry + front[1] * rz;
      out[index + 2] = centre[2] - subjectRight[2] * rx + up[2] * ry + front[2] * rz;
    }
    return out;
  }

  function buildGnmLitWorld(world, mesh) {
    const count = mesh.vertexCount;
    const faces = mesh.triangles;
    const normals = new Float32Array(count * 3);
    for (let triangle = 0; triangle < faces.length; triangle += 3) {
      const a = faces[triangle] * 3;
      const b = faces[triangle + 1] * 3;
      const c = faces[triangle + 2] * 3;
      const ux = world[b] - world[a], uy = world[b + 1] - world[a + 1],
            uz = world[b + 2] - world[a + 2];
      const vx = world[c] - world[a], vy = world[c + 1] - world[a + 1],
            vz = world[c + 2] - world[a + 2];
      const nx = uy * vz - uz * vy;
      const ny = uz * vx - ux * vz;
      const nz = ux * vy - uy * vx;
      for (const vertex of [a, b, c]) {
        normals[vertex] += nx;
        normals[vertex + 1] += ny;
        normals[vertex + 2] += nz;
      }
    }
    const data = new Float32Array(faces.length * 6);
    for (let index = 0; index < faces.length; index += 1) {
      const vertex = faces[index] * 3;
      const offset = index * 6;
      data[offset] = world[vertex];
      data[offset + 1] = world[vertex + 1];
      data[offset + 2] = world[vertex + 2];
      const nx = normals[vertex], ny = normals[vertex + 1], nz = normals[vertex + 2];
      const length = Math.hypot(nx, ny, nz) || 1;
      data[offset + 3] = nx / length;
      data[offset + 4] = ny / length;
      data[offset + 5] = nz / length;
    }
    return data;
  }

  function drawGnmHeadLit(mvp, data) {
    if (!data || !data.length) return;
    gl.useProgram(lit.program);
    gl.uniformMatrix4fv(lit.un.uMvp, false, new Float32Array(mvp));
    gl.uniform3fv(lit.un.uColor, new Float32Array([0.87, 0.73, 0.62]));
    gl.bindBuffer(gl.ARRAY_BUFFER, litBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(lit.at.aPosition);
    gl.vertexAttribPointer(lit.at.aPosition, 3, gl.FLOAT, false, 24, 0);
    gl.enableVertexAttribArray(lit.at.aNormal);
    gl.vertexAttribPointer(lit.at.aNormal, 3, gl.FLOAT, false, 24, 12);
    gl.enable(gl.DEPTH_TEST);
    gl.depthMask(true);
    gl.depthFunc(gl.LESS);
    gl.disable(gl.CULL_FACE);
    gl.disable(gl.BLEND);
    gl.drawArrays(gl.TRIANGLES, 0, data.length / 6);
  }

  function pushAvatarBox(from, to, width, depth) {
    const delta = sub(to, from);
    const size = lengthOf(delta);
    if (!(size > 1e-5)) return;
    const up = scale(delta, 1 / size);
    let side = cross(up, [0, 0, 1]);
    if (lengthOf(side) < 1e-4) side = cross(up, [0, 1, 0]);
    side = normalize(side);
    const front = cross(side, up);
    const centre = scale(add(from, to), 0.5);
    const halfSide = scale(side, width / 2);
    const halfUp = scale(up, size / 2 + 0.004);
    const halfFront = scale(front, depth / 2);
    // Corner order: (x, y, z) signs, so the six faces are stable quads.
    const corner = (sx, sy, sz) =>
      add(centre, add(scale(halfSide, sx), add(scale(halfUp, sy), scale(halfFront, sz))));
    const c = [
      corner(-1, -1, -1), corner(1, -1, -1), corner(1, 1, -1), corner(-1, 1, -1),
      corner(-1, -1, 1), corner(1, -1, 1), corner(1, 1, 1), corner(-1, 1, 1),
    ];
    for (const [a, b, d, e] of [[0, 3, 2, 1], [4, 5, 6, 7], [0, 4, 7, 3],
                                [1, 2, 6, 5], [0, 1, 5, 4], [3, 7, 6, 2]]) {
      pushFlatFace(c[a], c[b], c[d]);
      pushFlatFace(c[a], c[d], c[e]);
    }
  }

  // One box per limb section and spine section, split by the side it belongs to.
  function buildAvatarBoxes(rig, joints, groups) {
    const at = (index) => (index >= 0 ? joints[index] : null);
    const box = (group, from, to, width, depth) => {
      if (!from || !to) return;
      groups[group].push([from, to, width, depth]);
    };
    const hips = at(rig.hips);
    const spine = at(rig.spine) || hips;
    const chest = at(rig.chest) || spine;
    const neck = at(rig.neck) || chest;
    const head = at(rig.head) || neck;
    // Bone lengths do not change with the pose, so the rig scales with the actor.
    const span = (a, b) => (a && b ? lengthOf(sub(b, a)) : 0);
    const scale_ = clamp((span(hips, spine) + span(spine, chest) + span(chest, neck) +
                          span(neck, head)) / 0.49, 0.6, 1.5);
    box(0, hips, spine, 0.235 * scale_, 0.165 * scale_);
    box(0, spine, chest, 0.22 * scale_, 0.155 * scale_);
    box(0, chest, neck, 0.28 * scale_, 0.17 * scale_);
    box(0, neck, head, 0.075 * scale_, 0.075 * scale_);
    if (head) {
      const up = normalize(sub(head, neck));
      box(0, add(head, scale(up, -0.115 * scale_)), add(head, scale(up, 0.115 * scale_)),
          0.18 * scale_, 0.175 * scale_);
    }
    for (let side = 0; side < 2; side += 1) {
      const group = side + 1;
      box(group, at(rig.shoulder[side]), at(rig.elbow[side]), 0.075 * scale_,
          0.082 * scale_);
      box(group, at(rig.elbow[side]), at(rig.wrist[side]), 0.058 * scale_, 0.063 * scale_);
      box(group, at(rig.hip[side]), at(rig.knee[side]), 0.10 * scale_, 0.115 * scale_);
      box(group, at(rig.knee[side]), at(rig.ankle[side]), 0.078 * scale_, 0.085 * scale_);
    }
  }

  function jointIndex(parsed, patterns) {
    for (const pattern of patterns) {
      for (let index = 0; index < parsed.joints.length; index += 1)
        if (pattern.test(parsed.joints[index].name)) return index;
    }
    return -1;
  }

  // The sampled cameras the motion was estimated against: display only, and the
  // same scene the joints live in (`camera_RT_yup`, world-to-camera, OpenCV axes).
  function drawCameras() {
    if (!state.overlays.camera) return;
    const doc = state.cameras;
    if (!doc || !Array.isArray(doc.track) || !doc.track.length) return;
    const intrinsic = Array.isArray(doc.intrinsic) ? doc.intrinsic : null;
    const fx = intrinsic && intrinsic[0] > 1 ? intrinsic[0] : 1200;
    const fy = intrinsic && intrinsic[4] > 1 ? intrinsic[4] : fx;
    const cx = intrinsic && intrinsic[2] > 1 ? intrinsic[2] : fx * 0.6;
    const cy = intrinsic && intrinsic[5] > 1 ? intrinsic[5] : fy * 0.4;
    const depth = 0.35;
    const halfX = (cx / fx) * depth;
    const halfY = (cy / fy) * depth;
    const alpha = 170 / 255;
    let drawn = 0;
    for (const matrix of doc.track) {
      if (!Array.isArray(matrix) || matrix.length < 12) continue;
      // Rows of R are the camera's axes in world space; centre = -R^T t.
      const right = [matrix[0], matrix[1], matrix[2]];
      const down = [matrix[4], matrix[5], matrix[6]];
      const forward = [matrix[8], matrix[9], matrix[10]];
      const centre = [
        -(matrix[0] * matrix[3] + matrix[4] * matrix[7] + matrix[8] * matrix[11]),
        -(matrix[1] * matrix[3] + matrix[5] * matrix[7] + matrix[9] * matrix[11]),
        -(matrix[2] * matrix[3] + matrix[6] * matrix[7] + matrix[10] * matrix[11]),
      ];
      const far = add(centre, scale(forward, depth));
      const corner = (sx, sy) =>
        add(far, add(scale(right, sx * halfX), scale(down, sy * halfY)));
      const corners = [corner(-1, -1), corner(1, -1), corner(1, 1), corner(-1, 1)];
      for (const point of corners)
        pushThickSegment(centre, point, 1.4, COLOURS.camera, alpha);
      for (let index = 0; index < 4; index += 1)
        pushThickSegment(corners[index], corners[(index + 1) % 4], 1.4, COLOURS.camera, alpha);
      // A short up tick says which way the camera was held.
      pushThickSegment(far, add(far, scale(down, -halfY * 1.6)), 1.4, COLOURS.camera, alpha);
      drawn += 1;
    }
    state.cameraFrustums = drawn;
  }

  function drawContactDiscs(parsed, world, joints) {
    if (!state.overlays.locks) return;
    const locks = lockState();
    if (!locks.feet.some(Boolean) && !locks.hands.some(Boolean)) return;
    const map = state.jointMap || { ankles: [-1, -1], toes: [-1, -1], wrists: [-1, -1],
                                    knuckles: [[], []] };
    const ankle = map.ankles;
    const toe = map.toes;
    const ankleFallback = [7, 8];
    const toeFallback = [10, 11];
    const level = floorHeight() + 0.008;
    for (let side = 0; side < 2; side += 1) {
      if (!locks.feet[side]) continue;
      const a = joints[ankle[side] >= 0 ? ankle[side] : ankleFallback[side]];
      const b = joints[toe[side] >= 0 ? toe[side] : toeFallback[side]] || a;
      if (!a) continue;
      const centre = [(a[0] + b[0]) / 2, level, (a[2] + b[2]) / 2];
      pushDisc(centre, 0.16, COLOURS.foot[side], 125 / 255, 1.5);
    }
    for (let side = 0; side < 2; side += 1) {
      if (!locks.hands[side]) continue;
      const wristIndex = map.wrists[side];
      if (wristIndex < 0) continue;
      const wrist = joints[wristIndex];
      const knuckles = map.knuckles[side].map((index) => joints[index]);
      if (!knuckles.length) continue;
      const average = knuckles.reduce((total, point) => add(total, point), [0, 0, 0]);
      const centre = scale(add(wrist, scale(average, 1 / knuckles.length)), 0.5);
      pushDisc(centre, 0.10, COLOURS.hand[side], 125 / 255, 1.5);
    }
  }

  function drawArrow(parsed, world, joints) {
    const root = joints[0];
    if (!root) return;
    let forward = [0, 0, 0];
    const hips = world[0];
    forward = [hips[8], 0, hips[10]];         // local Z axis of the hips in world space
    if (lengthOf(forward) < 1e-5) {
      const left = jointIndex(parsed, [/^LeftShoulder$/i, /LeftArm/i]);
      const right = jointIndex(parsed, [/^RightShoulder$/i, /RightArm/i]);
      const neck = jointIndex(parsed, [/^Neck$/i, /^Neck1$/i, /^Head$/i]);
      if (left >= 0 && right >= 0 && neck >= 0)
        forward = cross(sub(joints[left], joints[right]), sub(joints[neck], joints[0]));
      forward[1] = 0;
    }
    forward = normalize(forward);
    const base = [root[0], floorHeight() + 0.012, root[2]];
    const tip = add(base, scale(forward, 0.4));
    const side = normalize(cross(forward, [0, 1, 0]));
    pushThickSegment(base, add(tip, scale(forward, -0.06)), 2.5, COLOURS.arrow, 1);
    const wingA = add(add(tip, scale(forward, -0.11)), scale(side, 0.055));
    const wingB = add(add(tip, scale(forward, -0.11)), scale(side, -0.055));
    pushTriangle(tip, wingA, wingB, COLOURS.arrow, 1);
  }

  // --- skinned mesh ----------------------------------------------------------
  function buildSurface(surface, frame) {
    if (!surface) return null;
    if (surface.litFrame === frame && surface.lit) return surface.lit;
    const count = surface.metadata.vertex_count;
    const base = frame * count * 3;
    const vertices = surface.vertices;
    const faces = surface.faces;
    const normals = new Float32Array(count * 3);
    for (let triangle = 0; triangle < faces.length; triangle += 3) {
      const a = faces[triangle] * 3;
      const b = faces[triangle + 1] * 3;
      const c = faces[triangle + 2] * 3;
      const ux = vertices[base + b] - vertices[base + a];
      const uy = vertices[base + b + 1] - vertices[base + a + 1];
      const uz = vertices[base + b + 2] - vertices[base + a + 2];
      const vx = vertices[base + c] - vertices[base + a];
      const vy = vertices[base + c + 1] - vertices[base + a + 1];
      const vz = vertices[base + c + 2] - vertices[base + a + 2];
      const nx = uy * vz - uz * vy;
      const ny = uz * vx - ux * vz;
      const nz = ux * vy - uy * vx;
      for (const vertex of [a, b, c]) {
        normals[vertex] += nx;
        normals[vertex + 1] += ny;
        normals[vertex + 2] += nz;
      }
    }
    const data = new Float32Array(faces.length * 6);
    for (let index = 0; index < faces.length; index += 1) {
      const vertex = faces[index] * 3;
      const offset = index * 6;
      data[offset] = vertices[base + vertex];
      data[offset + 1] = vertices[base + vertex + 1];
      data[offset + 2] = vertices[base + vertex + 2];
      const nx = normals[vertex];
      const ny = normals[vertex + 1];
      const nz = normals[vertex + 2];
      const length = Math.hypot(nx, ny, nz) || 1;
      data[offset + 3] = nx / length;
      data[offset + 4] = ny / length;
      data[offset + 5] = nz / length;
    }
    surface.lit = data;
    surface.litFrame = frame;
    return data;
  }

  // --- bone overlay ----------------------------------------------------------
  // Mirrors the original's `bone_overlay.geometry`: one octahedron per joint with
  // shoulders at 10 % of the bone length and a joint cap of 5 %, so long bones read
  // as thick and short ones stay thin.

  // Zero-roll +Y frame for a bone direction, as Blender builds before the import
  // axis conversion; a frame from the animated direction would drop the bone roll.
  function referenceFrame(delta) {
    const length = lengthOf(delta);
    if (length < 1e-12) return [[-1, 0, 0], [0, -1, 0], [0, 0, 1]];
    const direction = scale(delta, 1 / length);
    const [x, y, z] = direction;
    const transverse = Math.hypot(x, z);
    if (transverse <= 2.5e-4 && y < 0) return [[-1, 0, 0], [0, -1, 0], [0, 0, 1]];
    if (transverse < 1e-12) return [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    const axis = [z / transverse, 0, -x / transverse];
    const dotValue = y;
    const sine = Math.sin(Math.acos(Math.max(-1, Math.min(1, dotValue))));
    // Rodrigues about `axis` taking +Y to `direction`.
    const c = dotValue;
    const s = sine;
    const [ax, ay, az] = axis;
    const rotate = (v) => {
      const cx = ay * v[2] - az * v[1];
      const cy = az * v[0] - ax * v[2];
      const cz = ax * v[1] - ay * v[0];
      const d = ax * v[0] + ay * v[1] + az * v[2];
      return [
        v[0] * c + cx * s + ax * d * (1 - c),
        v[1] * c + cy * s + ay * d * (1 - c),
        v[2] * c + cz * s + az * d * (1 - c),
      ];
    };
    return [rotate([1, 0, 0]), rotate([0, 1, 0]), rotate([0, 0, 1])];
  }

  function pushFlatFace(a, b, c, colour) {
    const normal = normalize(cross(sub(b, a), sub(c, a)));
    for (const point of [a, b, c]) {
      litSink.positions.push(point[0], point[1], point[2]);
      litSink.normals.push(normal[0], normal[1], normal[2]);
    }
    void colour;
  }

  function pushSphere(centre, radius, steps) {
    if (steps < 3) return;
    const rings = [];
    for (let band = 1; band <= 3; band += 1) {
      const latitude = (band * Math.PI) / 4;
      const ring = [];
      for (let step = 0; step < steps; step += 1) {
        const angle = (step / steps) * Math.PI * 2;
        ring.push(add(centre, [
          Math.sin(latitude) * Math.cos(angle) * radius,
          Math.cos(latitude) * radius,
          Math.sin(latitude) * Math.sin(angle) * radius,
        ]));
      }
      rings.push(ring);
    }
    const top = add(centre, [0, radius, 0]);
    const bottom = add(centre, [0, -radius, 0]);
    const emit = (a, b, c) => {
      for (const point of [a, b, c]) {
        litSink.positions.push(point[0], point[1], point[2]);
        const normal = normalize(sub(point, centre));
        litSink.normals.push(normal[0], normal[1], normal[2]);
      }
    };
    for (let step = 0; step < steps; step += 1) {
      const next = (step + 1) % steps;
      emit(top, rings[0][next], rings[0][step]);
      emit(bottom, rings[2][step], rings[2][next]);
      for (let band = 0; band < 2; band += 1) {
        emit(rings[band][step], rings[band + 1][step], rings[band + 1][next]);
        emit(rings[band][step], rings[band + 1][next], rings[band][next]);
      }
    }
  }

  function pushBone(world, delta) {
    const length = Math.max(lengthOf(delta), 1e-4);
    const frame = referenceFrame(delta);
    const axis = frame[1];
    const tail = scale(axis, length);
    const pixels = length * 0.1;
    const ring = [[1, 1], [1, -1], [-1, -1], [-1, 1]].map(([sx, sz]) =>
      add(scale(tail, 0.1), add(scale(frame[0], sx * pixels), scale(frame[2], sz * pixels))));
    const toWorld = (point) => view.transform(world, point);
    const headWorld = toWorld([0, 0, 0]);
    const tailWorld = toWorld(tail);
    const ringWorld = ring.map(toWorld);
    for (let index = 0; index < 4; index += 1) {
      const a = ringWorld[index];
      const b = ringWorld[(index + 1) % 4];
      pushFlatFace(headWorld, b, a, COLOURS.boneFill);
      pushFlatFace(tailWorld, a, b, COLOURS.boneFill);
      pushThickSegment(headWorld, a, 1, COLOURS.boneEdge, 1);
      pushThickSegment(tailWorld, a, 1, COLOURS.boneEdge, 1);
      pushThickSegment(a, b, 1, COLOURS.boneEdge, 1);
    }
    return tailWorld;
  }

  function buildBones(parsed, world, joints, keep) {
    const children = parsed.joints.map(() => []);
    for (let joint = 0; joint < parsed.joints.length; joint += 1) {
      const parent = parsed.joints[joint].parent;
      if (parent >= 0) children[parent].push(joint);
    }
    for (let joint = 0; joint < parsed.joints.length; joint += 1) {
      // A rig carries most of its bones as helpers — hair, cloth rings, IK targets. `keep`
      // is what lets the character's overlay show only the bones a slot was mapped to.
      if (keep && !keep(joint)) continue;
      const definition = parsed.joints[joint];
      let delta;
      if (children[joint].length) {
        const sum = children[joint].reduce(
          (total, child) => add(total, parsed.joints[child].offset || [0, 0, 0]), [0, 0, 0]);
        delta = scale(sum, 1 / children[joint].length);
      } else {
        delta = definition.endSite ? definition.endSite.slice() : [0, 0.1, 0];
      }
      if (lengthOf(delta) <= 0.001) delta = add(delta, [0, 0.1, 0]);
      const tailWorld = pushBone(world[joint], delta);
      pushSphere(tailWorld, Math.max(0.004, lengthOf(delta) * 0.05), 8);
    }
    state.jointPoints = joints;
  }

  // --- GL passes -------------------------------------------------------------
  function uploadAndDrawFlat(program, count, mode) {
    if (!count) return;
    gl.useProgram(program.program);
    gl.bindBuffer(gl.ARRAY_BUFFER, flatBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(flatSink.positions), gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(program.at.aPosition);
    gl.vertexAttribPointer(program.at.aPosition, 3, gl.FLOAT, false, 12, 0);
    if (program.at.aColor >= 0) {
      gl.enableVertexAttribArray(program.at.aColor);
      gl.bindBuffer(gl.ARRAY_BUFFER, colourBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(flatSink.colours), gl.DYNAMIC_DRAW);
      gl.vertexAttribPointer(program.at.aColor, 3, gl.FLOAT, false, 12, 0);
    }
    if (program.at.aAlpha >= 0) {
      gl.enableVertexAttribArray(program.at.aAlpha);
      gl.bindBuffer(gl.ARRAY_BUFFER, alphaBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(flatSink.alphas), gl.DYNAMIC_DRAW);
      gl.vertexAttribPointer(program.at.aAlpha, 1, gl.FLOAT, false, 4, 0);
    }
    gl.drawArrays(mode, 0, count);
  }

  const colourBuffer = gl ? gl.createBuffer() : null;
  const alphaBuffer = gl ? gl.createBuffer() : null;

  function drawLit(count) {
    if (!count) return;
    gl.useProgram(lit.program);
    // Positions and normals live in separate buffers: overwriting one with the
    // other leaves the stride disagreeing with the data and the draw is rejected.
    gl.bindBuffer(gl.ARRAY_BUFFER, litBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(litSink.positions), gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(lit.at.aPosition);
    gl.vertexAttribPointer(lit.at.aPosition, 3, gl.FLOAT, false, 12, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, normalBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(litSink.normals), gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(lit.at.aNormal);
    gl.vertexAttribPointer(lit.at.aNormal, 3, gl.FLOAT, false, 12, 0);
    gl.drawArrays(gl.TRIANGLES, 0, count);
  }

  function drawShadowsPass(count) {
    if (!count) return;
    gl.useProgram(shadow.program);
    gl.bindBuffer(gl.ARRAY_BUFFER, shadowBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(shadowSink.positions), gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(shadow.at.aPosition);
    gl.vertexAttribPointer(shadow.at.aPosition, 3, gl.FLOAT, false, 12, 0);
    gl.enableVertexAttribArray(shadow.at.aUv);
    gl.bindBuffer(gl.ARRAY_BUFFER, uvBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(shadowSink.uvs), gl.DYNAMIC_DRAW);
    gl.vertexAttribPointer(shadow.at.aUv, 2, gl.FLOAT, false, 8, 0);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, shadowTexture);
    gl.drawArrays(gl.TRIANGLES, 0, count);
  }

  const uvBuffer = gl ? gl.createBuffer() : null;

  function drawMeshFor(mvp, surface, colour) {
    if (!state.surfaceOn || !surface) return false;
    const frame = Math.min(state.frame, surface.metadata.frames - 1);
    const data = buildSurface(surface, frame);
    if (!data) return false;
    gl.useProgram(lit.program);
    gl.uniformMatrix4fv(lit.un.uMvp, false, new Float32Array(mvp));
    gl.uniform3fv(lit.un.uColor, new Float32Array(colour));
    gl.bindBuffer(gl.ARRAY_BUFFER, litBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(lit.at.aPosition);
    gl.vertexAttribPointer(lit.at.aPosition, 3, gl.FLOAT, false, 24, 0);
    gl.enableVertexAttribArray(lit.at.aNormal);
    gl.vertexAttribPointer(lit.at.aNormal, 3, gl.FLOAT, false, 24, 12);
    gl.enable(gl.DEPTH_TEST);
    gl.depthMask(true);
    gl.depthFunc(gl.LESS);
    gl.disable(gl.CULL_FACE);
    gl.disable(gl.BLEND);
    gl.drawArrays(gl.TRIANGLES, 0, data.length / 6);
    state.surfaceBufferCount = data.length / 6;
    return true;
  }

  // The take's channels are rest-relative — `retarget_rig` writes `delta = pose · rest⁻¹`
  // per bone — so the world delta of a bone is the channel rotations accumulated down the
  // tree, and skinning is that delta applied to the bind mesh. Treating the channels as
  // absolute local rotations, as a stock BVH reader does, is what made the character's legs
  // bend 90 degrees while its skeleton stood straight.
  function deltaWorld(parsed, frameIndex) {
    const row = parsed.frames[frameIndex] || [];
    const delta = [];
    let cursor = 0;
    for (let joint = 0; joint < parsed.joints.length; joint += 1) {
      const definition = parsed.joints[joint];
      let local = view.identity();
      const position = [0, 0, 0];
      for (const channel of definition.channels) {
        const value = row[cursor];
        cursor += 1;
        if (channel === "Xposition") position[0] = value;
        else if (channel === "Yposition") position[1] = value;
        else if (channel === "Zposition") position[2] = value;
        else local = view.multiply(local, view.rotation(
          channel[0] === "X" ? 0 : channel[0] === "Y" ? 1 : 2, (value * Math.PI) / 180));
      }
      if (definition.parent < 0) {
        // The root's own rest is the origin, so its delta is the channel rotation plus the
        // travel the take put there.
        delta[joint] = view.multiply(view.translation(position[0], position[1], position[2]),
                                     local);
      } else {
        delta[joint] = view.multiply(delta[definition.parent], local);
      }
    }
    return delta;
  }

  // The lowest point of a frame of baked geometry: what "standing on the floor" means to the
  // eye. The joint positions only approximate it — a sole sits a few centimetres below its
  // ankle — and anchoring the character on joints left it sunk into the floor.
  function lowestVertex(positions) {
    let low = Infinity;
    for (let index = 1; index < positions.length; index += 3)
      if (positions[index] < low) low = positions[index];
    return low;
  }

  function characterSole(character) {
    const baked = character.baked;
    if (!baked || !baked.data) return null;
    if (baked.lowFrame !== baked.frame) {
      baked.low = lowestVertex(baked.data);
      baked.lowFrame = baked.frame;
    }
    return baked.low;
  }

  function bodySole() {
    const surface = state.surface;
    if (!surface || !surface.vertices || !surface.metadata) return null;
    const frame = Math.min(state.frame, surface.metadata.frames - 1);
    if (surface.lowFrame !== frame) {
      const count = surface.metadata.vertex_count;
      const base = frame * count * 3;
      let low = Infinity;
      for (let vertex = 0; vertex < count; vertex += 1) {
        const value = surface.vertices[base + vertex * 3 + 1];
        if (value < low) low = value;
      }
      surface.low = low;
      surface.lowFrame = frame;
    }
    return surface.low;
  }

  // --- the character's own surface -------------------------------------------
  // The descriptor's skinned geometry, deformed by the take's joint matrices — the data the
  // export stage reads, missing only the textures. Positions are in the armature's bind space,
  // which is the space the take's joints are in, so the pose applies without a fit.
  // The retarget may have yawed the rig's rest half a turn (a VRM whose rest faces the
  // descriptor's +Y). A rest rotation cannot see that yaw — a chain of plain offsets
  // measures the identity whatever way the skeleton faces — so it is read here as the
  // vertical turn that best carries the descriptor's bind positions (mapped into take
  // space by C) onto the take's own rest positions, the cumulative OFFSETs, matched by
  // bone name. PMX and FBX measure the identity and nothing changes.
  function characterYawTurn(character) {
    if (character.yawTurn !== undefined) return character.yawTurn;
    const rig = character.rig;
    const parsed = character.parsed;
    let turn = 0;
    if (rig && rig.names && rig.names.length && parsed && parsed.joints) {
      const joints = new Map();
      for (let index = 0; index < parsed.joints.length; index += 1)
        joints.set(parsed.joints[index].name, index);
      const restY = new Array(parsed.joints.length);
      for (let index = 0; index < parsed.joints.length; index += 1) {
        const definition = parsed.joints[index];
        const parent = definition.parent < 0 ? [0, 0, 0] : restY[definition.parent];
        restY[index] = [parent[0] + definition.offset[0],
                        parent[1] + definition.offset[1],
                        parent[2] + definition.offset[2]];
      }
      let along = 0;
      let across = 0;
      const rest = rig.restPositions;
      for (let bone = 0; bone < rig.names.length; bone += 1) {
        const index = joints.get(rig.names[bone]);
        if (index === undefined) continue;
        const x = rest[bone * 3];
        const z = -rest[bone * 3 + 1];   // C: descriptor (x, y, z) -> take (x, z, -y)
        const target = restY[index];
        along += x * target[0] + z * target[2];
        across += z * target[0] - x * target[2];
      }
      if (along !== 0 || across !== 0) {
        const measured = Math.atan2(across, along);
        if (Number.isFinite(measured) && Math.abs(measured) >= 0.5) turn = measured;
      }
    }
    character.yawTurn = turn;
    return turn;
  }

  // A frame of the character's baked surface with its ARKit-driven shape keys applied.
  // The baked vertices are the neutral skin; each key's bind-space displacement is carried
  // by the head bone's own world rotation and the take's yaw — the same R · C · Z(turn)
  // the skinned path uses — and added to the face mesh's vertices.
  function characterFrameVertices(character, baked) {
    const expression = character.expression;
    if (!expression || !expression.bindings.length) return baked.data;
    const cache = character.morphCache;
    if (cache && cache.frame === baked.frame && cache.source === baked.data &&
        cache.expression === expression) return cache.vertices;
    const vertices = new Float32Array(baked.data);
    const parsed = character.parsed;
    if (!parsed || !parsed.frames || !parsed.frames.length) return vertices;
    const frame = Math.max(0, Math.min(baked.frame, expression.frames - 1));
    const base = frame * expression.stride;
    const world = view.poseAt(parsed, Math.min(baked.frame, parsed.frames.length - 1));
    const head = world[character.headJoint >= 0 ? character.headJoint : 0] || world[0];
    const yaw = characterYawTurn(character);
    const yawC = Math.cos(yaw);
    const yawS = Math.sin(yaw);
    const m00 = yawC * head[0] - yawS * head[2];
    const m01 = -yawS * head[0] - yawC * head[2];
    const m02 = head[1];
    const m10 = yawC * head[4] - yawS * head[6];
    const m11 = -yawS * head[4] - yawC * head[6];
    const m12 = head[5];
    const m20 = yawC * head[8] - yawS * head[10];
    const m21 = -yawS * head[8] - yawC * head[10];
    const m22 = head[9];
    for (const binding of expression.bindings) {
      const weight = expression.weights[base + binding.column];
      if (!weight) continue;
      const deltas = binding.deltas;
      const start = binding.keyOffset;
      const count = binding.vertexCount;
      for (let vertex = 0; vertex < count; vertex += 1) {
        const dx = deltas[start + vertex * 3] * weight;
        const dy = deltas[start + vertex * 3 + 1] * weight;
        const dz = deltas[start + vertex * 3 + 2] * weight;
        if (dx === 0 && dy === 0 && dz === 0) continue;
        const at = (binding.vertexBase + vertex) * 3;
        vertices[at] += m00 * dx + m01 * dy + m02 * dz;
        vertices[at + 1] += m10 * dx + m11 * dy + m12 * dz;
        vertices[at + 2] += m20 * dx + m21 * dy + m22 * dz;
      }
    }
    character.morphCache = {frame: baked.frame, source: baked.data, expression, vertices};
    return vertices;
  }

  function buildCharacterSurface(character, frame, shift) {
    const rig = character.rig;
    if (!rig || !rig.meshes.length) return null;
    if (character.surfaceFrame === frame && character.surface) return character.surface;
    const world = view.poseAt(character.parsed,
                              Math.min(frame, character.parsed.frames.length - 1));
    // A skin matrix here is the take's world delta applied about the bone's bind position.
    // The take stores its channels as deltas from the rest pose (`retarget_rig` writes
    // `pose · rest⁻¹`), so a bone's posed rotation is the bind rotation turned by that delta:
    //     q = pose + R · C · Z(turn) · (p − rest)
    // where C maps the descriptor's Z-up into the BVH's Y-up — (x, y, z) → (x, z, −y) — and
    // `rest` is the bone's own bind position. `retarget_rig` yaws a rest that faced the
    // wrong way (a VRM's +Y) so the take's OFFSET chain itself is turned about the vertical;
    // the descriptor's rig.bin keeps the original frame, so the turn `characterYawTurn`
    // measured has to ride into the skin too — `Z(turn)` is that rotation about the
    // descriptor's vertical. Verified against the take itself: applying this to a bone's
    // child put the child exactly where the take puts it, for all 98 chains; with no yaw
    // the term is the identity and the columns below reduce to R · C.
    const rest = rig.restPositions;
    const bones = rest.length / 3;
    const skin = new Float32Array(bones * 12);
    const yaw = characterYawTurn(character);
    const yawC = Math.cos(yaw);
    const yawS = Math.sin(yaw);
    for (let bone = 0; bone < bones; bone += 1) {
      const w = world[Math.min(bone, world.length - 1)] || world[0];
      const at = bone * 12;
      // R · C · Z(turn), row by row: C sends descriptor x to take x, −z to take y, y to
      // take z; the turn rotates the descriptor's horizontal plane before that.
      skin[at] = yawC * w[0] - yawS * w[2];
      skin[at + 1] = -yawS * w[0] - yawC * w[2];
      skin[at + 2] = w[1];
      skin[at + 4] = yawC * w[4] - yawS * w[6];
      skin[at + 5] = -yawS * w[4] - yawC * w[6];
      skin[at + 6] = w[5];
      skin[at + 8] = yawC * w[8] - yawS * w[10];
      skin[at + 9] = -yawS * w[8] - yawC * w[10];
      skin[at + 10] = w[9];
      // The translation carries pose − M · rest, so the bone's own bind point lands on it.
      const rx = rest[bone * 3];
      const ry = rest[bone * 3 + 1];
      const rz = rest[bone * 3 + 2];
      skin[at + 3] = w[3] - (skin[at] * rx + skin[at + 1] * ry + skin[at + 2] * rz);
      skin[at + 7] = w[7] - (skin[at + 4] * rx + skin[at + 5] * ry + skin[at + 6] * rz);
      skin[at + 11] = w[11] - (skin[at + 8] * rx + skin[at + 9] * ry + skin[at + 10] * rz);
    }
    const pieces = [];
    let triangles = 0;
    for (const mesh of rig.meshes) {
      const count = mesh.positions.length / 3;
      const placed = new Float32Array(count * 3);
      const entries = mesh.weights.length;
      for (let entry = 0; entry < entries; entry += 1) {
        const weight = mesh.weights[entry];
        if (!(weight > 0)) continue;
        const vertex = mesh.pairs[entry * 2];
        const bone = mesh.pairs[entry * 2 + 1];
        const at = bone * 12;
        const x = mesh.positions[vertex * 3];
        const y = mesh.positions[vertex * 3 + 1];
        const z = mesh.positions[vertex * 3 + 2];
        placed[vertex * 3] += weight * (skin[at] * x + skin[at + 1] * y + skin[at + 2] * z +
                                        skin[at + 3]);
        placed[vertex * 3 + 1] += weight * (skin[at + 4] * x + skin[at + 5] * y +
                                            skin[at + 6] * z + skin[at + 7]);
        placed[vertex * 3 + 2] += weight * (skin[at + 8] * x + skin[at + 9] * y +
                                            skin[at + 10] * z + skin[at + 11]);
      }
      pieces.push({placed, indices: mesh.indices});
      triangles += mesh.indices.length / 3;
    }
    const data = new Float32Array(triangles * 3 * 6);
    let cursor = 0;
    for (const piece of pieces) {
      const placed = piece.placed;
      const faces = piece.indices;
      const normals = new Float32Array(placed.length);
      for (let face = 0; face + 2 < faces.length; face += 3) {
        const a = faces[face] * 3;
        const b = faces[face + 1] * 3;
        const c = faces[face + 2] * 3;
        const ux = placed[b] - placed[a];
        const uy = placed[b + 1] - placed[a + 1];
        const uz = placed[b + 2] - placed[a + 2];
        const vx = placed[c] - placed[a];
        const vy = placed[c + 1] - placed[a + 1];
        const vz = placed[c + 2] - placed[a + 2];
        const nx = uy * vz - uz * vy;
        const ny = uz * vx - ux * vz;
        const nz = ux * vy - uy * vx;
        for (const vertex of [a, b, c]) {
          normals[vertex] += nx;
          normals[vertex + 1] += ny;
          normals[vertex + 2] += nz;
        }
      }
      for (let face = 0; face < faces.length; face += 1) {
        const vertex = faces[face] * 3;
        data[cursor] = placed[vertex] + shift[0];
        data[cursor + 1] = placed[vertex + 1] + shift[1];
        data[cursor + 2] = placed[vertex + 2] + shift[2];
        const nx = normals[vertex];
        const ny = normals[vertex + 1];
        const nz = normals[vertex + 2];
        const length = Math.hypot(nx, ny, nz) || 1;
        data[cursor + 3] = nx / length;
        data[cursor + 4] = ny / length;
        data[cursor + 5] = nz / length;
        cursor += 6;
      }
    }
    character.surface = data;
    character.surfaceFrame = frame;
    return data;
  }

  function drawCharacterSurface(mvp, character, frame, shift) {
    const data = buildCharacterSurface(character, frame, shift);
    if (!data || !data.length) return false;
    gl.useProgram(lit.program);
    gl.uniformMatrix4fv(lit.un.uMvp, false, new Float32Array(mvp));
    gl.uniform3fv(lit.un.uColor, new Float32Array(COLOURS.characterBody));
    gl.bindBuffer(gl.ARRAY_BUFFER, litBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(lit.at.aPosition);
    gl.vertexAttribPointer(lit.at.aPosition, 3, gl.FLOAT, false, 24, 0);
    gl.enableVertexAttribArray(lit.at.aNormal);
    gl.vertexAttribPointer(lit.at.aNormal, 3, gl.FLOAT, false, 24, 12);
    gl.enable(gl.DEPTH_TEST);
    gl.depthMask(true);
    gl.depthFunc(gl.LESS);
    // No culling, exactly like the body's pass: an imported mesh has no guaranteed winding,
    // and a skirt or a sleeve drawn inside-out is a hole rather than a surface.
    gl.disable(gl.CULL_FACE);
    gl.disable(gl.BLEND);
    gl.drawArrays(gl.TRIANGLES, 0, data.length / 6);
    state.surfaceBufferCount = data.length / 6;
    return true;
  }

  // A frame of the character's baked surface, turned into triangles with normals. The file
  // holds positions only, like the body's, so the normals are rebuilt here the same way.
  function buildCharacterBaked(character, shift) {
    const baked = character.baked;
    if (!baked || !baked.data || !character.mesh) return null;
    // Keyed by the frame number: the page hands over a view into the whole surface, and
    // scrubbing back over a frame should not rebuild thirty thousand normals again.
    const cache = character.litCache || (character.litCache = new Map());
    const cached = cache.get(baked.frame);
    if (cached) return cached;
    const vertices = characterFrameVertices(character, baked);
    const faces = character.mesh.faces;
    const normals = new Float32Array(vertices.length);
    for (let face = 0; face + 2 < faces.length; face += 3) {
      const a = faces[face] * 3;
      const b = faces[face + 1] * 3;
      const c = faces[face + 2] * 3;
      const ux = vertices[b] - vertices[a];
      const uy = vertices[b + 1] - vertices[a + 1];
      const uz = vertices[b + 2] - vertices[a + 2];
      const vx = vertices[c] - vertices[a];
      const vy = vertices[c + 1] - vertices[a + 1];
      const vz = vertices[c + 2] - vertices[a + 2];
      const nx = uy * vz - uz * vy;
      const ny = uz * vx - ux * vz;
      const nz = ux * vy - uy * vx;
      for (const vertex of [a, b, c]) {
        normals[vertex] += nx;
        normals[vertex + 1] += ny;
        normals[vertex + 2] += nz;
      }
    }
    const data = new Float32Array(faces.length * 6);
    for (let index = 0; index < faces.length; index += 1) {
      const vertex = faces[index] * 3;
      const offset = index * 6;
      data[offset] = vertices[vertex] + shift[0];
      data[offset + 1] = vertices[vertex + 1] + shift[1];
      data[offset + 2] = vertices[vertex + 2] + shift[2];
      const nx = normals[vertex];
      const ny = normals[vertex + 1];
      const nz = normals[vertex + 2];
      const length = Math.hypot(nx, ny, nz) || 1;
      data[offset + 3] = nx / length;
      data[offset + 4] = ny / length;
      data[offset + 5] = nz / length;
    }
    cache.set(baked.frame, data);
    while (cache.size > 8) cache.delete(cache.keys().next().value);
    return data;
  }

  // The same soup, with the model's own texture coordinates and a material per triangle.
  // Flat shading: the normal of each corner is its triangle's, which is what a skin with no
  // smoothing groups looks like and costs one cross product per triangle.
  function buildCharacterTextured(character, shift) {
    const baked = character.baked;
    if (!baked || !baked.data || !character.mesh) return null;
    const uv = character.uv;
    const material = character.material;
    if (!uv || !material || !uv.length || !material.length) return null;
    const cache = character.texturedCache || (character.texturedCache = new Map());
    const cached = cache.get(baked.frame);
    if (cached) return cached;
    const vertices = characterFrameVertices(character, baked);
    const faces = character.mesh.faces;
    // One contiguous run per material, in triangle order: the material stream arrives per
    // triangle and is written in the same order as the faces.
    if (!character.texturedRanges) {
      const ranges = [];
      let first = 0;
      for (let triangle = 0; triangle < material.length; triangle += 1) {
        const next = triangle + 1 < material.length ? material[triangle + 1] : -1;
        if (next !== material[triangle]) {
          ranges.push({material: material[triangle], start: first * 3,
                       count: (triangle + 1 - first) * 3});
          first = triangle + 1;
        }
      }
      character.texturedRanges = ranges;
    }
    const data = new Float32Array(faces.length * 8);
    for (let triangle = 0; triangle * 3 + 2 < faces.length; triangle += 1) {
      const a = faces[triangle * 3];
      const b = faces[triangle * 3 + 1];
      const c = faces[triangle * 3 + 2];
      const ax = vertices[a * 3], ay = vertices[a * 3 + 1], az = vertices[a * 3 + 2];
      const bx = vertices[b * 3], by = vertices[b * 3 + 1], bz = vertices[b * 3 + 2];
      const cx = vertices[c * 3], cy = vertices[c * 3 + 1], cz = vertices[c * 3 + 2];
      const ux = bx - ax, uy = by - ay, uz = bz - az;
      const vx = cx - ax, vy = cy - ay, vz = cz - az;
      let nx = uy * vz - uz * vy;
      let ny = uz * vx - ux * vz;
      let nz = ux * vy - uy * vx;
      const length = Math.hypot(nx, ny, nz) || 1;
      nx /= length; ny /= length; nz /= length;
      for (let corner = 0; corner < 3; corner += 1) {
        const vertex = faces[triangle * 3 + corner];
        const at = (triangle * 3 + corner) * 8;
        data[at] = vertices[vertex * 3] + shift[0];
        data[at + 1] = vertices[vertex * 3 + 1] + shift[1];
        data[at + 2] = vertices[vertex * 3 + 2] + shift[2];
        data[at + 3] = nx;
        data[at + 4] = ny;
        data[at + 5] = nz;
        data[at + 6] = uv[vertex * 2];
        data[at + 7] = uv[vertex * 2 + 1];
      }
    }
    const built = {data, ranges: character.texturedRanges};
    cache.set(baked.frame, built);
    while (cache.size > 8) cache.delete(cache.keys().next().value);
    return built;
  }

  function drawCharacterTextured(mvp, character, shift) {
    const built = buildCharacterTextured(character, shift);
    if (!built || !built.data.length) return false;
    gl.useProgram(textured.program);
    gl.uniformMatrix4fv(textured.un.uMvp, false, new Float32Array(mvp));
    gl.uniform3fv(textured.un.uTint, new Float32Array([1, 1, 1]));
    gl.activeTexture(gl.TEXTURE0);
    gl.bindBuffer(gl.ARRAY_BUFFER, texturedBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, built.data, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(textured.at.aPosition);
    gl.vertexAttribPointer(textured.at.aPosition, 3, gl.FLOAT, false, 32, 0);
    gl.enableVertexAttribArray(textured.at.aNormal);
    gl.vertexAttribPointer(textured.at.aNormal, 3, gl.FLOAT, false, 32, 12);
    gl.enableVertexAttribArray(textured.at.aUv);
    gl.vertexAttribPointer(textured.at.aUv, 2, gl.FLOAT, false, 32, 24);
    gl.enable(gl.DEPTH_TEST);
    gl.depthMask(true);
    gl.depthFunc(gl.LESS);
    gl.disable(gl.CULL_FACE);
    gl.disable(gl.BLEND);
    for (const range of built.ranges) {
      const handle = character.textureHandles && character.textureHandles[range.material];
      gl.bindTexture(gl.TEXTURE_2D, handle || whiteTexture);
      gl.drawArrays(gl.TRIANGLES, range.start, range.count);
    }
    state.surfaceBufferCount = built.data.length / 8;
    return true;
  }

  function drawCharacterBaked(mvp, character, shift) {
    const data = buildCharacterBaked(character, shift);
    if (!data || !data.length) return false;
    gl.useProgram(lit.program);
    gl.uniformMatrix4fv(lit.un.uMvp, false, new Float32Array(mvp));
    gl.uniform3fv(lit.un.uColor, new Float32Array(COLOURS.characterBody));
    gl.bindBuffer(gl.ARRAY_BUFFER, litBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(lit.at.aPosition);
    gl.vertexAttribPointer(lit.at.aPosition, 3, gl.FLOAT, false, 24, 0);
    gl.enableVertexAttribArray(lit.at.aNormal);
    gl.vertexAttribPointer(lit.at.aNormal, 3, gl.FLOAT, false, 24, 12);
    gl.enable(gl.DEPTH_TEST);
    gl.depthMask(true);
    gl.depthFunc(gl.LESS);
    // No culling, exactly like the body's pass: an imported mesh has no guaranteed winding,
    // and a skirt or a sleeve drawn inside-out is a hole rather than a surface.
    gl.disable(gl.CULL_FACE);
    gl.disable(gl.BLEND);
    gl.drawArrays(gl.TRIANGLES, 0, data.length / 6);
    state.surfaceBufferCount = data.length / 6;
    return true;
  }

  // --- 2D layer --------------------------------------------------------------
  function overlayContext() {
    if (!labels) return null;
    const ratio = window.devicePixelRatio || 1;
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    const pixelsW = Math.max(1, Math.round(width * ratio));
    const pixelsH = Math.max(1, Math.round(height * ratio));
    if (labels.width !== pixelsW || labels.height !== pixelsH) {
      labels.width = pixelsW;
      labels.height = pixelsH;
      labels.style.width = `${width}px`;
      labels.style.height = `${height}px`;
    }
    const context = labels.getContext("2d");
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, width, height);
    return context;
  }

  function drawBadge(context, text, anchorPoints) {
    const projected = project(anchorPoints);
    let left = Infinity, top = Infinity, right = -Infinity, bottom = -Infinity;
    const depths = [];
    for (const point of projected) {
      if (point[2] <= NEAR || !Number.isFinite(point[0]) || !Number.isFinite(point[1])) continue;
      left = Math.min(left, point[0]);
      right = Math.max(right, point[0]);
      top = Math.min(top, point[1]);
      bottom = Math.max(bottom, point[1]);
      depths.push(point[2]);
    }
    if (!depths.length || right < 0 || left > canvas.clientWidth ||
        bottom < 0 || top > canvas.clientHeight) return false;
    depths.sort((a, b) => a - b);
    const median = depths[Math.floor(depths.length / 2)] || 1;
    const pad = Math.min(80, (focalLength() * 0.11) / median);
    left -= pad;
    right += pad;
    top -= pad;
    const width = canvas.clientWidth;
    context.font = "600 14px Segoe UI, system-ui, sans-serif";
    const textWidth = Math.min(width - 16, context.measureText(text).width + 20);
    const height = 20;
    let x = Math.max(8, Math.min(width - textWidth - 8, (left + right) / 2 - textWidth / 2));
    let y = Math.max(30, Math.min(canvas.clientHeight - 60, top - height - 8));
    // Keep badges off each other and away from the axis gizmo.
    for (const taken of state.badgeRects) {
      if (x < taken[0] + taken[2] + 6 && x + textWidth + 6 > taken[0] &&
          y < taken[1] + taken[3] + 4 && y + height + 4 > taken[1]) {
        y = taken[1] - height - 6;
      }
    }
    x = Math.max(8, x);
    y = Math.max(30, y);
    if (x + textWidth > width - 100 && y < 116) y = 120;
    context.fillStyle = COLOURS.badge;
    context.strokeStyle = COLOURS.badgeEdge;
    context.lineWidth = 1;
    context.beginPath();
    context.roundRect ? context.roundRect(x, y, textWidth, height, 5)
                      : context.rect(x, y, textWidth, height);
    context.fill();
    context.stroke();
    context.fillStyle = COLOURS.badgeText;
    context.textAlign = "center";
    context.textBaseline = "middle";
    context.fillText(text, x + textWidth / 2, y + height / 2 + 0.5, textWidth - 20);
    context.textAlign = "left";
    context.textBaseline = "alphabetic";
    state.badgeRects.push([x, y, textWidth, height]);
    return true;
  }

  function drawGizmo(context) {
    const width = canvas.clientWidth;
    const origin = [width - 56, 58];
    const { basis } = camera();
    context.save();
    context.beginPath();
    context.arc(origin[0], origin[1], 45, 0, Math.PI * 2);
    context.fillStyle = "rgba(40,40,40,0.63)";
    context.fill();
    const axes = [
      {axis: 0, colour: "#db6375", letter: "X", positive: "Right", negative: "Left"},
      {axis: 1, colour: "#91bb51", letter: "Y", positive: "Top", negative: "Bottom"},
      {axis: 2, colour: "#5795de", letter: "Z", positive: "Back", negative: "Front"},
    ];
    const endpoints = [];
    for (const entry of axes) {
      for (const sign of [1, -1]) {
        const end = [origin[0] + basis[0][entry.axis] * 31 * sign,
                     origin[1] - basis[1][entry.axis] * 31 * sign];
        endpoints.push({ depth: basis[2][entry.axis] * sign, end, entry, sign });
      }
    }
    endpoints.sort((a, b) => b.depth - a.depth);
    state.gizmo = [];
    for (const { end, entry, sign } of endpoints) {
      context.strokeStyle = entry.colour;
      context.globalAlpha = sign < 0 ? 0.55 : 1;
      context.lineWidth = 1.6;
      context.beginPath();
      context.moveTo(origin[0], origin[1]);
      context.lineTo(end[0], end[1]);
      context.stroke();
      context.fillStyle = entry.colour;
      context.beginPath();
      context.arc(end[0], end[1], 8, 0, Math.PI * 2);
      context.fill();
      if (sign > 0) {
        context.fillStyle = "#171717";
        context.font = "600 10px Segoe UI, system-ui, sans-serif";
        context.textAlign = "center";
        context.textBaseline = "middle";
        context.fillText(entry.letter, end[0], end[1] + 0.5);
        context.textAlign = "left";
        context.textBaseline = "alphabetic";
      }
      state.gizmo.push([end[0], end[1], sign > 0 ? entry.positive : entry.negative]);
    }
    context.globalAlpha = 1;
    context.restore();
  }

  function drawHud(context) {
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    context.font = "13px Segoe UI, system-ui, sans-serif";
    context.fillStyle = COLOURS.hud;
    const name = state.view === "camera" ? "Camera Preview" :
      state.view === "perspective" ? "User Perspective" :
      `${state.view.charAt(0).toUpperCase()}${state.view.slice(1)} Perspective`;
    context.fillText(name, 18, 23);
    const parsed = state.parsed;
    if (!parsed || !parsed.frames.length) {
      // The workspace owns a translated empty state over this canvas; only the
      // standalone page needs the viewport to say it itself.
      if (!state.emptyHint) return;
      context.fillStyle = "#bcbcbc";
      context.textAlign = "center";
      context.fillText("No motion loaded", width / 2, height / 2 - 12);
      context.font = "12px Segoe UI, system-ui, sans-serif";
      context.fillText("Reconstruct a motion or open a project", width / 2, height / 2 + 10);
      context.textAlign = "left";
      return;
    }
    context.font = "12px Segoe UI, system-ui, sans-serif";
    context.fillStyle = COLOURS.hudDim;
    const frame = Math.min(state.frame, parsed.frames.length - 1);
    context.fillText(`Frame ${frame + 1} / ${parsed.frames.length}`, 18, 44);
    const root = state.jointPoints ? state.jointPoints[0] : null;
    if (root)
      context.fillText(`X ${root[0] >= 0 ? "+" : ""}${root[0].toFixed(2)}   ` +
                       `Z ${root[2] >= 0 ? "+" : ""}${root[2].toFixed(2)} m`, 18, 64);

    // Correction floor readout, bottom left.
    if (state.overlays.correctionFloor && state.floor !== null) {
      // Same two lines as the original: the height with its relation to the grid
      // and whether it was automatic, then what the correction state is.
      const relation = Math.abs(state.floor) < 0.0005 ? "at grid" :
        `${(Math.abs(state.floor) * 100).toFixed(1)} cm ` +
        `${state.floor > 0 ? "above grid" : "below grid"}`;
      const mode = state.floorAuto ? "Auto" : "Manual";
      context.font = "12px Segoe UI, system-ui, sans-serif";
      context.fillStyle = "#e8b66b";
      context.fillText(`Correction floor  Y ${state.floor >= 0 ? "+" : ""}` +
                       `${state.floor.toFixed(3)} m | ${relation} | ${mode}`, 15, height - 84);
      context.fillText(state.correctionEnabled ? "Applied correction floor"
                                               : "Correction off | Reference plane only",
                       15, height - 65);
    }
    context.font = "11px Segoe UI, system-ui, sans-serif";
    context.fillStyle = COLOURS.hudFaint;
    context.fillText("LMB: Orbit  |  MMB / RMB: Pan  |  Wheel: Zoom  |  Double-click: Frame",
                     15, height - 43);
    context.fillStyle = COLOURS.hudLegend;
    context.textAlign = "right";
    context.fillText("Grid Y +0.000 m | 20 m | 0.25 / 1 m | Y up", width - 15, height - 26);
    context.textAlign = "left";
    if (state.warnings) {
      context.fillStyle = COLOURS.warn;
      context.font = "12px Segoe UI, system-ui, sans-serif";
      context.fillText(state.warnings, 18, 92);
    }
  }

  function drawOverlay() {
    const context = overlayContext();
    if (!context) return;
    state.badgeRects = [];
    drawHud(context);
    if (state.overlays.names && (state.meshPresented || state.avatarBoxes > 0)) {
      for (const badge of state.actorBadges || [])
        drawBadge(context, badge.name,
                  badge.joints.slice(0, 22).concat([badge.joints[0]]));
    }
    if (state.faceScreen) drawFaceScreen(context);
    if (state.overlays.gnmPoints && state.gnmScreen) drawGnmPointsScreen(context);
    drawGizmo(context);
  }

  // The tracked face on the head: the contour sets solid, the rest of the 478 points as a
  // sparse dot cloud, so the expression reads without turning the head into a green mask.
  function drawFaceScreen(context) {
    const screen = state.faceScreen;
    const mesh = window.RGB && window.RGB.FaceMesh;
    if (!screen || !mesh) return;
    const contours = mesh.contours;
    context.strokeStyle = "rgba(198, 255, 216, 0.95)";
    context.lineWidth = 1.3;
    context.beginPath();
    for (let pair = 0; pair < contours.length; pair += 2) {
      const a = screen[contours[pair]];
      const b = screen[contours[pair + 1]];
      if (!a || !b || a[2] <= 0 || b[2] <= 0) continue;
      context.moveTo(a[0], a[1]);
      context.lineTo(b[0], b[1]);
    }
    context.stroke();
    context.fillStyle = "rgba(120, 255, 170, 0.55)";
    for (let index = 0; index < screen.length; index += 6) {
      const point = screen[index];
      if (!point || point[2] <= 0) continue;
      context.fillRect(point[0] - 1, point[1] - 1, 2, 2);
    }
  }

  // GNM sample points projected from the head (the 729 GLR landmark vertices).
  function drawGnmPointsScreen(context) {
    const screen = state.gnmScreen;
    context.fillStyle = "rgba(255, 196, 92, 0.95)";
    for (let index = 0; index < screen.length; index += 1) {
      const point = screen[index];
      if (!point || point[2] <= 0) continue;
      context.fillRect(point[0] - 1.5, point[1] - 1.5, 3, 3);
    }
  }

  // --- the frame -------------------------------------------------------------
  function draw() {
    if (!gl || !flat) return 0;
    const ratio = window.devicePixelRatio || 1;
    const width = Math.max(1, Math.round(canvas.clientWidth * ratio));
    const height = Math.max(1, Math.round(canvas.clientHeight * ratio));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    gl.viewport(0, 0, width, height);
    gl.clearColor(COLOURS.background[0], COLOURS.background[1], COLOURS.background[2], 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    drawCamera = null;
    const mvp = cameraMatrix(width, height);

    const parsed = state.parsed;
    let world = null;
    let joints = null;
    if (parsed && parsed.frames.length) {
      const frame = Math.min(state.frame, parsed.frames.length - 1);
      world = view.poseAt(parsed, frame);
      joints = world.map((matrix) => view.position(matrix));
      // The face overlay is projected here, where the posed head is at hand; `drawOverlay`
      // then only strokes it.
      const faceWorld = state.overlays.face ? facePointsOnHead(parsed, joints, frame) : null;
      state.faceScreen = faceWorld ? project(faceWorld) : null;
    } else {
      state.faceScreen = null;
    }

    // Every checked actor is posed for this frame; the active one also owns the
    // HUD, the contact discs and the facing arrow.
    const actors = [];
    // A selected character stands in for the motion's body: the body and its skeleton are the
    // default model, and showing them under the character is what makes the pair unreadable.
    const hasCharacter = Boolean(state.character && state.character.parsed &&
                                 state.character.parsed.frames.length);
    if (parsed && parsed.frames.length && !hasCharacter)
      actors.push({parsed, world, joints, surface: state.surface, colour: state.bodyColor,
                   primary: true});
    for (const other of state.others) {
      const otherParsed = other.parsed;
      if (!otherParsed || !otherParsed.frames.length) continue;
      const otherFrame = Math.min(state.frame, otherParsed.frames.length - 1);
      const otherWorld = view.poseAt(otherParsed, otherFrame);
      actors.push({parsed: otherParsed, world: otherWorld,
                   joints: otherWorld.map((matrix) => view.position(matrix)),
                   surface: other.surface, colour: other.colour || [0.71, 0.71, 0.71],
                   name: other.name, slot: other.slot, primary: false});
    }
    // The imported character's retargeted take. `retarget_rig` writes one frame per motion
    // frame, so the scene's frame indexes it directly; the clamp keeps an older take (a
    // different length) from running off its end.
    //
    // The take scales the root's travel by the leg-length ratio, the reference's rule, so its
    // path is shorter than the source's and the character would walk a metre behind the person
    // it came from. The preview anchors the character's root on the actor's: the pose, and the
    // motion inside it, are the take's; only the starting point is borrowed. The exported file
    // is untouched by this.
    if (state.character && state.character.parsed && state.character.parsed.frames.length) {
      const characterParsed = state.character.parsed;
      const characterFrame = Math.min(state.frame, characterParsed.frames.length - 1);
      const characterWorld = view.poseAt(characterParsed, characterFrame);
      const characterRoot = view.position(characterWorld[0]);
      // Horizontally the character is anchored over the actor's root; vertically it stands on
      // the same floor, which is where the two rigs differ in origin (the character's root is
      // at its floor, the motion's is the pelvis).
      const shift = [0, 0, 0];
      let characterLow = Infinity;
      for (const matrix of characterWorld) characterLow = Math.min(characterLow,
                                                                  view.position(matrix)[1]);
      if (joints && joints.length) {
        const anchor = joints[0];
        let motionLow = Infinity;
        for (const point of joints) motionLow = Math.min(motionLow, point[1]);
        shift[0] = anchor[0] - characterRoot[0];
        shift[2] = anchor[2] - characterRoot[2];
        // The soles set the height, not the ankles: the body's own surface and the character's
        // baked one are both in hand, and comparing them puts the character on the same floor
        // as the body instead of two or three centimetres into it.
        const characterLowVertex = characterSole(state.character);
        const bodyLowVertex = bodySole();
        shift[1] = characterLowVertex !== null && bodyLowVertex !== null
          ? bodyLowVertex - characterLowVertex
          : motionLow - characterLow;
      }
      const placed = characterWorld.map((matrix) => {
        const moved = matrix.slice();
        moved[3] += shift[0];
        moved[7] += shift[1];
        moved[11] += shift[2];
        return moved;
      });
      const mapped = state.character.mapped;
      const keep = state.hideUnmapped && mapped && mapped.size
        ? (joint) => mapped.has(characterParsed.joints[joint].name)
        : null;
      state.characterShift = shift;
      actors.push({parsed: characterParsed, world: placed,
                   joints: placed.map((matrix) => view.position(matrix)),
                   surface: null, colour: COLOURS.characterBone, keep,
                   name: state.character.name, primary: false, character: true});
    }

    // Everything under the actor is painted first, like the original's painter
    // pass: the mesh then covers whatever is behind it.
    resetSinks();
    drawGrid();
    drawCorrectionFloor();
    drawPath();
    drawCameras();
    for (const actor of actors) if (actor.joints) drawShadows(actor.joints);
    if (joints) {
      drawContactDiscs(parsed, world, joints);
      drawArrow(parsed, world, joints);
    }
    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    if (shadowSink.positions.length) {
      gl.useProgram(shadow.program);
      gl.uniformMatrix4fv(shadow.un.uMvp, false, new Float32Array(mvp));
      drawShadowsPass(shadowSink.positions.length / 3);
    }
    if (flatSink.positions.length) {
      gl.useProgram(flat.program);
      gl.uniformMatrix4fv(flat.un.uMvp, false, new Float32Array(mvp));
      uploadAndDrawFlat(flat, flatSink.positions.length / 3, gl.TRIANGLES);
    }
    state.stats = {
      flat: flatSink.positions.length / 3,
      shadow: shadowSink.positions.length / 3,
      ankles: (state.jointMap ? state.jointMap.ankles.join(",") : "-") +
              "/" + (state.jointMap ? state.jointMap.toes.join(",") : "-"),
      bones: 0,
      mesh: 0,
    };
    gl.disable(gl.BLEND);

    state.meshPresented = false;
    for (const actor of actors) {
      const drawn = drawMeshFor(mvp, actor.surface, actor.colour);
      if (drawn && actor.primary) state.meshPresented = true;
    }
    // The character's own skinning, drawn after the motion's surfaces: it is the model the
    // operator selected, so it has to win the depth test against anything left behind.
    // The character's surface. A bake beside the take is streamed a frame at a time — the
    // same shape the body's vertices come in — and only a character without one is skinned
    // here, which costs about 45 ms a frame.
    if (hasCharacter && state.character.baked && state.character.baked.data) {
      const shift = state.characterShift || [0, 0, 0];
      const drew = state.characterTextured && state.character.textureHandles &&
                   state.character.textureHandles.length
        ? drawCharacterTextured(mvp, state.character, shift)
        : false;
      if (!drew) drawCharacterBaked(mvp, state.character, shift);
      state.meshPresented = true;
    } else if (hasCharacter && state.character.rig) {
      drawCharacterSurface(mvp, state.character, state.frame,
                           state.characterShift || [0, 0, 0]);
      state.meshPresented = true;
    }
    // GNM head preview (mesh) and its sample points (projected for the 2-D layer).
    state.gnmScreen = null;
    {
      const gnmMesh = state.gnmMesh;
      let gnmFrame = state.frame;
      let gnmVertices = gnmMesh ? state.gnmFrames.get(gnmFrame) : null;
      // During playback the exact frame's vertices may still be on their way from the
      // server: hold the nearest cached frame instead of dropping the head for a frame.
      if (gnmMesh && !gnmVertices && state.gnmFrames.size) {
        let bestFrame = -1;
        let bestDistance = 17;
        for (const key of state.gnmFrames.keys()) {
          const distance = Math.abs(key - gnmFrame);
          if (distance < bestDistance) {
            bestDistance = distance;
            bestFrame = key;
          }
        }
        if (bestFrame >= 0) {
          gnmFrame = bestFrame;
          gnmVertices = state.gnmFrames.get(bestFrame);
        }
      }
      if (gnmMesh && gnmVertices &&
          (state.overlays.gnmHead || state.overlays.gnmPoints)) {
        const placement = gnmPlacement(parsed, joints);
        let world = null;
        if (state.overlays.gnmHead) {
          const cached = state.gnmLitCache;
          const fresh = cached && cached.frame === gnmFrame && cached.mesh === gnmMesh &&
                        cached.source === gnmVertices;
          if (!fresh) {
            world = gnmWorldVertices(gnmVertices, placement);
            state.gnmLitCache = {frame: gnmFrame, mesh: gnmMesh,
                                 source: gnmVertices,
                                 data: buildGnmLitWorld(world, gnmMesh)};
          }
          drawGnmHeadLit(mvp, state.gnmLitCache.data);
          state.stats.gnm = state.gnmLitCache.data.length / 6;
        }
        if (state.overlays.gnmPoints) {
          if (!world) world = gnmWorldVertices(gnmVertices, placement);
          const marks = [];
          for (let index = 0; index < gnmMesh.landmarks.length; index += 1) {
            const vertex = gnmMesh.landmarks[index] * 3;
            marks.push([world[vertex], world[vertex + 1], world[vertex + 2]]);
          }
          state.gnmScreen = project(marks);
        }
      }
    }
    // Every visible actor keeps its name above the mesh, like the reference.
    state.actorBadges = actors.map((actor) => ({
      name: actor.primary ? state.actorName : actor.name,
      joints: actor.joints,
    })).filter((entry) => entry.name && entry.joints && entry.joints.length);
    // No exported surface: the reference showed a posed cuboid rig instead of an
    // empty viewport, so the motion is still readable.
    state.avatarBoxes = 0;
    if (!state.meshPresented && !hasCharacter && parsed && parsed.frames.length && joints) {
      const rig = avatarRig(parsed);
      const groups = [[], [], []];
      buildAvatarBoxes(rig, joints, groups);
      const colours = [AVATAR_COLOURS.body, AVATAR_COLOURS.left, AVATAR_COLOURS.right];
      gl.enable(gl.DEPTH_TEST);
      gl.depthMask(true);
      gl.depthFunc(gl.LESS);
      gl.disable(gl.CULL_FACE);
      gl.disable(gl.BLEND);
      gl.useProgram(lit.program);
      gl.uniformMatrix4fv(lit.un.uMvp, false, new Float32Array(mvp));
      for (let group = 0; group < groups.length; group += 1) {
        if (!groups[group].length) continue;
        litSink.positions.length = 0;
        litSink.normals.length = 0;
        for (const [from, to, width, depth] of groups[group])
          pushAvatarBox(from, to, width, depth);
        gl.uniform3fv(lit.un.uColor, new Float32Array(colours[group]));
        drawLit(litSink.positions.length / 3);
        state.avatarBoxes += groups[group].length;
      }
    }
    if (state.overlays.bones && actors.length) {
      // Two passes: the motion's own skeleton in its colour, the imported character's in its
      // own, so a rig that lands twisted is visible as a rig and not as noise.
      const paintBones = (list, colour) => {
        if (!list.length) return;
        resetSinks();
        gl.useProgram(lit.program);
        gl.uniformMatrix4fv(lit.un.uMvp, false, new Float32Array(mvp));
        gl.uniform3fv(lit.un.uColor, new Float32Array(colour));
        for (const actor of list)
          buildBones(actor.parsed, actor.world, actor.joints, actor.keep);
        gl.clear(gl.DEPTH_BUFFER_BIT);
        gl.enable(gl.DEPTH_TEST);
        gl.depthMask(true);
        gl.depthFunc(gl.LESS);
        gl.disable(gl.CULL_FACE);
        gl.disable(gl.BLEND);
        state.boneCount = litSink.positions.length / 3;
        // The original offsets the bone faces so their edges never z-fight.
        gl.enable(gl.POLYGON_OFFSET_FILL);
        gl.polygonOffset(1, 1);
        drawLit(litSink.positions.length / 3);
        gl.disable(gl.POLYGON_OFFSET_FILL);
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.useProgram(flat.program);
        gl.uniformMatrix4fv(flat.un.uMvp, false, new Float32Array(mvp));
        uploadAndDrawFlat(flat, flatSink.positions.length / 3, gl.TRIANGLES);
        gl.disable(gl.BLEND);
      };
      paintBones(actors.filter((actor) => !actor.character), COLOURS.boneFill);
      paintBones(actors.filter((actor) => actor.character), COLOURS.characterBone);
    }

    if (joints) state.jointPoints = joints;
    // A project without an exported mesh still shows the bone overlay, but the
    // original told the operator why the body is missing instead of staying quiet.
    state.warnings = state.parsed && state.parsed.frames.length && !state.surface
      ? "Mesh data unavailable. Run Reconstruct 3D to rebuild it." : "";
    if (state.meshPresented) state.stats.mesh = state.surfaceBufferCount || 0;
    if (state.overlays.bones && state.boneCount) state.stats.bones = state.boneCount;
    drawOverlay();
    return width * height;
  }

  // The headless check reads the framebuffer back: a software-rendered page
  // cannot be judged from a screenshot.
  function selftestReport() {
    if (!gl) return "selftest: 0 lit pixels of 0";
    const width = canvas.width;
    const height = canvas.height;
    const pixels = new Uint8Array(width * height * 4);
    gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
    let lit = 0;
    for (let index = 0; index < pixels.length; index += 4)
      if (pixels[index] > 24 || pixels[index + 1] > 24 || pixels[index + 2] > 24) lit += 1;
    const stats = state.stats || {};
    const flags = Object.entries(state.overlays)
      .filter(([, on]) => on).map(([name]) => name.charAt(0)).join("");
    return `selftest: ${lit} lit pixels of ${width * height}` +
      ` flat=${stats.flat || 0} bones=${stats.bones || 0}` +
      ` shadow=${stats.shadow || 0} mesh=${stats.mesh || 0}` +
      ` avatar=${state.avatarBoxes || 0} cams=${state.cameraFrustums || 0}` +
      ` names=${(state.actorBadges || []).length}` +
      ` ankles=${stats.ankles || "-"}` +
      ` view=${state.view} on=${flags}`;
  }

  // --- input -----------------------------------------------------------------
  const VIEWS = {
    perspective: {yaw: -2.76, pitch: 0.2},
    front: {yaw: Math.PI, pitch: 0},
    back: {yaw: 0, pitch: 0},
    right: {yaw: Math.PI / 2, pitch: 0},
    left: {yaw: -Math.PI / 2, pitch: 0},
    top: {yaw: 0, pitch: Math.PI / 2 - 0.001},
    bottom: {yaw: 0, pitch: -Math.PI / 2 + 0.001},
  };

  let drag = null;

  function gizmoAt(x, y) {
    for (let index = state.gizmo.length - 1; index >= 0; index -= 1) {
      const [gx, gy, name] = state.gizmo[index];
      if (Math.abs(x - gx) + Math.abs(y - gy) <= 14) return name;
    }
    return null;
  }

  canvas.addEventListener("pointerdown", (event) => {
    const rect = canvas.getBoundingClientRect();
    const x = event.clientX - rect.left;
    const y = event.clientY - rect.top;
    const hit = gizmoAt(x, y);
    if (hit) {
      state.view = hit.toLowerCase();
      state.orbit.yaw = VIEWS[state.view].yaw;
      state.orbit.pitch = VIEWS[state.view].pitch;
      state.autoFit = false;
      if (typeof settings.onView === "function") settings.onView(state.view);
      draw();
      cameraChanged();
      return;
    }
    if (state.locked) return;
    drag = {
      x: event.clientX,
      y: event.clientY,
      pan: event.button !== 0 || event.shiftKey,
    };
    try { canvas.setPointerCapture(event.pointerId); } catch (problem) { /* optional */ }
  });

  canvas.addEventListener("pointermove", (event) => {
    if (!drag) {
      const rect = canvas.getBoundingClientRect();
      canvas.style.cursor = gizmoAt(event.clientX - rect.left, event.clientY - rect.top)
        ? "pointer" : "";
      return;
    }
    const deltaX = event.clientX - drag.x;
    const deltaY = event.clientY - drag.y;
    if (drag.pan) {
      const { basis } = camera();
      const span = (2 * state.orbit.distance * Math.tan(FOV / 2)) /
                   Math.max(1, canvas.clientHeight);
      const move = add(scale(basis[0], -deltaX * span), scale(basis[1], deltaY * span));
      state.pan = add(state.pan, move);
    } else {
      state.orbit.yaw -= deltaX * 0.008;
      state.orbit.pitch = Math.max(-1.45, Math.min(1.55, state.orbit.pitch + deltaY * 0.006));
      if (state.view !== "perspective") {
        state.view = "perspective";
        if (typeof settings.onView === "function") settings.onView("perspective");
      }
    }
    state.autoFit = false;
    drag.x = event.clientX;
    drag.y = event.clientY;
    draw();
  });

  const release = (event) => {
    drag = null;
    if (canvas.releasePointerCapture) {
      try { canvas.releasePointerCapture(event.pointerId); } catch (problem) { /* gone */ }
    }
  };
  canvas.addEventListener("pointerup", (event) => {
    const moved = drag !== null;
    release(event);
    if (moved) cameraChanged();
  });
  canvas.addEventListener("pointercancel", release);

  canvas.addEventListener("wheel", (event) => {
    event.preventDefault();
    if (state.locked) return;
    state.orbit.distance = Math.max(0.4, Math.min(80,
      state.orbit.distance * Math.exp((-event.deltaY / 120) * 0.12)));
    state.autoFit = false;
    draw();
    cameraChanged();
  }, { passive: false });

  canvas.addEventListener("dblclick", () => {
    if (state.locked) return;
    frameAll();
  });

  if (typeof ResizeObserver === "function") {
    let lastSize = "";
    new ResizeObserver(() => {
      // Drawing resizes the 2D layer, which can notify again; only a real change
      // in the stage box may refit, or the observer feeds itself.
      const size = `${canvas.clientWidth}x${canvas.clientHeight}`;
      if (size === lastSize) return;
      lastSize = size;
      if (state.autoFit) fitView();
      draw();
    }).observe(canvas);
  }

  function frameAll() {
    state.pan = [0, 0, 0];
    fitView();
    draw();
    cameraChanged();
  }

  // The page persists the camera per project, so every input that moves it says so.
  function cameraChanged() {
    if (typeof settings.onCamera === "function") settings.onCamera();
  }

  let drawQueued = false;
  function requestDraw() {
    if (drawQueued) return;
    drawQueued = true;
    const run = () => {
      drawQueued = false;
      draw();
    };
    if (typeof requestAnimationFrame === "function") requestAnimationFrame(run);
    else setTimeout(run, 16);
  }

  return {
    state,
    setMotion(parsed) {
      state.parsed = parsed;
      state.jointMap = resolveJoints(parsed);
      measure();
      fitView();
      requestDraw();
    },
    setSurface(surface) {
      state.surface = surface;
      state.surfaceOn = Boolean(surface);
      requestDraw();
    },
    setSurfaceVisible(on) {
      if (!state.surface) return;
      state.surfaceOn = Boolean(on);
      requestDraw();
    },
    surfaceVisible() { return state.surfaceOn; },
    // Off when the page draws its own translated empty state over the canvas.
    setEmptyHint(on) {
      state.emptyHint = Boolean(on);
      requestDraw();
    },
    // People other than the active one: their own motion and surface, drawn in
    // their own colour beside the actor the timeline edits.
    setOtherActors(list) {
      state.others = (list || []).filter((actor) => actor && actor.parsed);
      requestDraw();
    },
    // The character the project has selected: `{name, parsed, rig, mapped}` — its retargeted
    // take, the descriptor's skinning and the bone names its map filled — or null to show the
    // motion alone.
    setCharacter(character) {
      state.character = character && character.parsed ? character : null;
      if (state.character && gl) {
        // Decoded images in, GL handles out: the page does the decoding, this owns the objects.
        const images = state.character.textures || [];
        state.character.textureHandles = images.map((bitmap) =>
          bitmap ? uploadTexture(bitmap) : null);
      }
      requestDraw();
    },
    character() { return state.character; },
    setHideUnmapped(on) {
      state.hideUnmapped = Boolean(on);
      requestDraw();
    },
    setCharacterTextured(on) {
      state.characterTextured = Boolean(on);
      requestDraw();
    },
    // One frame of the character's baked surface as the timeline moves; the page holds the
    // cache and hands over positions for a frame it has.
    setCharacterFrame(frame, data) {
      if (!state.character) return;
      state.character.baked = {frame, data};
      requestDraw();
    },
    setCameras(doc) {
      state.cameras = doc || null;
      requestDraw();
    },
    // The face stage's tracked mesh (`{points}` of frames x 478 x 3 floats, clip pixels).
    setFace(track) {
      state.faceTrack = track || null;
      requestDraw();
    },
    hasFace() { return Boolean(state.faceTrack); },
    // GNM head preview: mesh {vertexCount, triangles, landmarks} and per-frame vertices.
    setGnmMesh(mesh) {
      state.gnmMesh = mesh || null;
      state.gnmFrames = new Map();
      state.gnmLitCache = null;
      state.gnmScreen = null;
      requestDraw();
    },
    setGnmFrame(frame, vertices) {
      if (!state.gnmMesh) return;
      state.gnmFrames.set(frame, vertices);
      while (state.gnmFrames.size > 64) {
        const oldest = state.gnmFrames.keys().next().value;
        if (oldest === frame) break;
        state.gnmFrames.delete(oldest);
      }
      state.gnmLitCache = null;
      requestDraw();
    },
    // GNM head overlay layout: right offset in head widths (default 1 = one head to the
    // right of the head bone) and a scale multiplier on the auto-matched head size.
    setGnmHeadLayout(layout) {
      if (!layout) return;
      if (Number.isFinite(layout.offset)) state.gnmHeadOffset = layout.offset;
      if (Number.isFinite(layout.scale) && layout.scale > 0) state.gnmHeadScale = layout.scale;
      state.gnmLitCache = null;
      requestDraw();
    },
    setContacts(doc) {
      state.contacts = doc || null;
      requestDraw();
    },
    setBodyColor(value) {
      const text = String(value || "").replace("#", "");
      if (text.length !== 6) return;
      const number = parseInt(text, 16);
      state.bodyColor = [((number >> 16) & 255) / 255, ((number >> 8) & 255) / 255,
                         (number & 255) / 255];
      requestDraw();
    },
    setActorName(name) {
      state.actorName = String(name || "");
      requestDraw();
    },
    setFrame(frame) {
      state.frame = Math.max(0, frame | 0);
      requestDraw();
    },
    setOverlay(name, on) {
      if (!(name in state.overlays)) return;
      const changed = state.overlays[name] !== Boolean(on);
      state.overlays[name] = Boolean(on);
      // Turning the follow on or off changes what the camera orbits, so the
      // original reframes; the other overlays only repaint.
      if (name === "followActor" && changed) frameAll();
      else requestDraw();
    },
    setFloor(value, options) {
      state.floor = Number.isFinite(value) ? value : null;
      const extra = options || {};
      state.floorAuto = extra.auto !== false;
      state.correctionEnabled = extra.enabled !== false;
      requestDraw();
    },
    setLocked(locked) { state.locked = Boolean(locked); },
    setView(name, fit) {
      // Camera Preview follows the track, so it has no fixed yaw or pitch.
      if (name === "camera") {
        if (!state.cameras) return false;
        state.view = "camera";
        requestDraw();
        cameraChanged();
        return true;
      }
      const preset = VIEWS[name];
      if (!preset) return false;
      state.view = name;
      state.orbit.yaw = preset.yaw;
      state.orbit.pitch = preset.pitch;
      if (fit === false) {
        state.autoFit = false;
        requestDraw();
        cameraChanged();
      } else {
        frameAll();
      }
      return true;
    },
    frameAll,
    // The page reads and restores the camera with the project.
    getCamera() {
      return {
        view: state.view,
        yaw: state.orbit.yaw,
        pitch: state.orbit.pitch,
        distance: state.orbit.distance,
        pan: state.pan.slice(),
      };
    },
    setCamera(view) {
      if (!view || typeof view !== "object") return;
      if (Number.isFinite(view.yaw)) state.orbit.yaw = view.yaw;
      if (Number.isFinite(view.pitch)) state.orbit.pitch = view.pitch;
      if (Number.isFinite(view.distance)) state.orbit.distance = view.distance;
      if (Array.isArray(view.pan) && view.pan.length === 3 && view.pan.every(Number.isFinite))
        state.pan = view.pan.slice();
      if (typeof view.view === "string" && view.view) state.view = view.view;
      state.autoFit = false;
      requestDraw();
    },
    draw,
    selftestReport,
    aspect: () => (canvas.clientHeight ? canvas.clientWidth / canvas.clientHeight : 1),
  };
};
