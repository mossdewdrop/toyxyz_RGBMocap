// One project's motion: the clock and the data the pages show.
//
// The BVH is the clock; the clip, the preview surface, the contact runs and the
// tracking boxes follow it. Nothing here touches the DOM, so the workspace and
// the standalone preview page share it.
window.RGB = window.RGB || {};

RGB.Motion = function (options) {
  "use strict";
  const settings = options || {};
  const view = window.BvhView;
  const projectId = settings.projectId || "";

  const state = {
    parsed: null,
    frame: 0,
    playing: false,
    rate: 1,
    contacts: null,
    tracking: null,
    cameras: null,
    surface: null,
    clipUrl: "",
  };
  const listeners = {frame: [], loaded: [], error: [], contacts: [], cameras: []};
  let accumulated = 0;
  let lastTime = 0;
  let raf = 0;
  let stopped = false;

  function on(event, handler) {
    if (!listeners[event]) return () => {};
    listeners[event].push(handler);
    return () => {
      const index = listeners[event].indexOf(handler);
      if (index >= 0) listeners[event].splice(index, 1);
    };
  }

  function emit(event, value) {
    for (const handler of listeners[event] || []) {
      try {
        handler(value);
      } catch (problem) {
        if (listeners.error) for (const report of listeners.error) report(problem);
      }
    }
  }

  function frameCount() {
    return state.parsed ? state.parsed.frames.length : 0;
  }

  function frameTime() {
    return state.parsed ? state.parsed.frameTime || 1 / 30 : 1 / 30;
  }

  function seek(frame) {
    const count = frameCount();
    if (!count) return;
    const wrapped = ((Math.round(frame) % count) + count) % count;
    state.frame = wrapped;
    emit("frame", wrapped);
  }

  function step(delta) {
    seek(state.frame + delta);
  }

  function tick(now) {
    if (state.playing && state.parsed) {
      if (!lastTime) lastTime = now;
      accumulated += ((now - lastTime) / 1000) * state.rate;
      lastTime = now;
      const stepTime = frameTime();
      while (accumulated >= stepTime) {
        accumulated -= stepTime;
        seek(state.frame + 1);
      }
    } else {
      lastTime = 0;
      accumulated = 0;
    }
    raf = requestAnimationFrame(tick);
  }

  function play() {
    if (!state.parsed || state.playing) return;
    state.playing = true;
    lastTime = 0;
    accumulated = 0;
    if (!raf) raf = requestAnimationFrame(tick);
  }

  function pause() {
    state.playing = false;
    lastTime = 0;
    accumulated = 0;
  }

  // Ends the playback loop for good: a Motion the page replaced must not keep
  // ticking, or its frames keep arriving after the project switched.
  function stop() {
    pause();
    stopped = true;
    if (raf) {
      cancelAnimationFrame(raf);
      raf = 0;
    }
  }

  function toggle() {
    if (state.playing) pause();
    else play();
    return state.playing;
  }

  function setRate(rate) {
    const value = Number(rate);
    if (!Number.isFinite(value) || value <= 0) return;
    state.rate = value;
  }

  function base() {
    return `/api/projects/${encodeURIComponent(projectId)}`;
  }

  async function fetchOptional(path, parse) {
    try {
      const response = await fetch(base() + path);
      if (!response.ok) return null;
      return await parse(response);
    } catch (problem) {
      return null;
    }
  }

  async function loadBvh() {
    const response = await fetch(base() + "/motion.bvh");
    if (!response.ok) {
      const problem = new Error(response.status === 404 ? "no-motion" : `http-${response.status}`);
      problem.code = response.status === 404 ? "no-motion" : "http";
      throw problem;
    }
    state.parsed = view.parseBvh(await response.text());
    if (stopped) return;
    state.frame = 0;
  }

  async function loadSurface() {
    const metadata = await fetchOptional("/motion_mesh.json", (reply) => reply.json());
    if (!metadata || !metadata.vertices) return null;
    const [vertices, faces] = await Promise.all([
      fetchOptional("/" + metadata.vertices, (reply) => reply.arrayBuffer()),
      fetchOptional("/" + metadata.triangles, (reply) => reply.arrayBuffer()),
    ]);
    if (!vertices || !faces) return null;
    return {metadata, vertices: new Float32Array(vertices), faces: new Uint32Array(faces)};
  }

  async function load() {
    if (!projectId) throw new Error("no project");
    await loadBvh();
    if (stopped) return state;
    state.clipUrl = base() + "/input.mp4";
    emit("loaded", state.parsed);
    state.surface = await loadSurface();
    if (stopped) return state;
    state.contacts = await fetchOptional("/contacts", (reply) => reply.json());
    if (state.contacts) emit("contacts", state.contacts);
    state.tracking = await fetchOptional("/tracking.json", (reply) => reply.json());
    state.cameras = await fetchOptional("/cameras.json", (reply) => reply.json());
    if (stopped) return state;
    if (state.cameras) emit("cameras", state.cameras);
    return state;
  }

  async function reloadContacts() {
    const contacts = await fetchOptional("/contacts", (reply) => reply.json());
    if (!contacts || stopped) return null;
    state.contacts = contacts;
    emit("contacts", contacts);
    return contacts;
  }

  return {
    state,
    projectId,
    on,
    load,
    reloadContacts,
    stop,
    play,
    pause,
    toggle,
    seek,
    step,
    setRate,
    frameCount,
    frameTime,
    base,
  };
};
