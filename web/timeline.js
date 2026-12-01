// Canvas timeline: the ruler, the clip row with its trim grips, the motion row and
// the four contact rows, with the editing the original desktop app had.
//
// Runs are half-open `[start, end)` in frames; the labels are 1-based like the
// original. Edits are debounced and written with `POST /contacts`.
window.RGB = window.RGB || {};

RGB.Timeline = (function () {
  "use strict";
  const t = (key, params) => RGB.I18n.t(key, params);

  const LEFT = 64;
  const RIGHT = 14;
  const ROW_H = 26;
  const RULER_H = 25;
  const ROW_TOP = 28;   // first track sits just under the ruler, like the original
  const ROWS = 6;  // ruler + video + motion + four contact rows

  const COLORS = {
    background: "#242424",
    ruler: "#303030",
    video: "#6289ad",
    motion: "#6aa186",
    idle: "#303030",
    gridMinor: "rgba(133,133,133,0.16)",
    gridMajor: "rgba(115,115,115,0.57)",
    contacts: ["#56b6a7", "#c78f5f", "#79a9db", "#bf8dcf"],
    playhead: "#477bb7",
    selection: "#d9e8fa",
  };

  const state = {
    canvas: null,
    motion: null,
    project: null,
    onSeek: null,
    onTrim: null,
    frames: 0,
    fps: 30,
    frame: 0,
    view: {start: 0, span: 0},
    runs: [[], [], [], []],   // editable tracks: L foot, R foot, L hand, R hand
    auto: [[], [], [], []],
    manual: false,
    generated: false,
    revision: "",
    handsDirty: false,
    selection: null,
    trim: {start: 0, end: 0},
    drag: null,
    undo: [],
    redo: [],
    saveTimer: 0,
  };

  function init(options) {
    state.motion = options.motion || state.motion;
    state.canvas = options.canvas || state.canvas || document.getElementById("timeline");
    state.onSeek = options.onSeek || state.onSeek;
    state.onTrim = options.onTrim || state.onTrim;
    if (options.clipLabel) state.clipLabel = options.clipLabel;
    if (options.project) setProject(options.project, options.trim);
    if (!state.canvas) return;
    if (!state.canvas.dataset.wired) {
      state.canvas.dataset.wired = "1";
      wire();
    }
    updateGeometry();
    repaint();
  }

  function updateGeometry() {
    if (!state.canvas) return;
    const ratio = window.devicePixelRatio || 1;
    const width = Math.max(1, Math.round(state.canvas.clientWidth * ratio));
    const height = Math.max(1, Math.round(state.canvas.clientHeight * ratio));
    if (state.canvas.width !== width || state.canvas.height !== height) {
      state.canvas.width = width;
      state.canvas.height = height;
    }
  }

  function setProject(project, trim) {
    state.project = project || null;
    const frames = project && project.frames ? Number(project.frames) : 0;
    const fps = project && project.fps ? Number(project.fps) : 30;
    if (frames !== state.frames) {
      state.frames = frames;
      state.view = {start: 0, span: Math.max(1, frames)};
    }
    state.fps = fps || 30;
    setTrim(trim || [0, Math.max(0, frames)]);
    repaint();
    if (project) loadContacts();
  }

  // A run needs at least four frames at 30 fps to be worth processing.
  function minimumClipFrames() {
    return Math.min(Math.max(1, state.frames || 1), Math.max(1, Math.ceil(state.fps * 4 / 30)));
  }

  // The timeline spans the whole clip; `trim` marks the window the stages run on
  // and the contacts are stored relative to it.
  function setTrim(range) {
    const frames = Math.max(1, state.frames || 1);
    const minimum = minimumClipFrames();
    const begin = Math.max(0, Math.min(frames - minimum,
                                       Math.round(Number(range && range[0]) || 0)));
    const end = Math.max(begin + minimum,
                         Math.min(frames, Math.round(Number(range && range[1]) || frames)));
    state.trim = {start: begin, end};
    repaint();
  }

  function windowStart() {
    return state.trim.start;
  }

  function windowLength() {
    return Math.max(0, state.trim.end - state.trim.start);
  }

  // Contacts are stored inside the window; everything drawn is on the clip grid.
  function clipFrame(windowFrame) {
    return windowFrame + windowStart();
  }

  function windowFrame(clip) {
    return Math.max(0, Math.min(windowLength(), Math.round(clip) - windowStart()));
  }

  async function loadContacts() {
    if (!state.project) return;
    try {
      const contacts = await RGB.Api.get(
        `${RGB.Api.projectPath(state.project.id)}/contacts`);
      applyContacts(contacts);
    } catch (problem) {
      state.auto = [[], [], [], []];
      state.runs = [[], [], [], []];
      repaint();
    }
  }

  function toPairs(runs) {
    return (runs || []).map((run) => [Number(run[0]), Number(run[1])]);
  }

  function applyContacts(contacts) {
    const automatic = contacts.automatic || {};
    state.auto = [toPairs(automatic.left), toPairs(automatic.right), [], []];
    const manual = contacts.manual || null;
    state.manual = Boolean(manual);
    if (manual) {
      state.runs = [toPairs(manual.left), toPairs(manual.right),
                    manual.hands ? toPairs(manual.hands.left) : [],
                    manual.hands ? toPairs(manual.hands.right) : []];
    } else {
      state.runs = [state.auto[0].map((run) => run.slice()),
                    state.auto[1].map((run) => run.slice()), [], []];
    }
    const revision = contacts.state ? contacts.state.revision : "";
    if (state.revision && revision !== state.revision) {
      state.undo.length = 0;
      state.redo.length = 0;
    }
    state.revision = revision || "";
    state.generated = Boolean(manual) || state.auto[0].length + state.auto[1].length > 0;
    state.handsDirty = false;
    state.selection = null;
    repaint();
  }

  // --- geometry ---------------------------------------------------------------
  function plotWidth() {
    return Math.max(1, (state.canvas ? state.canvas.clientWidth : 300) - LEFT - RIGHT);
  }

  function xFor(frame) {
    const span = Math.max(1, state.view.span);
    return LEFT + ((frame - state.view.start) / span) * plotWidth();
  }

  function frameFor(x) {
    const span = Math.max(1, state.view.span);
    return state.view.start + ((x - LEFT) / plotWidth()) * span;
  }

  function clampFrame(frame) {
    return Math.max(0, Math.min(state.frames, Math.round(frame)));
  }

  function rowY(row) {
    // row 0 is the ruler, 1 the video, 2 the motion, 3..6 the contact rows.
    return row === 0 ? 0 : ROW_TOP + (row - 1) * ROW_H;
  }

  function rowAt(y) {
    if (y < RULER_H) return 0;
    if (y < ROW_TOP) return 0;
    return 1 + Math.floor((y - ROW_TOP) / ROW_H);
  }

  function contactTrack(row) {
    // rows 3..6 map to the four contact tracks.
    return row >= 3 && row <= 6 ? row - 3 : -1;
  }

  // --- painting ---------------------------------------------------------------
  function tint(hex, alpha) {
    const value = String(hex || "").replace("#", "");
    if (value.length !== 6) return `rgba(106,161,134,${alpha / 255})`;
    const number = parseInt(value, 16);
    return `rgba(${(number >> 16) & 255},${(number >> 8) & 255},${number & 255},${alpha / 255})`;
  }

  function roundedRect(context, x, y, width, height, radius) {
    const r = Math.min(radius, width / 2, height / 2);
    context.beginPath();
    context.moveTo(x + r, y);
    context.arcTo(x + width, y, x + width, y + height, r);
    context.arcTo(x + width, y + height, x, y + height, r);
    context.arcTo(x, y + height, x, y, r);
    context.arcTo(x, y, x + width, y, r);
    context.closePath();
  }

  // The original spaces its major ticks about 85 px apart and picks 1/2/5/10.
  function rulerStep(width) {
    const target = state.view.span / Math.max(1, (width - LEFT) / 85);
    const power = Math.pow(10, Math.floor(Math.log10(Math.max(1, target))));
    for (const factor of [1, 2, 5, 10]) if (factor * power >= target) return factor * power;
    return power * 10;
  }

  function clipEdges() {
    const last = Math.max(state.trim.start, state.trim.end - 1);
    return [xFor(state.trim.start), xFor(last)];
  }

  function drawVideoRow(context, plotRight) {
    const y = rowY(1);
    context.fillStyle = "#aaaaaa";
    context.fillText(t("timeline.row.video"), 8, y + ROW_H / 2);
    const [left, right] = clipEdges();
    const from = Math.max(LEFT, Math.min(left, plotRight));
    const to = Math.max(from, Math.min(right, plotRight));
    context.fillStyle = tint(COLORS.video, 80);
    context.fillRect(from, y + 2, to - from, ROW_H - 5);
    context.save();
    context.beginPath();
    context.rect(LEFT, y, Math.max(0, plotRight - LEFT), ROW_H);
    context.clip();
    context.fillStyle = "#b1b9c1";
    context.fillText(state.clipLabel || t("timeline.row.video"), from + 12, y + ROW_H / 2);
    context.restore();
    // The grips belong to the clip edges and are what a trim drag grabs.
    context.fillStyle = "rgba(139,177,211,0.59)";
    context.fillRect(left, y + 2, 6, ROW_H - 5);
    context.fillRect(right - 6, y + 2, 6, ROW_H - 5);
    context.strokeStyle = "#a6bed5";
    context.beginPath();
    context.moveTo(left + 0.5, y + 2);
    context.lineTo(left + 0.5, y + ROW_H - 3);
    context.moveTo(right + 0.5, y + 2);
    context.lineTo(right + 0.5, y + ROW_H - 3);
    context.stroke();
  }

  function drawMotionRow(context, plotRight) {
    const y = rowY(2);
    context.fillStyle = "#aaaaaa";
    context.fillText(t("timeline.row.motion"), 8, y + ROW_H / 2);
    const parsed = Boolean(state.motion && state.motion.state.parsed);
    context.fillStyle = parsed ? tint(personColor(), 80) : COLORS.idle;
    context.fillRect(LEFT, y + 2, Math.max(0, plotRight - LEFT), ROW_H - 5);
    context.fillStyle = "#aebeb4";
    const label = parsed
      ? (personName() || t("timeline.motionBody"))
      : t("timeline.noMotion");
    context.fillText(label, LEFT + 12, y + ROW_H / 2);
  }

  function drawRun(context, plotRight, y, colour, run, text, selected) {
    const x = Math.max(LEFT, xFor(clipFrame(run[0])));
    const w = Math.min(plotRight, xFor(clipFrame(run[1]))) - x;
    if (w <= 0) return;
    context.fillStyle = tint(colour, 90);
    context.fillRect(x, y + 2, w, ROW_H - 5);
    context.strokeStyle = colour;
    context.lineWidth = 1;
    context.strokeRect(x + 0.5, y + 2.5, Math.max(0, w - 1), ROW_H - 6);
    if (w > 42) {
      context.fillStyle = selected ? "#eef4fc" : "rgba(20,24,28,0.72)";
      context.textAlign = "center";
      context.fillText(selected ? text : t("timeline.lock"), x + w / 2, y + ROW_H / 2);
      context.textAlign = "left";
    }
  }

  function drawContacts(context, plotRight) {
    const labels = [t("timeline.row.footLeft"), t("timeline.row.footRight"),
                    t("timeline.row.handLeft"), t("timeline.row.handRight")];
    for (let track = 0; track < 4; track += 1) {
      const y = rowY(3 + track);
      context.fillStyle = "#aaaaaa";
      context.fillText(labels[track], 8, y + ROW_H / 2);
      context.save();
      context.beginPath();
      context.rect(LEFT, y, Math.max(0, plotRight - LEFT), ROW_H);
      context.clip();
      const runs = state.runs[track] || [];
      if (!state.generated && !runs.length) {
        context.fillStyle = "#777777";
        context.fillText(t("timeline.needCorrection"), LEFT + 8, y + ROW_H / 2);
        context.restore();
        continue;
      }
      // Once a hand edit exists the automatic pass stays visible underneath.
      if (state.manual) {
        for (const run of state.auto[track] || []) {
          const x = Math.max(LEFT, xFor(clipFrame(run[0])));
          const w = Math.min(plotRight, xFor(clipFrame(run[1]))) - x;
          if (w > 0) {
            context.fillStyle = tint(COLORS.contacts[track], 40);
            context.fillRect(x, y + 2, w, ROW_H - 5);
          }
        }
      }
      for (let index = 0; index < runs.length; index += 1) {
        const selected = Boolean(state.selection) && state.selection.track === track &&
          state.selection.index === index;
        drawRun(context, plotRight, y, COLORS.contacts[track], runs[index],
                `${runs[index][0] + 1}–${runs[index][1]}`, selected);
      }
      const selection = state.selection;
      if (selection && selection.track === track && runs[selection.index]) {
        const run = runs[selection.index];
        const x = Math.max(LEFT, xFor(clipFrame(run[0])));
        const w = Math.min(plotRight, xFor(clipFrame(run[1]))) - x;
        if (w > 0) {
          context.strokeStyle = COLORS.selection;
          context.lineWidth = 1.5;
          context.strokeRect(x + 0.5, y + 2.5, Math.max(0, w - 1), ROW_H - 6);
          context.beginPath();
          context.moveTo(x + 0.5, y + 5);
          context.lineTo(x + 0.5, y + ROW_H - 4);
          context.moveTo(x + w - 0.5, y + 5);
          context.lineTo(x + w - 0.5, y + ROW_H - 4);
          context.stroke();
        }
      }
      context.restore();
    }
  }

  function drawPlayhead(context, plotRight, height) {
    const frame = state.frame;
    const x = xFor(frame);
    if (x < LEFT - 1 || x > plotRight + 1) return;
    context.strokeStyle = "#74a6e0";
    context.lineWidth = 1;
    context.beginPath();
    context.moveTo(Math.round(x) + 0.5, 26);
    context.lineTo(Math.round(x) + 0.5, height);
    context.stroke();
    const text = String(frame + 1);
    const chipWidth = Math.max(25, context.measureText(text).width + 12);
    const chipLeft = Math.max(LEFT, Math.min(plotRight - chipWidth, x - chipWidth / 2));
    context.fillStyle = COLORS.playhead;
    roundedRect(context, chipLeft, 1, chipWidth, 21, 3);
    context.fill();
    context.beginPath();
    context.moveTo(Math.round(x) - 4, 21);
    context.lineTo(Math.round(x) + 4, 21);
    context.lineTo(Math.round(x), 26);
    context.closePath();
    context.fill();
    context.fillStyle = "#ffffff";
    context.textAlign = "center";
    context.textBaseline = "middle";
    context.fillText(text, chipLeft + chipWidth / 2, 12);
    context.textAlign = "left";
  }

  function repaint() {
    const canvas = state.canvas;
    if (!canvas) return;
    updateGeometry();
    const context = canvas.getContext("2d");
    const ratio = window.devicePixelRatio || 1;
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, width, height);
    context.fillStyle = COLORS.background;
    context.fillRect(0, 0, width, height);

    const total = Math.max(1, state.frames);
    const plotRight = Math.max(LEFT, width - RIGHT);
    context.textBaseline = "middle";
    context.font = "11px Segoe UI, system-ui, sans-serif";

    // Ruler band, its column title and one number per major tick.
    context.fillStyle = COLORS.ruler;
    context.fillRect(0, 0, width, RULER_H);
    const step = rulerStep(width);
    context.fillStyle = "#999999";
    context.fillText(t("timeline.frame"), 9, RULER_H / 2);
    context.font = "10.5px ui-monospace, monospace";
    context.textAlign = "center";
    for (let frame = Math.ceil((state.view.start + 1) / step) * step - 1;
         frame <= state.view.start + state.view.span; frame += step) {
      if (frame < 0 || frame > total) continue;
      const x = xFor(frame);
      if (x < LEFT - 1 || x > plotRight + 1) continue;
      context.fillStyle = "#b3b3b3";
      context.fillText(String(frame + 1), x, RULER_H / 2 + 1);
    }
    context.textAlign = "left";
    context.font = "11px Segoe UI, system-ui, sans-serif";

    context.fillStyle = "#aaaaaa";
    drawVideoRow(context, plotRight);
    drawMotionRow(context, plotRight);
    drawContacts(context, plotRight);

    // Frame grid over the tracks: minor first, then the major lines on top.
    const minor = Math.max(1, Math.round(step / 5));
    for (const [spacing, colour] of [[minor, COLORS.gridMinor], [step, COLORS.gridMajor]]) {
      context.strokeStyle = colour;
      context.lineWidth = 1;
      context.beginPath();
      for (let frame = Math.ceil((state.view.start + 1) / spacing) * spacing - 1;
           frame <= state.view.start + state.view.span; frame += spacing) {
        if (frame < 0 || frame > total) continue;
        const x = Math.round(xFor(frame)) + 0.5;
        if (x < LEFT || x > plotRight) continue;
        context.moveTo(x, RULER_H);
        context.lineTo(x, height);
      }
      context.stroke();
    }

    drawPlayhead(context, plotRight, height);
  }

  function personEntry() {
    const project = state.project;
    if (!project || !project.people) return null;
    const active = project.active ? Number(project.active) : (project.people[0] || {}).id;
    return project.people.find((entry) => Number(entry.id) === Number(active)) || null;
  }

  function personColor() {
    const person = personEntry();
    return person && person.color ? person.color : COLORS.motion;
  }

  function personName() {
    const person = personEntry();
    return person && person.name ? person.name : "";
  }

  // --- editing ----------------------------------------------------------------
  // Escape drops a drag that has not been committed yet, like releasing it where it
  // started: contact runs go back to their snapshot and the window to the one it
  // had before the grips were grabbed.
  function cancelDrag() {
    const drag = state.drag;
    if (!drag) return false;
    state.drag = null;
    if (drag.kind === "trim") {
      state.trim.start = drag.trimStart;
      state.trim.end = drag.trimEnd;
      if (state.onTrim) state.onTrim(state.trim.start, state.trim.end);
    } else if (drag.kind === "move" || drag.kind === "resize" || drag.kind === "create") {
      state.runs[drag.track] = drag.before;
      state.selection = null;
      repaint();
    }
    return true;
  }

  function snapshot(track) {
    return (state.runs[track] || []).map((run) => run.slice());
  }

  function push(track, before) {
    state.undo.push({track, before, after: snapshot(track)});
    if (state.undo.length > 100) state.undo.shift();
    state.redo.length = 0;
  }

  function undo() {
    const entry = state.undo.pop();
    if (!entry) return;
    state.redo.push(entry);
    state.runs[entry.track] = entry.before.map((run) => run.slice());
    if (entry.track > 1) state.handsDirty = true;
    scheduleSave();
    repaint();
  }

  function redo() {
    const entry = state.redo.pop();
    if (!entry) return;
    state.undo.push(entry);
    state.runs[entry.track] = entry.after.map((run) => run.slice());
    if (entry.track > 1) state.handsDirty = true;
    scheduleSave();
    repaint();
  }

  function removeSelected() {
    if (!state.selection) return;
    const {track, index} = state.selection;
    const before = snapshot(track);
    if (index < 0 || index >= state.runs[track].length) return;
    state.runs[track].splice(index, 1);
    push(track, before);
    if (track > 1) state.handsDirty = true;
    state.selection = null;
    scheduleSave();
    repaint();
  }

  function normalize(track) {
    const runs = state.runs[track]
      .map((run) => [Math.max(0, Math.min(windowLength(), Math.round(run[0]))),
                     Math.max(0, Math.min(windowLength(), Math.round(run[1])))])
      .filter((run) => run[1] > run[0])
      .sort((a, b) => a[0] - b[0]);
    const merged = [];
    for (const run of runs) {
      if (merged.length && run[0] < merged[merged.length - 1][1]) {
        merged[merged.length - 1][1] = Math.max(merged[merged.length - 1][1], run[1]);
      } else {
        merged.push(run);
      }
    }
    state.runs[track] = merged;
  }

  function payload() {
    const feet = {
      left: state.runs[0].map((run) => [run[0], run[1]]),
      right: state.runs[1].map((run) => [run[0], run[1]]),
    };
    const body = {feet};
    // An empty `hands` block would erase the automatic palm contacts, so it only
    // travels once a hand track was edited in this session.
    if (state.handsDirty) {
      body.hands = {
        left: state.runs[2].map((run) => [run[0], run[1]]),
        right: state.runs[3].map((run) => [run[0], run[1]]),
      };
    }
    return body;
  }

  function scheduleSave() {
    if (state.saveTimer) window.clearTimeout(state.saveTimer);
    state.saveTimer = window.setTimeout(save, 250);
  }

  async function save() {
    if (!state.project) return;
    try {
      const contacts = await RGB.Api.post(
        `${RGB.Api.projectPath(state.project.id)}/contacts`, payload());
      const revision = contacts.state ? contacts.state.revision : "";
      state.revision = revision || state.revision;
      state.manual = Boolean(contacts.manual) || state.manual;
      RGB.Shell.setStatus("message.contactsSaved", "ok");
      repaint();
    } catch (problem) {
      RGB.Shell.setStatus("message.error", "bad", {message: problem.message});
      await loadContacts();
    }
  }

  function findRun(track, x) {
    const runs = state.runs[track] || [];
    for (let index = 0; index < runs.length; index += 1) {
      const left = xFor(clipFrame(runs[index][0]));
      const right = xFor(clipFrame(runs[index][1]));
      if (x >= left - 4 && x <= right + 4) {
        if (Math.abs(x - left) <= 6) return {index, edge: -1};
        if (Math.abs(x - right) <= 6) return {index, edge: 1};
        if (x > left && x < right) return {index, edge: 0};
      }
    }
    return null;
  }

  // --- input ------------------------------------------------------------------
  function wire() {
    const canvas = state.canvas;
    canvas.addEventListener("wheel", (event) => {
      event.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const x = event.clientX - rect.left;
      if (event.shiftKey) {
        const delta = (event.deltaY || event.deltaX) * (state.view.span / 600);
        state.view.start = Math.max(0, Math.min(state.frames - 1, state.view.start + delta));
      } else {
        const fraction = Math.max(0, Math.min(1, (x - LEFT) / plotWidth()));
        const anchor = state.view.start + fraction * state.view.span;
        const factor = Math.exp((event.deltaY || 0) * 0.0015);
        const span = Math.max(Math.min(12, state.frames), Math.min(state.frames,
          state.view.span * factor));
        state.view.span = span;
        state.view.start = Math.max(0, Math.min(state.frames - span, anchor - fraction * span));
      }
      repaint();
    }, {passive: false});

    canvas.addEventListener("pointerdown", (event) => {
      const rect = canvas.getBoundingClientRect();
      const x = event.clientX - rect.left;
      const y = event.clientY - rect.top;
      if (event.button === 1) {
        state.drag = {kind: "pan", x, start: state.view.start};
        try { canvas.setPointerCapture(event.pointerId); } catch (problem) {}
        return;
      }
      if (y < RULER_H) {
        state.drag = {kind: "seek"};
        seek(frameFor(x));
        try { canvas.setPointerCapture(event.pointerId); } catch (problem) {}
        return;
      }
      const row = rowAt(y);
      // Trim grips sit on the video row edges.
      if (row === 1) {
        const [left, right] = clipEdges();
        if (Math.abs(x - left) <= 6 || Math.abs(x - right) <= 6) {
          // Trimming while playing would move the ground under the playhead.
          if (state.motion && state.motion.state.playing) state.motion.pause();
        }
        if (Math.abs(x - left) <= 6) {
          state.drag = {kind: "trim", edge: "start", trimStart: state.trim.start,
                        trimEnd: state.trim.end};
          try { canvas.setPointerCapture(event.pointerId); } catch (problem) {}
          return;
        }
        if (Math.abs(x - right) <= 6) {
          state.drag = {kind: "trim", edge: "end", trimStart: state.trim.start,
                        trimEnd: state.trim.end};
          try { canvas.setPointerCapture(event.pointerId); } catch (problem) {}
          return;
        }
      }
      const track = contactTrack(row);
      if (track < 0) return;
      const hit = findRun(track, x);
      if (hit && hit.edge === 0) {
        state.selection = {track, index: hit.index};
        const run = state.runs[track][hit.index];
        state.drag = {kind: "move", track, index: hit.index,
                      grab: windowFrame(frameFor(x)) - run[0],
                      before: snapshot(track)};
      } else if (hit) {
        state.selection = {track, index: hit.index};
        state.drag = {kind: "resize", track, index: hit.index, edge: hit.edge,
                      before: snapshot(track)};
      } else {
        const start = windowFrame(frameFor(x));
        const before = snapshot(track);
        state.runs[track].push([start, Math.min(windowLength(), start + 1)]);
        normalize(track);
        state.selection = {track, index: state.runs[track].length - 1};
        state.drag = {kind: "create", track, anchor: start, before};
      }
      if (track > 1) state.handsDirty = true;
      try { canvas.setPointerCapture(event.pointerId); } catch (problem) {}
      repaint();
    });

    // Hover feedback, matching the original's cursor per region.
    canvas.addEventListener("pointermove", (event) => {
      if (state.drag) return;
      const rect = canvas.getBoundingClientRect();
      const x = event.clientX - rect.left;
      const y = event.clientY - rect.top;
      let cursor = "default";
      if (y < RULER_H) cursor = "pointer";
      else if (rowAt(y) === 1) {
        const [left, right] = clipEdges();
        if (Math.abs(x - left) <= 6 || Math.abs(x - right) <= 6) cursor = "ew-resize";
      }
      else {
        const track = contactTrack(rowAt(y));
        if (track >= 0) {
          const hit = findRun(track, x);
          if (hit) cursor = hit.edge === 0 ? "grab" : "ew-resize";
          else if (x >= LEFT) cursor = "crosshair";
        }
      }
      if (canvas.style.cursor !== cursor) canvas.style.cursor = cursor;
    });

    canvas.addEventListener("pointermove", (event) => {
      if (!state.drag) return;
      const rect = canvas.getBoundingClientRect();
      const x = event.clientX - rect.left;
      const drag = state.drag;
      if (drag.kind === "pan") {
        const delta = (drag.x - x) * (state.view.span / plotWidth());
        state.view.start = Math.max(0, Math.min(state.frames - state.view.span,
                                                 drag.start + delta));
        repaint();
        return;
      }
      if (drag.kind === "seek") {
        seek(frameFor(x));
        return;
      }
      if (drag.kind === "trim") {
        const frame = clampFrame(frameFor(x));
        const before_ = drag.edge === "start" ? state.trim.start : state.trim.end;
        const minimum = minimumClipFrames();
        if (drag.edge === "start")
          state.trim.start = Math.max(0, Math.min(frame, state.trim.end - minimum));
        else
          state.trim.end = Math.min(state.frames,
                                    Math.max(frame + 1, state.trim.start + minimum));
        repaint();
        // The playhead rides the edge being dragged, so its chip is the readout
        // of the frame under the pointer, exactly like the original.
        const edge = drag.edge === "start" ? state.trim.start : state.trim.end - 1;
        if (edge !== before_ && edge !== state.frame) seek(edge);
        return;
      }
      const frame = windowFrame(frameFor(x));
      const run = state.runs[drag.track] && state.runs[drag.track][drag.index];
      if (!run) return;
      if (drag.kind === "create") {
        run[0] = Math.min(drag.anchor, frame);
        run[1] = Math.max(drag.anchor + 1, frame);
      } else if (drag.kind === "move") {
        const length = run[1] - run[0];
        const start = Math.max(0, Math.min(windowLength() - length, frame - drag.grab));
        run[0] = start;
        run[1] = start + length;
      } else if (drag.kind === "resize") {
        if (drag.edge === -1) run[0] = Math.min(frame, run[1] - 1);
        else run[1] = Math.max(frame, run[0] + 1);
      }
      repaint();
    });

    const finish = () => {
      const drag = state.drag;
      state.drag = null;
      if (!drag) return;
      if (drag.kind === "trim") {
        if (state.onTrim) state.onTrim(state.trim.start, state.trim.end);
        return;
      }
      if (drag.kind === "pan" || drag.kind === "seek") return;
      normalize(drag.track);
      push(drag.track, drag.before);
      scheduleSave();
      repaint();
    };
    canvas.addEventListener("pointerup", finish);
    canvas.addEventListener("pointercancel", finish);

    canvas.addEventListener("dblclick", (event) => {
      const rect = canvas.getBoundingClientRect();
      const x = event.clientX - rect.left;
      const y = event.clientY - rect.top;
      const track = contactTrack(rowAt(y));
      if (track < 0) return;
      if (findRun(track, x)) return;
      const centre = windowFrame(frameFor(x));
      const half = Math.max(1, Math.round(state.fps * 0.15));
      const before = snapshot(track);
      state.runs[track].push([Math.max(0, centre - half),
                              Math.min(windowLength(), centre + half)]);
      normalize(track);
      push(track, before);
      if (track > 1) state.handsDirty = true;
      scheduleSave();
      repaint();
    });
  }

  function clearLocks() {
    for (let track = 0; track < 4; track += 1) {
      const before = snapshot(track);
      state.runs[track] = [];
      push(track, before);
    }
    state.handsDirty = true;
    scheduleSave();
    repaint();
  }

  function frameAll() {
    state.view = {start: 0, span: Math.max(1, state.frames)};
    repaint();
  }

  // Zoom to the working window (the trim grips): the frames the stages run on are the ones being
  // edited, and on a ten-minute clip they are a sliver of the ruler.
  function frameTake() {
    const start = Math.max(0, Math.round(state.trim.start));
    const end = Math.max(start + 1, Math.round(state.trim.end));
    state.view = {start, span: Math.min(Math.max(1, state.frames), end - start)};
    repaint();
  }

  function resetTrim() {
    setTrim([0, Math.max(1, state.frames)]);
    if (state.onTrim) state.onTrim(0, Math.max(1, state.frames));
  }

  function stepFrame(frame) {
    const value = Math.max(0, Math.round(Number(frame) || 0));
    // A zoomed-in view follows the playhead, as the original's does.
    if (state.view.span < state.frames &&
        (value < state.view.start || value > state.view.start + state.view.span)) {
      const start = value - state.view.span * 0.2;
      state.view.start = Math.max(0, Math.min(state.frames - state.view.span, start));
    }
    if (value === state.frame) {
      repaint();
      return;
    }
    state.frame = value;
    repaint();
  }

  // The playhead follows the pointer even before a motion exists, so the seek is
  // shown here first and the owner then decides what to load.
  function seek(frame) {
    const value = clampFrame(frame);
    state.frame = value;
    repaint();
    if (state.onSeek) state.onSeek(value);
  }

  return {
    init,
    repaint,
    setProject,
    undo,
    redo,
    removeSelected,
    cancelDrag,
    clearLocks,
    frameAll,
    frameTake,
    resetTrim,
    state,
    // exposed for the headless check
    xFor,
    frameFor,
    rowAt,
    contactTrack,
    seek,
    onFrame: stepFrame,
  };
})();
