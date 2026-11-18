// Standalone preview page (tests and deep links). The workspace is `index.html`;
// this page keeps a compact transport and the `?selftest=1` contract the headless
// render check reads.
(function () {
  "use strict";
  const query = new URLSearchParams(location.search);
  const projectId = query.get("project") || "";
  const status = document.getElementById("viewer-status");
  const canvas = document.getElementById("stage");
  const clip = document.getElementById("clip");
  const contactsStrip = document.getElementById("contacts");
  const slider = document.getElementById("frame");
  const label = document.getElementById("frame-label");
  const playButton = document.getElementById("play");
  const surfaceButton = document.getElementById("surface");
  const wantsSurface = query.get("surface") === "1";
  const selftest = query.get("selftest") === "1";

  const renderer = RGB.StageRenderer(canvas);
  const motion = RGB.Motion({projectId});

  function show(frame) {
    const parsed = motion.state.parsed;
    if (!parsed) return;
    slider.max = String(Math.max(0, parsed.frames.length - 1));
    slider.value = String(frame);
    label.textContent =
      `${frame + 1} / ${parsed.frames.length} · ${(frame * parsed.frameTime).toFixed(2)} s`;
    renderer.setFrame(frame);
    // The clip follows the motion; it is never the clock, because the BVH has a
    // fixed frame time while the video may drift or be variable frame rate.
    if (clip && !clip.hidden && clip.readyState >= 2) {
      const wanted = frame * parsed.frameTime;
      if (Math.abs(clip.currentTime - wanted) > 0.2) clip.currentTime = wanted;
    }
  }

  function renderContacts(data) {
    if (!contactsStrip) return;
    const state = motion.state.parsed;
    if (!state) return;
    const total = Math.max(1, state.frames.length);
    const manual = data.manual || null;
    const automatic = data.automatic || {};
    const rows = [
      ["feet-left", automatic.left, manual && manual.left],
      ["feet-right", automatic.right, manual && manual.right],
    ];
    if (manual && manual.hands) {
      rows.push(["hands-left", null, manual.hands.left]);
      rows.push(["hands-right", null, manual.hands.right]);
    }
    contactsStrip.replaceChildren();
    for (const [name, auto, chosen] of rows) {
      const track = document.createElement("div");
      track.className = `track ${name}`;
      const bands = [];
      for (const run of auto || []) bands.push([run, Boolean(chosen)]);
      for (const run of chosen || []) bands.push([run, false]);
      for (const [run, faint] of bands) {
        const start = Math.max(0, Math.min(total, run[0]));
        const end = Math.max(start, Math.min(total, run[1]));
        const span = document.createElement("span");
        if (faint) span.className = "auto";
        span.style.left = `${(start / total) * 100}%`;
        span.style.width = `${((end - start) / total) * 100}%`;
        track.appendChild(span);
      }
      contactsStrip.appendChild(track);
    }
    contactsStrip.hidden = contactsStrip.childElementCount === 0;
  }

  motion.on("frame", show);
  motion.on("contacts", renderContacts);

  slider.addEventListener("input", () => {
    motion.seek(parseInt(slider.value, 10) || 0);
  });
  playButton.addEventListener("click", () => {
    const playing = motion.toggle();
    playButton.textContent = playing ? "暂停" : "播放";
    if (clip && !clip.hidden) {
      if (playing) clip.play().catch(() => {});
      else clip.pause();
    }
  });
  surfaceButton.addEventListener("click", () => {
    const on = !renderer.surfaceVisible();
    renderer.setSurfaceVisible(on);
    surfaceButton.textContent = on ? "骨骼" : "表面";
  });

  function loadClip() {
    if (!clip) return;
    clip.addEventListener("loadeddata", () => {
      clip.hidden = false;
      show(motion.state.frame);
    }, {once: true});
    clip.addEventListener("error", () => { clip.hidden = true; }, {once: true});
    clip.src = `/api/projects/${encodeURIComponent(projectId)}/input.mp4`;
  }

  async function load() {
    if (!projectId) {
      status.textContent = "缺少 project 参数";
      return;
    }
    status.textContent = "读取 motion.bvh…";
    try {
      await motion.load();
    } catch (problem) {
      status.textContent = problem.code === "no-motion" ? "该工程还没有导出 BVH" : "读取失败";
      return;
    }
    const parsed = motion.state.parsed;
    status.textContent = `${parsed.joints.length} 骨骼 · ${parsed.frames.length} 帧 · ` +
      `${(1 / parsed.frameTime).toFixed(1)} fps`;
    renderer.setMotion(parsed);
    show(0);
    loadClip();
    if (motion.state.surface) {
      renderer.setSurface(motion.state.surface);
      surfaceButton.disabled = false;
      surfaceButton.textContent = "表面";
      if (wantsSurface) {
        renderer.setSurfaceVisible(true);
        surfaceButton.textContent = "骨骼";
      }
    }
    if (motion.state.contacts) renderContacts(motion.state.contacts);
    if (selftest) {
      renderer.draw();
      status.textContent = renderer.selftestReport();
    }
  }

  load().catch((problem) => {
    status.textContent = "播放失败：" + (problem && problem.message ? problem.message : problem);
  });
})();
