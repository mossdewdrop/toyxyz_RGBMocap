// A page whose handler throws dies quietly: the panel stays empty, the console says nothing to
// whoever reads a DOM dump, and the run looks like a slow server. The `waitFor is not defined`
// failure in a selftest was exactly that shape — the export had happened and the report was never
// written. Recording the failures into the document makes them readable from any dump, which is
// all the checks have.
(function () {
  function record(text) {
    let box = document.getElementById("js-errors");
    if (!box) {
      box = document.createElement("pre");
      box.id = "js-errors";
      box.hidden = true;
      (document.body || document.documentElement).appendChild(box);
    }
    box.textContent += String(text).slice(0, 240) + "\n";
  }
  window.addEventListener("error", (event) => {
    record(`${event.message} @ ${event.filename || "?"}:${event.lineno || 0}`);
  });
  window.addEventListener("unhandledrejection", (event) => {
    const reason = event.reason;
    record(reason && reason.message ? reason.message : String(reason));
  });
})();
