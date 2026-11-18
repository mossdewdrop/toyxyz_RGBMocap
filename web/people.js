// The People strip: one row per detected actor, with its thumbnail, the follow
// checkbox, the colour the timeline uses and a context menu to rename it.
window.RGB = window.RGB || {};

RGB.People = (function () {
  "use strict";
  const t = (key, params) => RGB.I18n.t(key, params);
  const list = document.getElementById("people-list");
  const takeCombo = document.getElementById("take-combo");
  const help = document.getElementById("people-help");
  const state = {project: null, onChange: null};

  function activeSlot() {
    return state.project && state.project.active ? Number(state.project.active) : 1;
  }

  function selected(row) {
    return Number(row.id) === activeSlot();
  }

  // Ticked rows are reconstructed; exactly one of them (the active row, in the
  // darkest frame) is the actor the timeline and the viewport edit. Older
  // manifests carry no flag at all, where the active person is the one that ran.
  function isChecked(row) {
    if (!row) return false;
    if (typeof row.checked === "boolean") return row.checked;
    return selected(row);
  }

  // Clicking the row chooses the actor the timeline edits; it does not change
  // who is reconstructed.
  async function setActive(id) {
    if (!state.project) return;
    try {
      const project = await RGB.Api.post(
        `${RGB.Api.projectPath(state.project.id)}/person`, {person: id, activate: true});
      apply(project);
      if (state.onChange) state.onChange(project);
      // The root motion belongs to whoever the reconstruction ran as, so switching
      // the row does not change what the timeline edits.
      const owner = Number(project && project.root_person) || 0;
      if (owner && owner !== Number(id)) {
        RGB.Shell.setStatus("message.activeNotRoot", "ok",
                            {name: personName(project, id), owner: personName(project, owner)});
      } else {
        RGB.Shell.setStatus("message.personActive", "ok", {name: personName(project, id)});
      }
    } catch (problem) {
      RGB.Shell.setStatus("message.error", "bad", {message: problem.message});
    }
  }

  async function setChecked(id, checked) {
    if (!state.project) return;
    try {
      const project = await RGB.Api.post(
        `${RGB.Api.projectPath(state.project.id)}/person`, {person: id, checked});
      apply(project);
      if (state.onChange) state.onChange(project);
      RGB.Shell.setStatus(checked ? "message.personChecked" : "message.personUnchecked", "ok",
                          {name: personName(project, id)});
    } catch (problem) {
      apply(state.project);
      RGB.Shell.setStatus("message.error", "bad", {message: problem.message});
    }
  }

  function personName(project, id) {
    const found = ((project && project.people) || [])
      .find((entry) => Number(entry.id) === Number(id));
    return (found && found.name) || `Person ${id}`;
  }

  // The swatch opens the platform colour picker; the choice drives the mesh, the
  // timeline row and the path, like the original's per-person colour.
  async function setColor(row, value) {
    if (!state.project) return;
    try {
      const project = await RGB.Api.post(
        `${RGB.Api.projectPath(state.project.id)}/person`,
        {person: Number(row.id), color: value});
      apply(project);
      if (state.onChange) state.onChange(project);
      RGB.Shell.setStatus("message.colourSaved", "ok");
    } catch (problem) {
      RGB.Shell.setStatus("message.error", "bad", {message: problem.message});
    }
  }

  const picker = document.createElement("input");
  picker.type = "color";
  picker.hidden = true;
  document.body.appendChild(picker);
  picker.addEventListener("change", () => {
    if (picker.dataset.person) setColor({id: picker.dataset.person}, picker.value);
  });

  async function rename(row) {
    if (!state.project) return;
    const name = await RGB.Shell.promptDialog("dialog.rename", "dialog.rename.name",
                                              row.name || `Person ${row.id}`);
    if (name === null || !name.trim()) return;
    try {
      const project = await RGB.Api.post(
        `${RGB.Api.projectPath(state.project.id)}/person`,
        {person: Number(row.id), name: name.trim()});
      apply(project);
      RGB.Shell.setStatus("message.renamed", "ok", {name: name.trim()});
      if (state.onChange) state.onChange(project);
    } catch (problem) {
      RGB.Shell.setStatus("message.error", "bad", {message: problem.message});
    }
  }

  function openMenu(row, x, y) {
    RGB.Shell.closeMenus();
    const menu = document.createElement("div");
    menu.className = "context-menu";
    menu.style.left = `${x}px`;
    menu.style.top = `${y}px`;
    const renameItem = document.createElement("button");
    renameItem.className = "menu-item";
    renameItem.textContent = t("people.rename");
    renameItem.addEventListener("click", () => {
      menu.remove();
      rename(row);
    });
    menu.appendChild(renameItem);
    document.body.appendChild(menu);
    const close = () => {
      menu.remove();
      document.removeEventListener("click", close);
    };
    setTimeout(() => document.addEventListener("click", close), 0);
  }

  function row(person) {
    const element = document.createElement("div");
    element.className = "person-row" + (selected(person) ? " active" : "");
    element.dataset.person = String(person.id);

    const thumb = document.createElement("img");
    thumb.className = "person-thumb";
    thumb.alt = "";
    if (state.project) {
      thumb.src = `${RGB.Api.projectPath(state.project.id)}/people/${person.id}/thumbnail.png`;
      thumb.addEventListener("error", () => { thumb.hidden = true; }, {once: true});
    }
    element.appendChild(thumb);

    const check = document.createElement("input");
    check.type = "checkbox";
    check.checked = isChecked(person);
    check.title = t("people.checked");
    check.addEventListener("click", (event) => event.stopPropagation());
    check.addEventListener("change", () => setChecked(Number(person.id), check.checked));
    element.appendChild(check);

    const name = document.createElement("span");
    name.className = "person-name";
    name.textContent = person.name || `Person ${person.id}`;
    element.appendChild(name);

    const swatch = document.createElement("span");
    swatch.className = "person-swatch";
    swatch.style.background = person.color || "#6aa186";
    swatch.title = t("people.color");
    swatch.addEventListener("click", (event) => {
      event.stopPropagation();
      picker.dataset.person = String(person.id);
      picker.value = person.color || "#6aa186";
      picker.click();
    });
    element.appendChild(swatch);

    element.addEventListener("click", () => {
      if (!selected(person)) setActive(Number(person.id));
    });
    element.addEventListener("contextmenu", (event) => {
      event.preventDefault();
      openMenu(person, event.clientX, event.clientY);
    });
    return element;
  }

  // Only the active person's takes: each person keeps their own intervals, and
  // the combo switches which one the window shows, like the original.
  function renderTakes(project) {
    const people = (project && project.people) || [];
    const active = Number(project && project.active) || (people[0] && people[0].id) || 1;
    const person = people.find((entry) => Number(entry.id) === active);
    const takes = (person && person.takes) || [];
    takeCombo.replaceChildren();
    takeCombo.hidden = takes.length < 2;
    if (takes.length < 2) return;
    takes.forEach((take, index) => {
      const option = document.createElement("option");
      option.value = take.project;
      option.textContent = t("people.take.entry", {
        n: index + 1, first: Number(take.first) + 1, end: Number(take.end),
      });
      // A take's record is relative to the group; the open project may be the
      // group plus that path, so compare the tail.
      const open = String(project.id || "");
      if (open === take.project || open.endsWith(`/${take.project}`))
        option.selected = true;
      takeCombo.appendChild(option);
    });
  }

  function apply(project) {
    state.project = project || null;
    list.replaceChildren();
    if (!project || !project.people || !project.people.length) {
      const empty = document.createElement("div");
      empty.className = "side-note";
      empty.textContent = t("people.none");
      list.appendChild(empty);
    } else {
      for (const person of project.people) list.appendChild(row(person));
      // An older project keeps one `person_NNN` folder; it opens read-only and
      // the next reconstruction writes the current layout.
      if (project.legacy) {
        const note = document.createElement("div");
        note.className = "side-note";
        note.textContent = t("people.legacy");
        list.appendChild(note);
      }
    }
    renderTakes(project);
    help.title = t("people.help");
  }

  function refreshLabels() {
    apply(state.project);
  }

  function init(options) {
    state.onChange = options && options.onChange ? options.onChange : null;
    apply(null);
  }

  return {init, apply, refreshLabels, isChecked, state};
})();
