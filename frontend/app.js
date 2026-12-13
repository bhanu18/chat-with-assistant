"use strict";
const el = id => document.getElementById(id);
if (location.hash) {
  sessionStorage.setItem("frontend-session", location.hash.slice(1));
  history.replaceState(null, "", "/");
}
const selected = new Set();
let tab = "recent", raw = false, active, visible = [], data, busy = false;

async function api(request) {
  const response = await fetch("/api/finetune", {
    method: "POST",
    headers: {"Content-Type": "application/json", "X-Session": sessionStorage.getItem("frontend-session") || ""},
    body: JSON.stringify(request)
  });
  if (response.status === 403) throw Error("Session unavailable. Restart the review tool to reconnect.");
  const result = await response.json();
  if (!response.ok) throw Error(result.error || "Unable to load examples.");
  return result;
}

function status(message = "", error = false) {
  el("status").hidden = !message;
  el("status").classList.toggle("error", error);
  el("status").textContent = message;
}

function selection() {
  el("select").checked = selected.has(active);
  el("select").disabled = !active;
  el("count").textContent = selected.size;
  el("action").disabled = busy || !selected.size;
  el("clear").disabled = !selected.size;
  for (const box of el("list").querySelectorAll("input")) box.checked = selected.has(box.value);
}

function toggle(key, checked) {
  if (checked) selected.add(key);
  else selected.delete(key);
  selection();
}

function show(key, scroll = false) {
  active = key;
  const index = visible.findIndex(row => row.key === key);
  for (const [i, item] of visible.entries()) {
    item.row.classList.toggle("active", i === index);
    item.button.setAttribute("aria-current", i === index);
  }
  el("prev").disabled = index <= 0;
  el("next").disabled = index < 0 || index >= visible.length - 1;
  el("position").textContent = key ? (index + 1) + " / " + visible.length : "";
  el("pair").hidden = raw || !key;
  el("raw").hidden = !raw || !key;
  el("empty").hidden = Boolean(key);
  el("question").textContent = visible[index]?.question || "";
  el("answer").textContent = visible[index]?.answer || "";
  el("raw").textContent = key ? data[tab][key] : "";
  el("content").scrollTop = 0;
  if (scroll && key) visible[index].row.scrollIntoView({block:"nearest"});
  selection();
}

function render() {
  const saved = tab === "saved";
  for (const name of ["recent", "saved"]) {
    el(name).setAttribute("aria-pressed", name === tab);
    el(name).querySelector("span").textContent = Object.keys(data?.[name] || {}).length;
  }
  el("actionIcon").setAttribute("href", saved ? "#trash" : "#save");
  el("action").classList.toggle("danger", saved);
  el("actionLabel").textContent = saved ? "Remove selected" : "Export selected";
  el("file").textContent = data?.file || "";
  el("scope").hidden = saved;
  const query = el("search").value.toLowerCase().trim();
  const list = el("list");
  list.replaceChildren();
  visible = [];
  for (const [key, line] of Object.entries(data?.[tab] || {}).reverse()) {
    const [user, assistant] = JSON.parse(line).messages;
    const question = user.content, answer = assistant.content;
    if (!(question + "\n" + answer).toLowerCase().includes(query)) continue;
    const row = document.createElement("div");
    row.className = "row";
    const box = document.createElement("input");
    box.type = "checkbox";
    box.value = key;
    box.setAttribute("aria-label", "Select example " + (visible.length + 1));
    box.onchange = () => { toggle(key, box.checked); show(key); };
    const button = document.createElement("button");
    for (const text of [question, answer]) {
      const label = document.createElement("span");
      label.textContent = text;
      button.append(label);
    }
    button.onclick = () => show(key);
    row.append(box, button);
    list.append(row);
    visible.push({key, question, answer, row, button});
  }
  el("empty").textContent = busy ? "Loading examples…" : !data ? "No chat loaded." : query ?
    "No matches. Try another search." : saved ? "No examples saved for this chat." :
    "No new eligible pairs in this window. Already exported examples appear in Saved.";
  show(visible.some(item => item.key === active) ? active : visible[0]?.key);
}

async function load(action = "preview") {
  const keys = [...selected];
  busy = true;
  el("account").disabled = el("refresh").disabled = el("limit").disabled = true;
  data = active = null;
  selected.clear();
  el("search").value = "";
  status();
  render();
  try {
    if (!el("account").value) {
      const accounts = await api({action:"accounts"});
      for (const [key, name] of Object.entries(accounts)) el("account").add(new Option(name, key));
      if (!el("account").value) throw Error("No private chats found. Start a chat and refresh this page.");
    }
    data = await api({account:el("account").value, action, keys, limit:el("limit").valueAsNumber});
    if (action !== "preview") {
      status((action === "export" ? "Saved " : "Removed ") + keys.length +
             (keys.length === 1 ? " example." : " examples.") + " File total: " + Object.keys(data.saved).length);
    }
  } catch (error) {
    status(error.message, true);
  } finally {
    busy = false;
    el("account").disabled = el("refresh").disabled = el("limit").disabled = false;
    render();
  }
}

el("account").onchange = () => { tab = "recent"; load(); };
el("limit").onchange = () => {
  if (!el("limit").reportValidity()) {
    el("limit").value = data?.limit ?? 20;
    return;
  }
  load();
};
el("limit").onkeydown = event => {
  if (event.key === "Enter") el("limit").blur();
};
el("refresh").onclick = () => load();
el("search").oninput = () => { selected.clear(); render(); };
el("select").onchange = () => toggle(active, el("select").checked);
el("clear").onclick = () => { selected.clear(); selection(); };
for (const name of ["recent", "saved"]) {
  el(name).onclick = () => {
    if (busy || tab === name) return;
    tab = name;
    selected.clear();
    el("search").value = "";
    status();
    render();
  };
}
for (const name of ["chat", "json"]) {
  el(name).onclick = () => {
    raw = name === "json";
    el("chat").setAttribute("aria-pressed", !raw);
    el("json").setAttribute("aria-pressed", raw);
    show(active);
  };
}
for (const [id, step] of [["prev",-1], ["next",1]]) {
  el(id).onclick = () => show(visible[visible.findIndex(item => item.key === active) + step].key, true);
}
el("action").onclick = () => {
  const remove = tab === "saved";
  const verb = remove ? "Remove" : "Export";
  el("prompt").textContent = verb + " " + selected.size + (selected.size === 1 ? " example?" : " examples?");
  el("explain").textContent = el("account").selectedOptions[0].text + " · " + data.file + ". " +
    (remove ? "This removes the selected rows from the local file. Chat history stays intact." :
     "Confirm you have permission to use these messages and have checked them for personal details and secrets.");
  el("commit").classList.toggle("danger", remove);
  el("commit").textContent = remove ? "Remove from file" : "Export to JSONL";
  el("confirm").showModal();
};
el("cancel").onclick = () => el("confirm").close();
el("commit").onclick = () => {
  el("confirm").close();
  load(tab === "recent" ? "export" : "remove");
};
load();
