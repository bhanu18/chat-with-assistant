"use strict";
const el = id => document.getElementById(id);
const oauthResult = new URLSearchParams(location.search).get("gmail");
if (location.hash) {
  sessionStorage.setItem("frontend-session", location.hash.slice(1));
  sessionStorage.removeItem("gmail-flow");
}
if (location.hash || location.search) history.replaceState(null, "", "/");
let identity, expiresAt;

async function api(request, path) {
  const response = await fetch(path, {
    method: "POST",
    headers: {"Content-Type": "application/json", "X-Session": sessionStorage.getItem("frontend-session") || ""},
    body: JSON.stringify(request)
  });
  if (response.status === 403 && path !== "/api/login") {
    resetSession();
    throw Error("Session expired. Sign in again.");
  }
  const result = await response.json();
  if (!response.ok) throw Error(result.error || "Unable to complete this request.");
  return result;
}

function resetSession() {
  sessionStorage.removeItem("frontend-session");
  sessionStorage.removeItem("gmail-flow");
  document.body.hidden = true;
  location.replace("/");
}

el("logout").onclick = async () => {
  try { await api({}, "/api/logout"); }
  finally { resetSession(); }
};

el("signin-form").onsubmit = async event => {
  event.preventDefault();
  const code = el("gmail-code").value.trim();
  el("signin-button").disabled = true;
  el("login-error").textContent = "";
  try {
    const result = await api({code}, "/api/login");
    sessionStorage.setItem("frontend-session", result.session);
    el("gmail-code").value = "";
    await start();
  } catch (error) {
    el("login-error").textContent = error.message;
    el("gmail-code").select();
  } finally {
    el("signin-button").disabled = false;
  }
};

async function start() {
  if (!sessionStorage.getItem("frontend-session")) {
    el("login").hidden = false;
    return;
  }
  try {
    identity = await api({}, "/api/session");
  } catch (error) {
    el("login").hidden = false;
    el("login-error").textContent = error.message;
    return;
  }
  const admin = identity.role === "admin";
  expiresAt = Date.now() + identity.remaining * 1000;
  setTimeout(resetSession, identity.remaining * 1000);
  el("login").hidden = el("local").hidden = true;
  el("identity").hidden = false;
  el("role").textContent = admin ? "Admin" : "User";
  el("role-icon").setAttribute("href", admin ? "#shield" : "#user");
  el("identity-id").textContent = identity.telegram ? "ID " + identity.telegram : "Local session";
  el("navigation").hidden = !admin || !identity.telegram;
  navigate(admin && !oauthResult ? "all" : "mine", oauthResult);
}

window.addEventListener("pageshow", event => {
  if (event.persisted) location.reload();
});
document.addEventListener("visibilitychange", () => {
  if (!document.hidden && Date.now() >= expiresAt) resetSession();
});

const pages = ["all", "mine"];
for (const name of pages) el("nav-" + name).onclick = () => navigate(name);

function navigate(name, consent) {
  if (name !== "mine" && identity.role !== "admin") return;
  if (name === "mine" && !identity.telegram) name = "all";
  for (const page of pages) {
    el(page).hidden = page !== name;
    el("nav-" + page).setAttribute("aria-pressed", page === name);
  }
  document.title = el(name).querySelector("h1").textContent + " · Chat with Agent";
  if (name === "all") loadAccounts();
  if (name === "mine") gmailAction("status", consent);
}

let accounts = [], filter = "all";
const permissions = {read: "Read only", drafts: "Read and draft"};
function badge(node, status) {
  node.className = "badge " + status;
  node.textContent = permissions[status] ? "Connected" :
    status === "unavailable" ? "Unavailable" : "Disconnected";
}

function renderAccounts() {
  const query = el("filter").value.trim().toLowerCase();
  const rows = accounts.filter(item =>
    (filter === "all" || (filter === "connected" ? permissions[item.status] : item.status === filter)) &&
    (item.telegram.includes(query) || item.address.toLowerCase().includes(query)));
  el("accounts").replaceChildren();
  for (const item of rows) {
    const row = el("accounts").insertRow();
    const id = row.insertCell();
    id.textContent = item.telegram;
    if (item.telegram === identity.telegram) id.append(" (you)");
    row.insertCell().textContent = !item.allowed ? "Removed" : item.role === "admin" ? "Admin" : "User";
    const address = row.insertCell();
    if (item.address) address.append(document.querySelector(".mail-icon svg").cloneNode(true));
    address.append(item.address || "—");
    row.insertCell().textContent = permissions[item.status] || "—";
    const state = document.createElement("span");
    badge(state, item.status);
    row.insertCell().append(state);
  }
  el("inventory-info").textContent = rows.length ? rows.length + " of " + accounts.length + " accounts" :
    accounts.length ? "No accounts match these filters." : "No Telegram accounts found.";
}

async function loadAccounts() {
  if (el("reload-all").disabled) return;
  el("reload-all").disabled = true;
  el("inventory-info").textContent = "Loading accounts…";
  try {
    accounts = (await api({}, "/api/connections")).accounts;
    renderAccounts();
  } catch (error) {
    accounts = [];
    el("accounts").replaceChildren();
    el("inventory-info").textContent = error.message;
  } finally {
    el("reload-all").disabled = false;
  }
}

el("reload-all").onclick = loadAccounts;
el("filter").oninput = renderAccounts;
for (const button of el("filters").children) {
  button.onclick = () => {
    filter = button.dataset.filter;
    for (const option of el("filters").children) option.setAttribute("aria-pressed", button === option);
    renderAccounts();
  };
}

let gmailFlow = "";
function gmailScreen(info, buttons) {
  el("gmail-info").textContent = info;
  el("gmail-error").textContent = "";
  el("gmail-actions").replaceChildren();
  for (const [label, action, style] of buttons) {
    const button = document.createElement("button");
    button.textContent = label;
    button.className = style || "secondary";
    button.onclick = typeof action === "function" ? action : () => gmailAction(action);
    el("gmail-actions").append(button);
  }
}

function showGmail(result) {
  const status = result.address ? (result.compose ? "drafts" : "read") : "disconnected";
  el("address").textContent = result.address ? result.address + " · " + permissions[status] : "Google Mail";
  badge(el("gmail-status"), status);
  if (result.pending) {
    gmailScreen("Link " + result.pending + " to Telegram ID " + result.telegram + "?\n" +
      (result.drafts ? "Read and prepare drafts." : "Read only.") +
      (result.address ? " This replaces the connection to " + result.address + "." : "") +
      "\nMail you request will be stored in local chat history.",
      [["Cancel", "status"], [result.address ? "Replace connection" : "Confirm connection", "confirm", "primary"]]);
  } else if (result.address) {
    const disconnect = () => gmailScreen("Disconnect " + result.address + " from this bot? Local chat history will remain.",
      [["Cancel", "status"], ["Disconnect", "disconnect", "primary danger"]]);
    gmailScreen("Ask your assistant to find or summarize messages in Telegram. " +
      "Google’s draft permission also allows sending. This bot only saves drafts after you approve them.",
      [["Disconnect", disconnect, "remove"], ["Reconnect read-only", "read"],
       [result.compose ? "Reconnect with drafts" : "Enable drafts", "compose", "primary"]]);
  } else {
    gmailScreen("Find emails and summarize threads in Telegram. Start with read-only access. You can enable drafts later.",
      [["Connect Gmail", "read", "primary"]]);
  }
}

async function gmailAction(action, consent) {
  if (el("reload-mine").disabled) return;
  el("reload-mine").disabled = true;
  const flow = action === "status" ? (consent && sessionStorage.getItem("gmail-flow")) || "" : gmailFlow;
  sessionStorage.removeItem("gmail-flow");
  gmailScreen("Checking connection…", []);
  try {
    let result = await api({action, flow}, "/api/gmail");
    if (result.url) {
      sessionStorage.setItem("gmail-flow", flow);
      location.assign(result.url);
      return;
    }
    let notice = "";
    if ("saved" in result) {
      notice = result.saved ? "Gmail connected." :
        "Disconnected locally. You can also revoke access in your Google account.";
      result = await api({action: "status"}, "/api/gmail");
    }
    gmailFlow = result.flow;
    showGmail(result);
    if (notice) el("gmail-info").prepend(notice + "\n");
    if (consent === "failed") el("gmail-error").textContent =
      "Consent failed or was cancelled. For drafts, select the connected Google account.";
  } catch (error) {
    el("address").textContent = "";
    badge(el("gmail-status"), "unavailable");
    gmailScreen("", [["Try again", "status", "primary"]]);
    el("gmail-error").textContent = error.message;
  } finally {
    el("reload-mine").disabled = false;
  }
}
el("reload-mine").onclick = () => gmailAction("status");
start();
