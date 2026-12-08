const DEFAULTS = { server: "http://127.0.0.1:8000", mode: "balanced" };
const $ = (id) => document.getElementById(id);

async function load() {
  const s = { ...DEFAULTS, ...(await chrome.storage.local.get(["server", "mode", "last"])) };
  $("server").value = s.server;
  $("mode").value = s.mode;
  $("open").href = s.server + "/";
  status(s.server);
  showLast(s.last);
  chrome.action.setBadgeText({ text: "" });
}

async function status(server) {
  try {
    const h = await (await fetch(server + "/health", { signal: AbortSignal.timeout(3000) })).json();
    $("dot").className = "dot ok";
    $("statusText").textContent = `Detector running (${String(h.device).toUpperCase()})`;
  } catch {
    $("dot").className = "dot bad";
    $("statusText").textContent = "Detector not running: start it with start_app.bat";
  }
}

function showLast(last) {
  if (!last) return;
  const box = $("last");
  box.hidden = false;
  box.replaceChildren();
  const add = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; e.textContent = text; box.append(e); };
  add("div", "muted", `Last check, ${new Date(last.time).toLocaleTimeString()}`);
  if (last.state === "done") {
    const r = last.result;
    const cls = r.verdict === "AI-generated" ? "ai" : r.verdict === "Real" ? "real" : "unc";
    add("div", "v " + cls, `${r.verdict} · ${Math.round(r.prob * 100)}%`);
    if (r.reasons?.length) add("div", null, r.reasons[0]);
    add("div", "muted", last.src);
  } else if (last.state === "error") {
    add("div", "v err", "Could not check");
    add("div", null, last.message);
  }
}

$("save").addEventListener("click", async () => {
  let server = $("server").value.trim().replace(/\/+$/, "");
  if (!/^https?:\/\/[^\s/]+/.test(server)) { $("statusText").textContent = "The address must start with http:// or https://"; return; }
  await chrome.storage.local.set({ server, mode: $("mode").value });
  $("open").href = server + "/";
  $("save").textContent = "Saved";
  setTimeout(() => ($("save").textContent = "Save"), 1200);
  status(server);
});
$("mode").addEventListener("change", () => chrome.storage.local.set({ mode: $("mode").value }));

load();
