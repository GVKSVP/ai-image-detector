// AI Image Detector extension: right-click an image -> the image is fetched by the extension and sent to the
// detector server on this computer (default http://127.0.0.1:8000, start it with start_app.bat). The verdict
// is shown in a small card on the page and kept for the toolbar popup. Nothing is sent anywhere else.
const DEFAULTS = { server: "http://127.0.0.1:8000", mode: "balanced" };
const MAX_BYTES = 25 * 1024 * 1024;

async function settings() {
  return { ...DEFAULTS, ...(await chrome.storage.local.get(["server", "mode"])) };
}

chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.create({ id: "check-image", title: "Check if AI-generated", contexts: ["image"] });
});

chrome.contextMenus.onClicked.addListener(onMenu);

async function onMenu(info, tab) {
  if (info.menuItemId !== "check-image" || !tab) return;
  await show(tab.id, { state: "loading" });
  let payload;
  try {
    const result = await checkImage(info.srcUrl);
    payload = { state: "done", result, src: info.srcUrl.startsWith("data:") ? "(embedded image)" : info.srcUrl,
                thumb: info.srcUrl.length < 2_000_000 ? info.srcUrl : null };
  } catch (e) {
    payload = { state: "error", message: e.message };
  }
  await chrome.storage.local.set({ last: { ...payload, thumb: undefined, time: Date.now() } });
  setBadge(payload);
  await show(tab.id, payload);
}

// Fetch the image (the extension may read any site's images: host permission) and ask the detector.
async function checkImage(url) {
  const { server, mode } = await settings();
  let blob;
  try {
    const r = await fetch(url, { credentials: "include" });  // with the site's cookies, like the page itself
    if (!r.ok) throw new Error(`the website answered ${r.status}`);
    blob = await r.blob();
  } catch (e) {
    throw new Error(`Could not download the image (${e.message}).`);
  }
  if (blob.size > MAX_BYTES) throw new Error("The image is larger than 25 MB.");
  const form = new FormData();
  form.append("file", blob, "image");
  let resp;
  try {
    resp = await fetch(`${server}/analyze?explain=false&mode=${encodeURIComponent(mode)}`, { method: "POST", body: form });
  } catch (e) {
    throw new Error(`The detector is not running at ${server}. Start it (start_app.bat) and try again.`);
  }
  const body = await resp.json().catch(() => ({}));
  if (!resp.ok) throw new Error(typeof body.detail === "string" ? body.detail : `Detector error ${resp.status}`);
  return {
    verdict: body.verdict, prob: body.prob_ai_final ?? body.prob_ai, generator: body.likely_generator,
    basis: body.basis, mode: body.mode, reasons: (body.reasons || []).slice(0, 4),
  };
}

function setBadge(p) {
  const v = p.state === "done" ? p.result.verdict : "error";
  const [text, color] = { "AI-generated": ["AI", "#ef4444"], Real: ["OK", "#22c55e"], Uncertain: ["?", "#f59e0b"] }[v] || ["!", "#6b7280"];
  chrome.action.setBadgeText({ text });
  chrome.action.setBadgeBackgroundColor({ color });
}

async function show(tabId, payload) {
  try {
    await chrome.scripting.executeScript({ target: { tabId }, func: renderCard, args: [payload] });
  } catch (e) {
    // pages the extension can't draw on (browser pages, the extension store, PDF viewer): the popup has the result
  }
}

// Runs inside the page. Self-contained; a shadow root keeps the page's CSS out, and all text goes in as text.
function renderCard(p) {
  const ID = "ai-image-detector-card";
  let host = document.getElementById(ID);
  if (!host) {
    host = document.createElement("div");
    host.id = ID;
    host.style.cssText = "all:initial;position:fixed;top:16px;right:16px;z-index:2147483647;";
    host.attachShadow({ mode: "open" });
    document.documentElement.appendChild(host);
  }
  const root = host.shadowRoot;
  root.replaceChildren();
  const style = document.createElement("style");
  style.textContent = `
    .card{font:14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;width:320px;background:#121826;color:#e6e9f2;
      border:1px solid #263049;border-radius:14px;box-shadow:0 12px 40px rgba(0,0,0,.45);padding:14px 16px;}
    .top{display:flex;align-items:center;gap:8px;color:#8b93a7;font-size:12px;text-transform:uppercase;letter-spacing:.8px}
    .x{margin-left:auto;background:none;border:0;color:#8b93a7;font-size:18px;cursor:pointer;line-height:1}
    .v{font-size:22px;font-weight:800;margin:8px 0 2px}
    .head{display:flex;align-items:center;gap:12px}.head .v{margin:8px 0}
    .thumb{width:48px;height:48px;object-fit:cover;border-radius:8px;flex:none;background:#182033}
    .ai{color:#ef4444}.real{color:#22c55e}.unc{color:#f59e0b}.err{color:#ef4444}
    .sub{color:#8b93a7;font-size:13px}
    .bar{height:8px;border-radius:99px;background:linear-gradient(90deg,#22c55e,#f59e0b 50%,#ef4444);position:relative;margin:12px 0 4px}
    .mk{position:absolute;top:-4px;width:4px;height:16px;background:#fff;border-radius:2px;transform:translateX(-2px)}
    ul{margin:10px 0 0;padding-left:18px;font-size:12.5px;color:#c9cfdd} li{margin:3px 0}
    .spin{width:22px;height:22px;border:3px solid #263049;border-top-color:#6366f1;border-radius:50%;animation:s .8s linear infinite;margin:10px 0}
    @keyframes s{to{transform:rotate(360deg)}}`;
  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
  const card = el("div", "card");
  const top = el("div", "top", "AI Image Detector");
  const close = el("button", "x", "×");
  close.title = "Close";
  close.addEventListener("click", () => host.remove());
  top.append(close);
  card.append(top);
  const GEN = { stable_diffusion: "Stable Diffusion", midjourney: "Midjourney", openai: "OpenAI (DALL·E / GPT-Image)", gan: "GAN",
    other_diffusion: "Other diffusion", google: "Google (Imagen / Gemini)", flux: "FLUX", unknown: "unknown / newer generator" };
  if (p.state === "loading") {
    card.append(el("div", "spin"), el("div", "sub", "Checking the image with your local detector…"));
  } else if (p.state === "error") {
    card.append(el("div", "v err", "Could not check"), el("div", "sub", p.message));
  } else {
    const r = p.result;
    const cls = r.verdict === "AI-generated" ? "ai" : r.verdict === "Real" ? "real" : "unc";
    const head = el("div", "head");
    if (p.thumb) {
      const img = el("img", "thumb");
      img.src = p.thumb;  // the image that was checked (an <img> only displays it)
      img.alt = "";
      img.addEventListener("error", () => img.remove());  // e.g. the page's security policy forbids it
      head.append(img);
    }
    head.append(el("div", "v " + cls, `${r.verdict} · ${Math.round(r.prob * 100)}%`));
    card.append(head);
    const sub = r.verdict === "AI-generated" ? `Likely: ${GEN[r.generator] || r.generator || "unknown"}`
              : r.verdict === "Uncertain" ? "Too close to call" : "No signs of AI generation found";
    card.append(el("div", "sub", `${sub} · alert level ${r.mode}${r.basis !== "pixels" ? " · metadata used" : ""}`));
    const bar = el("div", "bar"), mk = el("div", "mk");
    mk.style.left = `${(r.prob * 100).toFixed(1)}%`;
    bar.append(mk);
    card.append(bar);
    const ul = el("ul");
    for (const t of r.reasons) ul.append(el("li", null, t));
    card.append(ul);
  }
  root.append(style, card);
}
