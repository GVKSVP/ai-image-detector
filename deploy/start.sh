#!/bin/sh
# Starts the detector.   MODE=api | app | all   (default: all)
#   api : FastAPI on 0.0.0.0:$API_PORT (8000), with the website at /
#   app : Streamlit on 0.0.0.0:$APP_PORT (8501), talking to $API_URL
#   all : both in one container; the API listens on 127.0.0.1 only (single public port = $APP_PORT)
# Weights: mount a folder at /app/checkpoints, or set MODEL_URL (https only) to fetch them at start.
#   MODEL_URL   https URL of the .pt file        MODEL_SHA256  optional hex digest to verify
#   CALIB_URL   optional https URL of the matching .calib.json
#   MODEL_TOKEN optional bearer token (private Hugging Face repo); never sent to another host
#   CHECKPOINT  where the model file lives (default /app/checkpoints/v2/best.pt, where training saves it)
# Several files (e.g. the ensemble: its .ens.json spec, calibration and the members' weights):
#   MODEL_BASE_URL  https URL of a folder laid out like checkpoints/ (e.g. .../resolve/main)
#   MODEL_FILES     space-separated paths in it, each optionally =<sha256>; saved under /app/checkpoints/<path>
#                   e.g. "ensemble/v2v3.ens.json ensemble/v2v3.ens.calib.json v2/best.pt=<hex> v3/best.pt=<hex>"
#                   with CHECKPOINT=/app/checkpoints/ensemble/v2v3.ens.json
set -eu
cd /app
MODE="${MODE:-all}"
API_PORT="${API_PORT:-8000}"
APP_PORT="${APP_PORT:-8501}"
export CHECKPOINT="${CHECKPOINT:-/app/checkpoints/v2/best.pt}"
export CHECKPOINT_DIR="${CHECKPOINT_DIR:-/app/checkpoints}"

fetch_weights() {
  python - <<'PY'
import hashlib, os, sys, urllib.parse, urllib.request

MIN, MAX = 10 * 2**20, 2 * 2**30          # a real checkpoint is ~340 MB
token = os.environ.get("MODEL_TOKEN")
first_host = None

class Https(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urllib.parse.urlparse(newurl).scheme != "https":
            raise SystemExit("refusing a non-https redirect")
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlparse(newurl).hostname != first_host:
            new.headers.pop("Authorization", None)   # don't leak the token to a CDN host
        return new

def get(url, dest, limit):
    global first_host
    u = urllib.parse.urlparse(url)
    if u.scheme != "https":
        sys.exit(f"URL must be https: {u.scheme}://...")
    first_host = u.hostname
    req = urllib.request.Request(url, headers={"User-Agent": "detector-start"})
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp, h, n = dest + ".part", hashlib.sha256(), 0
    with urllib.request.build_opener(Https).open(req, timeout=60) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            n += len(chunk)
            if n > limit:
                os.remove(tmp); sys.exit("download larger than the allowed size")
            h.update(chunk); f.write(chunk)
    return tmp, h.hexdigest(), n

ckpt = os.environ["CHECKPOINT"]
if not os.path.exists(ckpt) and os.environ.get("MODEL_URL"):
    tmp, digest, n = get(os.environ["MODEL_URL"], ckpt, MAX)
    want = os.environ.get("MODEL_SHA256", "").lower()
    if n < MIN or (want and digest != want):
        os.remove(tmp); sys.exit(f"bad model download (size {n}, sha256 {digest})")
    os.replace(tmp, ckpt)
    print(f"model downloaded: {n/2**20:.0f} MB, sha256 {digest}", flush=True)
calib = os.path.splitext(ckpt)[0] + ".calib.json"
if os.environ.get("CALIB_URL") and not os.path.exists(calib):
    tmp, _, _ = get(os.environ["CALIB_URL"], calib, 1 << 20)
    os.replace(tmp, calib)

base, root = os.environ.get("MODEL_BASE_URL", ""), os.environ["CHECKPOINT_DIR"]
for item in os.environ.get("MODEL_FILES", "").split():
    rel, _, want = item.partition("=")
    parts = rel.split("/")
    if not base or not rel or rel.startswith("/") or "\\" in rel or any(x in ("", ".", "..") for x in parts):
        sys.exit(f"MODEL_FILES: bad entry {item!r} (needs MODEL_BASE_URL and a plain relative path)")
    dest = os.path.join(root, *parts)
    if os.path.exists(dest):
        continue
    weights = rel.endswith(".pt")
    tmp, digest, n = get(base.rstrip("/") + "/" + urllib.parse.quote(rel), dest, MAX if weights else 64 * 2**20)
    if (weights and n < MIN) or (want and digest != want.lower()):
        os.remove(tmp); sys.exit(f"bad download of {rel} (size {n}, sha256 {digest})")
    os.replace(tmp, dest)
    print(f"downloaded {rel}: {n/2**20:.1f} MB, sha256 {digest}", flush=True)

if ckpt.endswith(".ens.json") and os.path.exists(ckpt):  # an ensemble: its members are paths relative to /app
    import json
    missing = [m for m in json.load(open(ckpt, encoding="utf-8"))["members"] if not os.path.exists(m)]
    if missing:
        sys.exit(f"ensemble {ckpt}: member files missing: {missing} (add them to MODEL_FILES or the mount)")
PY
}

if [ "$MODE" != "app" ]; then
  if [ -n "${MODEL_URL:-}${CALIB_URL:-}${MODEL_FILES:-}" ] || case "$CHECKPOINT" in *.ens.json) [ -f "$CHECKPOINT" ];; *) false;; esac; then
    fetch_weights   # fetches only what is missing; checks an ensemble's members
  fi
  if [ ! -f "$CHECKPOINT" ]; then
    echo "No model at $CHECKPOINT. Mount your checkpoints folder at /app/checkpoints (and set CHECKPOINT), or set MODEL_URL (one file) or MODEL_BASE_URL + MODEL_FILES." >&2
    exit 1
  fi
fi

streamlit_run() {
  exec streamlit run app/streamlit_app.py --server.address 0.0.0.0 --server.port "$APP_PORT" \
    --server.headless true --browser.gatherUsageStats false \
    --server.enableXsrfProtection false --server.enableCORS false
}

case "$MODE" in
  api) exec uvicorn api.main:app --host 0.0.0.0 --port "$API_PORT" ;;
  app) streamlit_run ;;
  all)
    uvicorn api.main:app --host 127.0.0.1 --port "$API_PORT" &
    API_PID=$!
    export API_URL="http://127.0.0.1:$API_PORT"
    trap 'kill $API_PID 2>/dev/null' EXIT TERM INT
    # wait until the model is loaded (up to 5 min) so the first page load doesn't show "cannot reach API"
    python - <<'PY'
import os, time, urllib.request
url = f"http://127.0.0.1:{os.environ.get('API_PORT','8000')}/health"
for _ in range(150):
    try:
        urllib.request.urlopen(url, timeout=2); break
    except Exception:
        time.sleep(2)
PY
    kill -0 "$API_PID" 2>/dev/null || { echo "API failed to start" >&2; exit 1; }
    streamlit_run ;;
  *) echo "MODE must be api, app or all" >&2; exit 2 ;;
esac
