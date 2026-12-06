#!/bin/sh
# Starts the detector.   MODE=api | app | all   (default: all)
#   api : FastAPI on 0.0.0.0:$API_PORT (8000)
#   app : Streamlit on 0.0.0.0:$APP_PORT (8501), talking to $API_URL
#   all : both in one container; the API listens on 127.0.0.1 only (single public port = $APP_PORT)
# Weights: mount a folder at /app/checkpoints, or set MODEL_URL (https only) to fetch them at start.
#   MODEL_URL   https URL of the .pt file        MODEL_SHA256  optional hex digest to verify
#   CALIB_URL   optional https URL of the matching .calib.json
#   MODEL_TOKEN optional bearer token (private Hugging Face repo); never sent to another host
#   CHECKPOINT  where the model file lives (default /app/checkpoints/v2/best.pt, where training saves it)
set -eu
cd /app
MODE="${MODE:-all}"
API_PORT="${API_PORT:-8000}"
APP_PORT="${APP_PORT:-8501}"
export CHECKPOINT="${CHECKPOINT:-/app/checkpoints/v2/best.pt}"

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
if not os.path.exists(ckpt):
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
PY
}

if [ "$MODE" != "app" ]; then
  if [ ! -f "$CHECKPOINT" ]; then
    if [ -n "${MODEL_URL:-}" ]; then
      fetch_weights
    else
      echo "No model at $CHECKPOINT. Mount your checkpoints folder at /app/checkpoints (and set CHECKPOINT) or set MODEL_URL." >&2
      exit 1
    fi
  elif [ -n "${CALIB_URL:-}" ]; then
    fetch_weights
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
