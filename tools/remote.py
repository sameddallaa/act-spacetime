import base64
import json
import os
import sys
import time
import uuid
from pathlib import Path

import requests
import websocket
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
REMOTE_DIR = "steering"

http = requests.Session()
retry = Retry(total=8, backoff_factor=2, status_forcelist=[500, 502, 503, 504],
              allowed_methods=None, raise_on_status=False)
http.mount("https://", HTTPAdapter(max_retries=retry))


def base_url():
    url = os.environ.get("KAGGLE_JUPYTER_URL") or (ROOT / ".jupyter_url").read_text().strip()
    return url.rstrip("/")


class Kernel:
    def __init__(self, kernel_id=None):
        self.url = base_url()
        if kernel_id is None:
            r = http.post(f"{self.url}/api/kernels", json={"name": "python3"})
            r.raise_for_status()
            kernel_id = r.json()["id"]
        self.id = kernel_id
        self.session = uuid.uuid4().hex
        self.reconnect()

    def reconnect(self):
        ws_url = self.url.replace("https://", "wss://").replace("http://", "ws://")
        self.ws = websocket.create_connection(f"{ws_url}/api/kernels/{self.id}/channels", timeout=None)

    def run(self, code, echo=True):
        msg_id = uuid.uuid4().hex
        msg = {
            "header": {"msg_id": msg_id, "username": "", "session": self.session,
                       "msg_type": "execute_request", "version": "5.3"},
            "parent_header": {}, "metadata": {}, "channel": "shell",
            "content": {"code": code, "silent": False, "store_history": True,
                        "user_expressions": {}, "allow_stdin": False, "stop_on_error": True},
        }
        self.ws.send(json.dumps(msg))
        out, error = [], None
        while True:
            reply = json.loads(self.ws.recv())
            if reply.get("parent_header", {}).get("msg_id") != msg_id:
                continue
            kind, content = reply["msg_type"], reply["content"]
            text = None
            if kind == "stream":
                text = content["text"]
            elif kind in ("execute_result", "display_data"):
                text = content["data"].get("text/plain", "") + "\n"
            elif kind == "error":
                error = "\n".join(content["traceback"])
                text = error
            elif kind == "status" and content["execution_state"] == "idle":
                break
            if text:
                out.append(text)
                if echo:
                    sys.stdout.write(text)
                    sys.stdout.flush()
        if error:
            raise RuntimeError("remote error")
        return "".join(out)

    def shutdown(self):
        try:
            self.ws.close()
            http.delete(f"{self.url}/api/kernels/{self.id}", timeout=30)
        except OSError:
            pass


def put_file(local, remote):
    url = base_url()
    data = Path(local).read_bytes()
    body = {"type": "file", "format": "base64", "content": base64.b64encode(data).decode()}
    if local.suffix == ".ipynb":
        body = {"type": "notebook", "format": "json", "content": json.loads(data)}
    r = http.put(f"{url}/api/contents/{remote}", json=body)
    r.raise_for_status()


def mkdir(remote):
    http.put(f"{base_url()}/api/contents/{remote}", json={"type": "directory"}).raise_for_status()


def get_file(remote, local):
    params = {"content": 1}
    if Path(remote).suffix and not remote.endswith(".ipynb"):
        params["type"] = "file"
    r = http.get(f"{base_url()}/api/contents/{remote}", params=params)
    r.raise_for_status()
    item = r.json()
    local = Path(local)
    local.parent.mkdir(parents=True, exist_ok=True)
    if item["type"] == "directory":
        for child in item["content"]:
            if child["name"] in ("cache", ".ipynb_checkpoints"):
                continue
            get_file(child["path"], local / child["name"])
    elif item["type"] == "notebook":
        local.write_text(json.dumps(item["content"], indent=1, ensure_ascii=False), encoding="utf-8")
    elif item["format"] == "base64":
        local.write_bytes(base64.b64decode(item["content"]))
    else:
        local.write_text(item["content"], encoding="utf-8")


def push():
    mkdir(REMOTE_DIR)
    for folder in ["steer", "data", "notebooks"]:
        mkdir(f"{REMOTE_DIR}/{folder}")
        for f in sorted((ROOT / folder).glob("*")):
            if f.is_file() and f.suffix in (".py", ".json", ".ipynb"):
                put_file(f, f"{REMOTE_DIR}/{folder}/{f.name}")
    mkdir(f"{REMOTE_DIR}/results")


def push_results(folder="results/safety"):
    dirs = [ROOT / folder] + [p for p in (ROOT / folder).rglob("*") if p.is_dir()]
    for d in sorted(dirs, key=lambda p: len(p.parts)):
        mkdir(f"{REMOTE_DIR}/{d.relative_to(ROOT).as_posix()}")
    for f in sorted((ROOT / folder).rglob("*")):
        if f.is_file() and f.suffix in (".pt", ".csv", ".json"):
            put_file(f, f"{REMOTE_DIR}/{f.relative_to(ROOT).as_posix()}")


def remote_root(kernel):
    return kernel.run(f"import os; print(os.path.abspath('{REMOTE_DIR}'))", echo=False).strip()


def run_notebook(name, timeout=21600):
    push()
    k = Kernel()
    try:
        path = remote_root(k)
        cmd = (f"jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout={timeout}"
               f" notebooks/{name} > /tmp/nb.log 2>&1; echo $? > /tmp/nb.code")
        k.run(
            "import subprocess, os\n"
            "if os.path.exists('/tmp/nb.code'): os.remove('/tmp/nb.code')\n"
            f"subprocess.Popen(['sh', '-c', {cmd!r}], cwd='{path}', start_new_session=True)", echo=False)
    finally:
        k.shutdown()
    return wait_notebook(name)


def wait_notebook(name):
    k = None
    polls = 0
    while True:
        time.sleep(30)
        polls += 1
        if polls % 10 == 0:
            try:
                get_file(f"{REMOTE_DIR}/results", ROOT / "results")
            except Exception:
                pass
        try:
            k = k or Kernel()
            code = k.run("import os; print(open('/tmp/nb.code').read().strip() if os.path.exists('/tmp/nb.code') else '')",
                         echo=False).strip()
        except Exception:
            if k:
                k.shutdown()
            k = None
            time.sleep(60)
            continue
        if code:
            break
    print(k.run("print(open('/tmp/nb.log').read()[-3000:])", echo=False))
    k.shutdown()
    get_file(f"{REMOTE_DIR}/notebooks/{name}", ROOT / "notebooks" / name)
    get_file(f"{REMOTE_DIR}/results", ROOT / "results")
    return int(code)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1]
    if cmd == "push":
        push()
    elif cmd == "push-results":
        push_results()
    elif cmd == "nb":
        sys.exit(run_notebook(sys.argv[2]))
    elif cmd == "wait":
        sys.exit(wait_notebook(sys.argv[2]))
    elif cmd == "exec":
        saved = ROOT / ".kernel_id"
        kid = saved.read_text().strip() if saved.exists() else None
        alive = kid and http.get(f"{base_url()}/api/kernels/{kid}").ok
        k = Kernel(kid if alive else None)
        saved.write_text(k.id)
        src = sys.argv[2]
        k.run(Path(src).read_text(encoding="utf-8") if Path(src).exists() else src)
    elif cmd == "stop":
        Kernel((ROOT / ".kernel_id").read_text().strip()).shutdown()
        (ROOT / ".kernel_id").unlink()
    elif cmd == "pull":
        get_file(f"{REMOTE_DIR}/results", ROOT / "results")
