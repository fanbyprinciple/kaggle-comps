"""Build the time-guarded copy of the fork: optional stages stop at DEADLINE_H, saved answers are kept."""
import json, shutil
from pathlib import Path
here = Path(__file__).resolve().parent
src = here.parent / "fork_ntl"
name = "name-that-llm-bi-cluster-fork.ipynb"
nb = json.loads((src / name).read_text())
cells = nb["cells"]
get = lambda i: "".join(cells[i]["source"])
def put(i, s): cells[i]["source"] = s.splitlines(keepends=True)

GUARD = '''if not FAST_COMMIT:
    # Time guard: Kaggle stops the rerun at 9 h and scores nothing. Every stage from here on is optional and
    # keeps the last validated submission.parquet if its worker dies, so stop the workers at DEADLINE_H.
    import signal
    import threading

    DEADLINE_H = 8.33

    def time_left():
        return DEADLINE_H * 3600 - (time.monotonic() - NOTEBOOK_STARTED)

    def _descendants(root):
        children = {}
        for entry in os.listdir("/proc"):
            if entry.isdigit():
                try:
                    with open(f"/proc/{entry}/stat") as stream:
                        parent = int(stream.read().rsplit(")", 1)[1].split()[1])
                except (OSError, IndexError, ValueError):
                    continue
                children.setdefault(parent, []).append(int(entry))
        found, queue = [], [root]
        while queue:
            for pid in children.get(queue.pop(), []):
                found.append(pid)
                queue.append(pid)
        return found

    def _watch():
        time.sleep(max(0.0, time_left()))
        print(f"TIME GUARD: {DEADLINE_H} h reached, stopping optional stages", flush=True)
        while True:
            for pid in _descendants(os.getpid()):
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
            time.sleep(2)

    threading.Thread(target=_watch, daemon=True).start()
    print(f"Time guard armed, base took {(time.monotonic() - NOTEBOOK_STARTED) / 3600:.2f} h, "
          f"{time_left() / 3600:.2f} h left for optional stages", flush=True)

'''
assert get(20).startswith("if not FAST_COMMIT:") and "V1_ENABLED = True" in get(20)
put(20, GUARD + get(20))
# do not even start a later stage once the deadline has passed
for i, anchor, new in [
    (38, "    if USE_KIMI:\n", "    if USE_KIMI and time_left() > 0:\n"),
    (40, "    _clm_report = _clm_member(", "    CLM_W = CLM_W if time_left() > 0 else 0\n    _clm_report = _clm_member("),
    (47, "    _cross = None\n", "    USE_ATLAS = USE_ATLAS and time_left() > 0\n    _cross = None\n"),
]:
    s = get(i); assert s.count(anchor) == 1, (i, s.count(anchor)); put(i, s.replace(anchor, new))
for i in (20, 38, 40, 47): compile(get(i), f"cell{i}", "exec")
(here / name).write_text(json.dumps(nb, indent=1, ensure_ascii=False))
shutil.copy(src / "kernel-metadata.json", here)
print("wrote", here / name)
