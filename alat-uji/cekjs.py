import re, subprocess, sys
sys.path.insert(0, sys.argv[1]); import export_viewer as ev
m = re.search(r'<script type="module">(.*?)</script>', ev.HTML, re.S)
open("/tmp/viewer_mod.mjs", "w").write(m.group(1))
r = subprocess.run(["node", "--check", "/tmp/viewer_mod.mjs"], capture_output=True, text=True)
print("node --check:", "OK" if r.returncode == 0 else r.stderr)
