"""Build an incremental OCI archive against an existing containerd image."""
import gzip, hashlib, io, json, subprocess, tarfile, uuid
from pathlib import Path
base = "swr.cn-southwest-2.myhuaweicloud.com/dataartsfabric/xds:master_bnt3_deepseek.20261207180827.BNT3.x86_64"
digest = "sha256:a7c04d5318c3ca6d3205d89002d6624490d24ed0e247550c6267f50b3b959aa6"
ctr = ["ctr", "-n", "k8s.io"]
prefix = "/usr/local/lib/python3.12/dist-packages/"
runner = "vllm/v1/worker/gpu/model_runner.py"
def get(d):
    data = subprocess.check_output(ctr+["content","get",d])
    assert "sha256:"+hashlib.sha256(data).hexdigest()==d
    return json.loads(data)

def add(t, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    t.addfile(info, io.BytesIO(data))

def blob(t, data, kind):
    if not isinstance(data, bytes):
        data = json.dumps(data, separators=(",",":")).encode()
    h = hashlib.sha256(data).hexdigest()
    add(t, "blobs/sha256/"+h, data)
    return {"mediaType":kind,"size":len(data),"digest":"sha256:"+h}

manifest = get(digest)
cfg = get(manifest["config"]["digest"])
out = Path("model_runner.patched")
out.write_bytes(subprocess.check_output(ctr+["run","--rm",base,"hs-read-"+uuid.uuid4().hex,"cat",prefix+runner]))
subprocess.run(["python3","patch.py",str(out)],check=True)
buf = io.BytesIO()
with tarfile.open(fileobj=buf,mode="w") as layer:
    add(layer,(prefix+runner).lstrip("/"),out.read_bytes())
    add(layer,(prefix+"xds_hs.py").lstrip("/"),Path("xds_hs.py").read_bytes())
    for f in ["assemble.py","test_capture.py"]:
        add(layer,"opt/hidden-states/"+f,Path(f).read_bytes())
out.unlink()
raw = buf.getvalue()
h = hashlib.sha256(raw).hexdigest()
name = "localhost/xds:hs-1214-"+h[:10]
cfg["rootfs"]["diff_ids"].append("sha256:"+h)
cfg.setdefault("history",[]).append({"created_by":"XDS online native aux capture"})
with tarfile.open("hs-delta.tar","w") as t:
    manifest["layers"].append(blob(t,gzip.compress(raw,mtime=0),"application/vnd.docker.image.rootfs.diff.tar.gzip"))
    manifest["config"]=blob(t,cfg,manifest["config"]["mediaType"])
    ref=blob(t,manifest,manifest["mediaType"])
    ref["annotations"]={"io.containerd.image.name":name,"org.opencontainers.image.ref.name":name.split(":")[-1]}
    add(t,"oci-layout",b'{"imageLayoutVersion":"1.0.0"}')
    add(t,"index.json",json.dumps({"schemaVersion":2,"manifests":[ref]}).encode())
subprocess.run(ctr+["images","import","hs-delta.tar"],check=True)
Path("IMAGE").write_text(name+"\n")
print(name,ref["digest"])
