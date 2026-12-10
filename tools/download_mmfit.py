"""Download only the parts of MM-Fit that training needs (labels, 2D and 3D poses), not the whole 1.7 GB zip."""
import csv, io, json, zipfile
from pathlib import Path
import requests
URL = "https://s3.eu-west-2.amazonaws.com/vradu.uk/mm-fit.zip"


class Remote(io.RawIOBase):
    def __init__(self): self.n, self.p = int(requests.head(URL).headers["Content-Length"]), 0
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.p
    def seek(self, o, w=0): self.p = (0, self.p, self.n)[w] + o; return self.p
    def readinto(self, b):
        end = min(self.p + len(b), self.n) - 1
        if end < self.p: return 0
        d = requests.get(URL, headers={"Range": f"bytes={self.p}-{end}"}).content
        b[:len(d)] = d; self.p += len(d); return len(d)


out = Path("data/raw/mmfit"); out.mkdir(parents=True, exist_ok=True); Path("data/kpts").mkdir(exist_ok=True); labels = {}
z = zipfile.ZipFile(io.BufferedReader(Remote(), 1 << 20))
for i in z.infolist():
    name = i.filename.split("/")[-1]
    if "__MACOSX" in i.filename: continue
    if name.endswith("_labels.csv"):
        labels[name[:3]] = [[int(a), int(b), int(c), d.strip()] for a, b, c, d in csv.reader(io.StringIO(z.read(i).decode()))]
    elif name.endswith(("pose_2d.npy", "pose_3d.npy")) and not (out / name).exists():
        (out / name).write_bytes(z.read(i)); print(name, flush=True)
json.dump(labels, open("data/mmfit_labels.json", "w"))
