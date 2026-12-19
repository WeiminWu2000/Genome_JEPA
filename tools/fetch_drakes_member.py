"""Extract selected members of the public DRAKES_data.zip via HTTP range requests (no full download)."""
import io, sys, zipfile, hashlib, json, urllib.request
URL = 'https://www.dropbox.com/scl/fi/zi6egfppp0o78gr0tmbb1/DRAKES_data.zip?rlkey=yf7w0pm64tlypwsewqc01wmfq&st=xe8dzn8k&dl=1'
class RangeFile(io.RawIOBase):
    def __init__(self, url):
        import subprocess
        self.url = subprocess.run(['curl','-sIL','-o','/dev/null','-w','%{url_effective}',url],capture_output=True,text=True,check=True).stdout
        hdr = subprocess.run(['curl','-sI',self.url],capture_output=True,text=True,check=True).stdout
        self.size = int([l.split(':')[1] for l in hdr.splitlines() if l.lower().startswith('content-length')][-1]); self.pos = 0
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos
    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0: return 0
        import subprocess
        data = subprocess.run(['curl','-s','--fail','-r',f'{self.pos}-{self.pos+n-1}',self.url],capture_output=True,check=True).stdout
        b[:len(data)] = data; self.pos += len(data); return len(data)
out = sys.argv[1]; members = sys.argv[2:]
f = io.BufferedReader(RangeFile(URL), buffer_size=1 << 24)
z = zipfile.ZipFile(f)
names = z.namelist()
json.dump([[i.filename, i.file_size, i.CRC] for i in z.infolist()], open(f'{out}/archive_listing.json', 'w'), indent=0)
for m in members:
    info = z.getinfo(m); h = hashlib.sha256(); dest = f"{out}/{m.split('/')[-1]}"
    with z.open(info) as src, open(dest, 'wb') as dst:
        while chunk := src.read(1 << 22): dst.write(chunk); h.update(chunk)
    print(m, info.file_size, 'crc_ok', 'sha256', h.hexdigest())
