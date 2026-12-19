"""Range-extract members of the public DRAKES_data.zip, with per-chunk retry and URL re-resolution.

Usage: python -I tools/fetch_drakes_member2.py <outdir> <member> [<member> ...]
Prints member, size, sha256 on success.  Safe to re-run; writes <dest>.part then renames.
"""
import io, os, sys, time, zipfile, hashlib, subprocess

URL = ('https://www.dropbox.com/scl/fi/zi6egfppp0o78gr0tmbb1/DRAKES_data.zip'
       '?rlkey=yf7w0pm64tlypwsewqc01wmfq&st=xe8dzn8k&dl=1')


def resolve(url):
    return subprocess.run(['curl', '-sIL', '-o', '/dev/null', '-w', '%{url_effective}', url],
                          capture_output=True, text=True, check=True).stdout.strip()


class RangeFile(io.RawIOBase):
    def __init__(self, url, tries=8):
        self.orig, self.tries = url, tries
        self.url = resolve(url)
        self.size = self._length()
        self.pos = 0

    def _length(self):
        hdr = subprocess.run(['curl', '-sI', self.url], capture_output=True, text=True, check=True).stdout
        return int([l.split(':')[1] for l in hdr.splitlines() if l.lower().startswith('content-length')][-1])

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        rng = f'{self.pos}-{self.pos + n - 1}'
        for t in range(self.tries):
            try:
                r = subprocess.run(['curl', '-s', '--fail', '--max-time', '300', '-r', rng, self.url],
                                   capture_output=True)
                if r.returncode == 0 and len(r.stdout) == n:
                    b[:n] = r.stdout
                    self.pos += n
                    return n
            except Exception:
                pass
            time.sleep(min(2 ** t, 30))
            self.url = resolve(self.orig)          # session link may have expired
        raise IOError(f'range {rng} failed after {self.tries} tries')


def main():
    out, members = sys.argv[1], sys.argv[2:]
    z = zipfile.ZipFile(io.BufferedReader(RangeFile(URL), buffer_size=1 << 24))
    for m in members:
        info = z.getinfo(m)
        dest = os.path.join(out, m.split('/')[-1])
        h, done, t0 = hashlib.sha256(), 0, time.time()
        with z.open(info) as src, open(dest + '.part', 'wb') as dst:
            while chunk := src.read(1 << 22):
                dst.write(chunk); h.update(chunk); done += len(chunk)
                print(f'  {done/1e6:9.1f} / {info.file_size/1e6:.1f} MB  {done/max(time.time()-t0,1e-9)/1e6:5.1f} MB/s',
                      flush=True)
        if done != info.file_size:
            raise IOError(f'{m}: got {done} of {info.file_size}')
        os.replace(dest + '.part', dest)
        print(m, info.file_size, 'sha256', h.hexdigest(), flush=True)


main()
