#!/usr/bin/env python3
"""Download folders from a public SURFdrive share over WebDAV, checking every file's size.

    SURF_TOKEN=<share token> python download_surfdrive.py <dest_dir> <folder> [<folder> ...]

The share token is read from the environment so it never lands in git. Files that already exist with
the right size are skipped, so the job can be re-run after an interruption.
"""
import os
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

TOKEN = os.environ["SURF_TOKEN"]
BASE = f"https://surfdrive.surf.nl/public.php/dav/files/{TOKEN}/"
NS = {"d": "DAV:"}


def propfind(rel):
    req = urllib.request.Request(BASE + urllib.parse.quote(rel), method="PROPFIND", headers={"Depth": "1"})
    with urllib.request.urlopen(req, timeout=120) as r:
        root = ET.fromstring(r.read())
    prefix = urllib.parse.urlparse(BASE).path
    out = []
    for resp in root.findall("d:response", NS):
        href = urllib.parse.unquote(resp.find("d:href", NS).text)
        path = href[len(prefix):] if href.startswith(prefix) else href
        if path.rstrip("/") == rel.rstrip("/"):
            continue
        size = resp.find(".//d:getcontentlength", NS)
        out.append((path, path.endswith("/"), int(size.text) if size is not None else None))
    return out


def fetch(rel, dest, size):
    if os.path.exists(dest) and size is not None and os.path.getsize(dest) == size:
        return "skip"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    for attempt in range(5):
        try:
            with urllib.request.urlopen(BASE + urllib.parse.quote(rel), timeout=300) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(8 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            if size is not None and os.path.getsize(tmp) != size:
                raise IOError(f"size {os.path.getsize(tmp)} != {size}")
            os.replace(tmp, dest)
            return "ok"
        except Exception as e:  # noqa: BLE001
            print(f"  retry {attempt + 1} {rel}: {e}", flush=True)
            time.sleep(10 * (attempt + 1))
    raise SystemExit(f"FAILED {rel}")


def walk(rel, dest_root):
    n = 0
    for path, is_dir, size in propfind(rel):
        if is_dir:
            n += walk(path, dest_root)
        else:
            st = fetch(path, os.path.join(dest_root, path), size)
            print(f"  {st:4s} {path} ({(size or 0) / 1e6:.1f} MB)", flush=True)
            n += 1
    return n


if __name__ == "__main__":
    dest_root = sys.argv[1]
    for folder in sys.argv[2:]:
        t = time.time()
        n = walk(folder.rstrip("/") + "/", dest_root)
        print(f"DONE {folder}: {n} files in {time.time() - t:.0f} s", flush=True)
