"""Pack files into a fixture archive as the repo's reference fixtures are packed: a ustar archive with sorted member
names, owner 0, mode 0644 and mtime 0, each member's bytes unchanged, compressed with gzip -9n.

    python3 pack.py OUT.tar.gz MEMBER=SOURCE [MEMBER=SOURCE ...]

Prints each member's sha256 and the archive's.
"""

import gzip
import hashlib
import io
import sys
import tarfile
from pathlib import Path


def main() -> None:
    out = Path(sys.argv[1])
    members = dict(arg.split("=", 1) for arg in sys.argv[2:])
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        for name in sorted(members):
            data = Path(members[name]).read_bytes()
            info = tarfile.TarInfo(name)
            info.size, info.mode, info.mtime, info.uid, info.gid, info.uname, info.gname = len(data), 0o644, 0, 0, 0, "", ""
            archive.addfile(info, io.BytesIO(data))
            print(hashlib.sha256(data).hexdigest(), len(data), name)
    with open(out, "wb") as handle:
        with gzip.GzipFile(filename="", mode="wb", compresslevel=9, fileobj=handle, mtime=0) as compressed:
            compressed.write(buffer.getvalue())
    data = out.read_bytes()
    print(hashlib.sha256(data).hexdigest(), len(data), out.name)


if __name__ == "__main__":
    main()
