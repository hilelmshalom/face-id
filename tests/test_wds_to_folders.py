import io
import sys
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import wds_to_folders as w  # noqa: E402

from faceid.train.data import CropStore  # noqa: E402


def test_subset(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    with tarfile.open(src / "shard-000000.tar", "w") as t:
        for c in range(4):
            for k in range(3):
                for ext, data in ((".jpg", b"jpg"), (".cls", str(c).encode())):
                    info = tarfile.TarInfo(f"{c}_{k}{ext}")
                    info.size = len(data)
                    t.addfile(info, io.BytesIO(data))
    w.main(["--src", str(src), "--out", str(out), "--ids", "2", "--images", "5"])
    dirs = list(out.iterdir())
    assert len(dirs) == 2
    assert sorted(len(list(d.iterdir())) for d in dirs) == [2, 3]


def test_folders_to_store(tmp_path):
    src, out = tmp_path / "ms1mv2", tmp_path / "store"
    for ident in ("b", "a"):
        (src / ident).mkdir(parents=True)
        for k in range(2):
            Image.fromarray(np.full((112, 112, 3), ord(ident) + k, np.uint8)).save(src / ident / f"{k}.png")
    w.folders_to_store(src, out)
    s = CropStore.open(out)
    assert s.paths == ["a/0.png", "a/1.png", "b/0.png", "b/1.png"]   # orden determinista
    assert s.labels.tolist() == [0, 0, 1, 1] and s.names == ["a", "b"]
    assert s.images[3, 0, 0, 0] == ord("b") + 1                       # píxel intacto (png sin pérdida)
