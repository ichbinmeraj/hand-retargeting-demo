"""Download the Inspire hand URDF and meshes from the dex-urdf project.

The model is licensed CC BY-NC-SA 4.0 by its authors (see models/inspire_hand/LICENSE.txt
after download), so it is not copied into this repository. The commit is pinned so the
demo always runs against the same file. Needs git.
"""
import pathlib
import shutil
import subprocess
import tempfile

REPO = "https://github.com/dexsuite/dex-urdf.git"
COMMIT = "f5e7132f22108164577fea4c25ef99b5cc0e1900"
SUBDIR = "robots/hands/inspire_hand"
DEST = pathlib.Path(__file__).resolve().parent / "models" / "inspire_hand"


def git(*args, cwd):
    subprocess.run(["git", *args], cwd=cwd, check=True)


def main():
    if (DEST / "inspire_hand_right.urdf").exists():
        print(f"already there: {DEST}")
        return
    with tempfile.TemporaryDirectory() as tmp:
        git("init", "-q", cwd=tmp)
        git("remote", "add", "origin", REPO, cwd=tmp)
        git("fetch", "-q", "--depth", "1", "origin", COMMIT, cwd=tmp)
        git("checkout", "-q", "FETCH_HEAD", "--", SUBDIR, cwd=tmp)
        DEST.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(pathlib.Path(tmp) / SUBDIR, DEST)
    print(f"saved to {DEST}")


if __name__ == "__main__":
    main()
