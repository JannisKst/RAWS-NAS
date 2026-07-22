import os
import shutil

if __name__ == "__main__":
    # local output directory instead of Google Drive
    BANK_OUT = "memory_bank"
    os.makedirs("datasets", exist_ok=True)

    BUDGET_HOURS = 0.5


    FIGSHARE = {
        'Sudoku':      (26976121, 1),
        'GameOfLife':  (30000835, 1),
        'Gutenberg':   (24574753, 1),
        'Language':    (24574729, 1),
        'Chesseract':  (24118743, 2),
        'AddNIST':     (24574354, 1),
        'MultNIST':    (24574678, 1),
        'Voxel':       (26970223, 1),
        'GeoClassing': (24050256, 3),
        'CIFARTile':   (24551539, 1),
        'Myofibre':    (26969998, 1),
    }


    def in_bank(name):
        path = f"datasets/{name}"

        if not os.path.exists(path):
            return False

        return True


    for name, (aid, ver) in FIGSHARE.items():

        if in_bank(name):
            print("already in bank, skipping", name)
            continue

        print(f"\n===== {name} =====", flush=True)

        dest = os.path.join("datasets", name)
        zip_path = os.path.join("datasets", f"{name}.zip")

        url = f"https://ndownloader.figshare.com/articles/{aid}/versions/{ver}"


        # download
        import requests

        response = requests.get(url)
        response.raise_for_status()

        with open(zip_path, "wb") as f:
            f.write(response.content)


        # unzip
        os.makedirs(dest, exist_ok=True)

        import zipfile

        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(dest)

        os.remove(zip_path)


        # flatten archive if needed
        entries = os.listdir(dest)

        if (
            "metadata" not in entries
            and len(entries) == 1
            and os.path.isdir(os.path.join(dest, entries[0]))
        ):
            inner = os.path.join(dest, entries[0])

            for f in os.listdir(inner):
                shutil.move(
                    os.path.join(inner, f),
                    os.path.join(dest, f)
                )

            os.rmdir(inner)


        # build memory bank
        """import sys

        subprocess.run(
            [
                sys.executable,
                "tools/build_memory_bank.py",
                "--budget-hours",
                str(BUDGET_HOURS),
                "--top-k",
                "5",
                "--out",
                BANK_OUT
            ],
            check=True,
            capture_output=False
        )


        # cleanup
        shutil.rmtree(dest, ignore_errors=True)"""

        print(f"done {name}, freed local copy")
