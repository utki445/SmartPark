"""
Smart Park — Exports a clean copy of the project for the public GitHub repository.

Copies tracked files only, minus everything that must not be public:
raw photographs (they are in the Google Drive dataset package), screenshots
and demo files that show real number plates, course-review documents,
third-party PDFs, model weights (Drive), and internal tooling for the course
report. The result is a fresh folder with no git history.

Usage:
    python scripts/export_public_repo.py D:/path/to/SmartPark-public
"""
import fnmatch
import json
import shutil
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

EXCLUDE = [
    # photographs and images derived from them (real plates, faces)
    "data/cvat/batch1/images/*", "sample_imgs/*", "docs/figures/demo/*",
    # demo material tied to a real photo / real plates or personal e-mail
    "scripts/seed_demo_owners.py", "docs/DEMO_GUIDE.md", "docs/Review3_Prep_Script.pdf",
    "scripts/build_review_prep_pdf.py",
    # course-review and supervisor documents
    "Docs_Review/*", "Team_ID_Literature_ver.1.0.docx", "docs/RESPONSE_TO_REVIEW*.md",
    "docs/Response_to_Review_2.docx", "docs/Review 2 PPT.pptx", "docs/3 BCSE497J*",
    "docs/report_review3/*", "scripts/build_review3_report.py", "scripts/report_page_numbers.py",
    "docs/data_collection/Railway_Data_Guidelines.docx",
    # third-party copyrighted paper, redundant bundles, local helpers
    "docs/s10791-025-09707-x.pdf", "docs/SmartPark_LaTeX.zip", "cmd.txt", "generate_survey.py",
    # model weights live in the Drive package
    "*.pt",
]


GITIGNORE = """# secrets and local state
.env
*.db
*.sqlite3
uploads/
backups/
logs/
*.log
# environments and caches
venv/
.venv/
__pycache__/
*.pyc
node_modules/
# large or restricted data: download from the Google Drive package (README.md)
*.pt
data/cvat/batch1/images/*
!data/cvat/batch1/images/.gitkeep
dist/
demo/
"""


def excluded(path):
    return any(fnmatch.fnmatch(path, pat) for pat in EXCLUDE)


def main():
    dest = Path(sys.argv[1]).resolve()
    if dest.exists() and any(dest.iterdir()):
        sys.exit(f"{dest} is not empty")
    files = subprocess.run(["git", "ls-files"], cwd=BASE, capture_output=True, text=True,
                           check=True).stdout.splitlines()
    kept = [f for f in files if not excluded(f)]
    for f in kept:
        src, out = BASE / f, dest / f
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, out)
    # no operator zones in a fresh install
    (dest / "config" / "parking_zones.json").write_text(
        json.dumps({"parking_zones": {}}, indent=4) + "\n", encoding="utf-8")
    (dest / "data" / "cvat" / "batch1" / "images").mkdir(parents=True, exist_ok=True)
    (dest / "data" / "cvat" / "batch1" / "images" / ".gitkeep").write_text(
        "Put the 100 images from the Google Drive package here (see README.md).\n", encoding="utf-8")
    # public README, exact environment, and a .gitignore that keeps secrets,
    # weights, photographs and local databases out
    shutil.copy2(BASE / "docs" / "PUBLIC_README.md", dest / "README.md")
    (dest / "docs" / "PUBLIC_README.md").unlink(missing_ok=True)
    repro = BASE / "dist" / "two_wheeler_compliance_v1.0" / "reproducibility"
    for name in ("environment.yml", "requirements.lock"):
        shutil.copy2(repro / name, dest / name)
    (dest / ".gitignore").write_text(GITIGNORE, encoding="utf-8")
    print(f"copied {len(kept)} of {len(files)} tracked files to {dest}")
    print("left out:", len(files) - len(kept))


if __name__ == "__main__":
    main()
