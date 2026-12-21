"""
Publishes this repository to a Hugging Face Docker Space (called by .github/workflows/deploy.yml).

Needs the environment variable HF_TOKEN (a Hugging Face access token with *write* permission).
Optional HF_SPACE = "<user>/<space-name>" (default: "<your-hf-username>/fl-nids").
Run locally:  HF_TOKEN=hf_xxx python scripts/deploy_hf.py   (add --dry-run to only prepare the files)
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP = {".git", ".github", "node_modules", "dist", "__pycache__", ".pytest_cache", ".venv"}
SKIP_SUFFIX = (".db", ".bundle", ".pyc")

SPACE_HEADER = """---
title: FL-NIDS
emoji: 🛡️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
short_description: Federated learning network intrusion detection
---

"""


def stage(target: Path):
    """Copies the project (without build output and local files) and adds the Space config header."""
    for src in ROOT.rglob("*"):
        rel = src.relative_to(ROOT)
        if any(part in SKIP for part in rel.parts) or src.name.endswith(SKIP_SUFFIX) or not src.is_file():
            continue
        dst = target / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    readme = target / "README.md"
    readme.write_text(SPACE_HEADER + readme.read_text(encoding="utf-8"), encoding="utf-8")


def main():
    dry = "--dry-run" in sys.argv
    with tempfile.TemporaryDirectory() as tmp:
        stage(Path(tmp))
        files = sorted(str(p.relative_to(tmp)) for p in Path(tmp).rglob("*") if p.is_file())
        print(f"Prepared {len(files)} files")
        if dry:
            print("\n".join(files))
            return

        from huggingface_hub import HfApi
        token = os.environ.get("HF_TOKEN")
        if not token:
            sys.exit("HF_TOKEN is not set.")
        api = HfApi(token=token)
        user = api.whoami()["name"]
        space = os.environ.get("HF_SPACE") or f"{user}/fl-nids"
        api.create_repo(space, repo_type="space", space_sdk="docker", exist_ok=True)
        api.upload_folder(folder_path=tmp, repo_id=space, repo_type="space",
                          commit_message=os.environ.get("COMMIT_MESSAGE", "Deploy from GitHub")[:200],
                          delete_patterns=["*"])  # remove files that no longer exist in the repo
        owner, name = space.split("/")
        app_url = f"https://{owner.lower()}-{name.lower().replace('_', '-').replace('.', '-')}.hf.space"
        print(f"Space page : https://huggingface.co/spaces/{space}")
        print(f"Live app   : {app_url}")
        if os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
                f.write(f"### Deployed to Hugging Face\n\n- Live app: {app_url}\n- Space: https://huggingface.co/spaces/{space}\n"
                        "\nThe Space rebuilds the Docker image now (about 5 minutes); the link works when it shows *Running*.\n")


if __name__ == "__main__":
    main()
