"""GitHub integration: OAuth Device Flow / gh CLI auth, private repo creation, encrypted Actions secrets, and workflow dispatch/monitoring."""

from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from typing import Any, Optional

import requests
from nacl import encoding, public
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from common import get_logger, get_secret, load_editing_settings, save_json, set_secret

logger = get_logger("github_cloud")

GITHUB_API = "https://api.github.com"
# GitHub CLI public OAuth Device Flow client ID (standard open-source GitHub CLI public client ID)
DEFAULT_DEVICE_CLIENT_ID = "178c6fc778ccc68e1d6a"


def _encrypt_secret_libsodium(public_key_b64: str, secret_value: str) -> str:
    pk = public.PublicKey(public_key_b64.encode("utf-8"), encoding.Base64Encoder())
    sealed_box = public.SealedBox(pk)
    encrypted = sealed_box.encrypt(secret_value.encode("utf-8"))
    return base64.b64encode(encrypted).decode("utf-8")


def authenticate_github_device_flow(client_id: str = DEFAULT_DEVICE_CLIENT_ID) -> dict[str, Any]:
    """
    Secure browser-based GitHub OAuth Device Flow.
    Never asks the user to paste passwords or PATs into chat.
    """
    resp = requests.post(
        "https://github.com/login/device/code",
        headers={"Accept": "application/json"},
        data={"client_id": client_id, "scope": "repo workflow"},
        timeout=20,
    )
    resp.raise_for_status()
    data = resp.json()
    user_code = data["user_code"]
    verify_uri = data["verification_uri"]
    device_code = data["device_code"]
    interval = int(data.get("interval", 5))
    expires_in = int(data.get("expires_in", 900))

    print("\n=== GITHUB SECURE BROWSER AUTHORIZATION ===", flush=True)
    print(f"1. Open: {verify_uri}", flush=True)
    print(f"2. Enter one-time code: {user_code}", flush=True)
    print("Waiting for GitHub authorization in your browser...", flush=True)
    try:
        webbrowser.open(verify_uri)
    except Exception:
        pass

    deadline = time.time() + expires_in
    while time.time() < deadline:
        time.sleep(interval)
        tok_resp = requests.post(
            "https://github.com/login/oauth/access_token",
            headers={"Accept": "application/json"},
            data={
                "client_id": client_id,
                "device_code": device_code,
                "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
            },
            timeout=20,
        )
        tok_resp.raise_for_status()
        tok = tok_resp.json()
        if "access_token" in tok:
            set_secret("github_oauth_token", tok["access_token"])
            user = GitHubCloudClient(token=tok["access_token"]).get_authenticated_user()
            logger.info("GitHub authorized via Device Flow as %s", user.get("login"))
            return {"authenticated": True, "login": user.get("login")}
        err = tok.get("error")
        if err == "authorization_pending":
            continue
        if err == "slow_down":
            interval += 5
            continue
        raise RuntimeError(f"GitHub device authorization failed: {tok}")
    raise TimeoutError("GitHub device authorization timed out.")


class GitHubCloudClient:
    """GitHub REST API client for private repo setup, encrypted Actions secrets, and workflow control."""

    def __init__(self, token: Optional[str] = None, owner: Optional[str] = None, repo: Optional[str] = None) -> None:
        cfg = load_editing_settings().get("cloud", {})
        self.owner = (owner or os.environ.get("GITHUB_OWNER", "") or cfg.get("github_owner", "")).strip()
        self.repo = (repo or os.environ.get("GITHUB_REPO", "") or cfg.get("github_repo", "")).strip()
        self.workflow_file = cfg.get("workflow_file", "podcast_render.yml")
        self.runner_label = cfg.get("runner_label", "ubuntu-latest")

        self.token = (token or get_secret("github_oauth_token", "GITHUB_TOKEN")).strip()
        if not self.token:
            # Fallback to git credential manager if user already signed into GitHub via GCM
            self.token = self._try_git_credential_manager()

        if not self.token:
            raise PermissionError(
                "GitHub authentication not found. Run `python podcast_editor/scripts/github_cloud.py auth` to sign in securely via browser."
            )

        self.session = requests.Session()
        retry_cfg = Retry(total=4, backoff_factor=1.0, status_forcelist=[429, 500, 502, 503, 504], allowed_methods=None)
        adapter = HTTPAdapter(max_retries=retry_cfg)
        self.session.mount("https://", adapter)
        self.session.headers.update(
            {
                "Authorization": f"Bearer {self.token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            }
        )

    @staticmethod
    def _try_git_credential_manager() -> str:
        try:
            env = {**os.environ, "GCM_INTERACTIVE": "never", "GIT_TERMINAL_PROMPT": "0"}
            proc = subprocess.run(
                ["git", "credential", "fill"],
                input="protocol=https\nhost=github.com\n\n",
                capture_output=True,
                text=True,
                env=env,
                timeout=5,
            )
            if proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    if line.startswith("password="):
                        return line.split("=", 1)[1].strip()
        except Exception:
            pass
        return ""

    def get_authenticated_user(self) -> dict[str, Any]:
        r = self.session.get(f"{GITHUB_API}/user", timeout=20)
        r.raise_for_status()
        return r.json()

    def ensure_private_repo(self, repo_name: Optional[str] = None, make_public: Optional[bool] = None) -> dict[str, Any]:
        user = self.get_authenticated_user()
        owner = self.owner or user["login"]
        name = repo_name or self.repo
        if not name:
            raise ValueError("Repository name is required.")

        cfg = load_editing_settings().get("cloud", {})
        want_public = (cfg.get("repo_visibility", "private") == "public") if make_public is None else make_public

        r = self.session.get(f"{GITHUB_API}/repos/{owner}/{name}", timeout=20)
        if r.status_code == 200:
            data = r.json()
            if data.get("private", False) and want_public:
                upd = self.session.patch(
                    f"{GITHUB_API}/repos/{owner}/{name}",
                    json={"private": False},
                    timeout=20,
                )
                upd.raise_for_status()
                data = upd.json()
            self.owner, self.repo = owner, name
            return data

        create = self.session.post(
            f"{GITHUB_API}/user/repos",
            json={
                "name": name,
                "private": not want_public,
                "auto_init": False,
                "description": "Cloud rendering pipeline scripts for Science Podcast Documentary Editor (no media stored in repo)",
            },
            timeout=20,
        )
        create.raise_for_status()
        self.owner, self.repo = owner, name
        return create.json()

    def set_repo_secret(self, secret_name: str, secret_value: str) -> None:
        if not self.owner or not self.repo:
            raise ValueError("GitHub owner and repo must be configured.")
        key_resp = self.session.get(f"{GITHUB_API}/repos/{self.owner}/{self.repo}/actions/secrets/public-key", timeout=20)
        key_resp.raise_for_status()
        key_data = key_resp.json()
        encrypted = _encrypt_secret_libsodium(key_data["key"], secret_value)
        put_resp = self.session.put(
            f"{GITHUB_API}/repos/{self.owner}/{self.repo}/actions/secrets/{secret_name}",
            json={"encrypted_value": encrypted, "key_id": key_data["key_id"]},
            timeout=20,
        )
        put_resp.raise_for_status()
        logger.info("Set encrypted GitHub Actions secret: %s", secret_name)

    def trigger_render_workflow(
        self,
        job_id: str,
        job_prefix: str,
        storyboard_version: str,
        allow_4k: bool = False,
        mode: str = "render",
        storage_backend: str = "r2",
        staging_release_id: str = "",
        source_key: str = "",
        whisper_model: str = "base",
        ref: str = "main",
    ) -> dict[str, Any]:
        if not self.owner or not self.repo:
            raise ValueError("GitHub owner and repo must be configured in editing_settings.json.")
        url = f"{GITHUB_API}/repos/{self.owner}/{self.repo}/actions/workflows/{self.workflow_file}/dispatches"
        payload = {
            "ref": ref,
            "inputs": {
                "job_id": job_id,
                "job_prefix": job_prefix,
                "storyboard_version": str(storyboard_version),
                "allow_4k": "true" if allow_4k else "false",
                "mode": mode,
                "storage_backend": storage_backend,
                "staging_release_id": str(staging_release_id),
                "source_key": source_key,
                "whisper_model": whisper_model,
                "runner_label": self.runner_label,
            },
        }
        r = self.session.post(url, json=payload, timeout=20)
        r.raise_for_status()
        return {"dispatched": True, "workflow": self.workflow_file, "repo": f"{self.owner}/{self.repo}", "job_id": job_id}

    def list_workflow_runs(self, per_page: int = 10) -> list[dict[str, Any]]:
        url = f"{GITHUB_API}/repos/{self.owner}/{self.repo}/actions/workflows/{self.workflow_file}/runs"
        r = self.session.get(url, params={"per_page": per_page}, timeout=20)
        r.raise_for_status()
        return r.json().get("workflow_runs", [])

    def get_run_status(self, run_id: int) -> dict[str, Any]:
        r = self.session.get(f"{GITHUB_API}/repos/{self.owner}/{self.repo}/actions/runs/{run_id}", timeout=20)
        r.raise_for_status()
        return r.json()

    def cancel_run(self, run_id: int) -> bool:
        r = self.session.post(f"{GITHUB_API}/repos/{self.owner}/{self.repo}/actions/runs/{run_id}/cancel", timeout=20)
        return r.status_code in (202, 204)

    def rerun_workflow(self, run_id: int) -> bool:
        r = self.session.post(f"{GITHUB_API}/repos/{self.owner}/{self.repo}/actions/runs/{run_id}/rerun", timeout=20)
        return r.status_code in (201, 202, 204)

    def push_workspace(self, repo_root: Path, branch: str = "main") -> dict[str, Any]:
        """Stage, commit, and push non-media workspace scripts/workflows to the private repo securely."""
        import base64 as _b64
        import tempfile

        user = self.get_authenticated_user()
        login = user["login"]
        uid = user["id"]
        owner = self.owner or login
        remote_url = f"https://github.com/{owner}/{self.repo}.git"

        # Ensure repo-local git identity if missing
        chk_name = subprocess.run(["git", "-C", str(repo_root), "config", "user.name"], capture_output=True, text=True)
        if not chk_name.stdout.strip():
            subprocess.run(["git", "-C", str(repo_root), "config", "user.name", login], check=True)
        chk_mail = subprocess.run(["git", "-C", str(repo_root), "config", "user.email"], capture_output=True, text=True)
        if not chk_mail.stdout.strip():
            subprocess.run(
                ["git", "-C", str(repo_root), "config", "user.email", f"{uid}+{login}@users.noreply.github.com"],
                check=True,
            )

        subprocess.run(["git", "-C", str(repo_root), "add", "-A"], check=True)
        staged = subprocess.run(
            ["git", "-C", str(repo_root), "diff", "--cached", "--name-only"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()

        forbidden_exts = {".mp4", ".mov", ".mkv", ".avi", ".wav", ".mp3", ".m4a", ".aac", ".flac"}
        bad = [f for f in staged if Path(f).suffix.lower() in forbidden_exts]
        if bad:
            raise PermissionError(f"Refusing to commit media files to Git: {bad}")

        if staged:
            subprocess.run(
                ["git", "-C", str(repo_root), "commit", "-m", "Setup science podcast editing workspace and cloud workflows"],
                check=True,
            )

        remotes = subprocess.run(["git", "-C", str(repo_root), "remote"], capture_output=True, text=True, check=True).stdout.splitlines()
        if "origin" in remotes:
            subprocess.run(["git", "-C", str(repo_root), "remote", "set-url", "origin", remote_url], check=True)
        else:
            subprocess.run(["git", "-C", str(repo_root), "remote", "add", "origin", remote_url], check=True)

        # Secure GIT_ASKPASS helper reading token from env only during push subprocess
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(
                "import os, sys\n"
                "prompt = ' '.join(sys.argv[1:]).lower()\n"
                "print(os.environ['GH_PUSH_USER'] if 'username' in prompt else os.environ['GH_PUSH_TOKEN'])\n"
            )
            askpass_py = Path(tf.name)
        with tempfile.NamedTemporaryFile("w", suffix=".bat", delete=False, encoding="utf-8") as bf:
            bf.write(f'@echo off\n"{sys.executable}" "{askpass_py}" %*\n')
            askpass_bat = Path(bf.name)

        try:
            env = {
                **os.environ,
                "GIT_TERMINAL_PROMPT": "0",
                "GCM_INTERACTIVE": "never",
                "GIT_ASKPASS": str(askpass_bat),
                "GH_PUSH_USER": "x-access-token",
                "GH_PUSH_TOKEN": self.token,
            }
            proc = subprocess.run(
                ["git", "-C", str(repo_root), "-c", "credential.helper=", "push", "-u", "origin", branch],
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"git push failed: {proc.stderr}")
        finally:
            askpass_py.unlink(missing_ok=True)
            askpass_bat.unlink(missing_ok=True)

        return {"pushed": True, "remote": remote_url, "branch": branch, "files_committed": len(staged)}

    # --- Private Release Staging (used only when R2/S3 is skipped; never commits media to Git) ---
    def create_staging_release(self, job_id: str) -> dict[str, Any]:
        """Create a private draft release for temporary job asset staging (zero Git commits/tags)."""
        r = self.session.post(
            f"{GITHUB_API}/repos/{self.owner}/{self.repo}/releases",
            json={
                "tag_name": f"staging-{job_id}",
                "name": f"Staging {job_id}",
                "draft": True,
                "prerelease": True,
                "body": "Temporary private staging container for cloud podcast processing. Cleaned up after completion.",
            },
            timeout=30,
        )
        r.raise_for_status()
        return r.json()

    def upload_staging_asset(self, release_id: int, local_path: Path, asset_name: Optional[str] = None) -> dict[str, Any]:
        local_path = Path(local_path).resolve()
        name = asset_name or local_path.name
        return self.upload_staging_bytes(release_id, local_path.read_bytes(), name)

    def upload_staging_bytes(self, release_id: int, payload: bytes, asset_name: str) -> dict[str, Any]:
        upload_url = f"https://uploads.github.com/repos/{self.owner}/{self.repo}/releases/{release_id}/assets"
        headers = {"Content-Type": "application/octet-stream"}
        for attempt in range(3):
            try:
                r = self.session.post(
                    upload_url,
                    params={"name": asset_name},
                    headers=headers,
                    data=payload,
                    timeout=300,
                )
                r.raise_for_status()
                return r.json()
            except Exception as exc:
                if attempt == 2:
                    raise
                logger.warning("Staging upload retry %d/3 for %s (%s)", attempt + 1, asset_name, exc)
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"Staging upload failed for {asset_name}")

    def upload_staging_file_resumable(
        self,
        release_id: int,
        local_path: Path,
        asset_name: str,
        chunk_size: int = 4 * 1024 * 1024,
    ) -> dict[str, Any]:
        """Upload large files in 8MB chunks with resume & retry so slow links never hit HTTP 408."""
        import json as _json

        local_path = Path(local_path).resolve()
        total_size = local_path.stat().st_size
        if total_size <= chunk_size:
            return self.upload_staging_asset(release_id, local_path, asset_name)

        existing = {a["name"]: a for a in self.list_staging_assets(release_id)}
        part_names: list[str] = []
        n_parts = (total_size + chunk_size - 1) // chunk_size

        with local_path.open("rb") as fh:
            for idx in range(n_parts):
                chunk = fh.read(chunk_size)
                part_name = f"{asset_name}.part_{idx:04d}"
                part_names.append(part_name)
                if part_name in existing and existing[part_name].get("size") == len(chunk):
                    logger.info("Resuming upload: skipping existing chunk %d/%d (%s)", idx + 1, n_parts, part_name)
                    continue
                if part_name in existing:
                    # Delete incomplete partial chunk
                    self.session.delete(
                        f"{GITHUB_API}/repos/{self.owner}/{self.repo}/releases/assets/{existing[part_name]['id']}",
                        timeout=30,
                    )
                for attempt in range(3):
                    try:
                        self.upload_staging_bytes(release_id, chunk, part_name)
                        logger.info("Uploaded chunk %d/%d (%d bytes)", idx + 1, n_parts, len(chunk))
                        break
                    except Exception as exc:
                        if attempt == 2:
                            raise
                        logger.warning("Chunk %d upload retry (%s)", idx + 1, exc)
                        time.sleep(2)

        manifest_name = f"{asset_name}.chunks.json"
        if manifest_name not in existing:
            self.upload_staging_bytes(
                release_id,
                _json.dumps({"asset_name": asset_name, "total_size": total_size, "parts": part_names}).encode("utf-8"),
                manifest_name,
            )
        return {"chunked": True, "parts": n_parts, "total_size": total_size, "manifest": manifest_name}

    def list_staging_assets(self, release_id: int) -> list[dict[str, Any]]:
        all_assets: list[dict[str, Any]] = []
        page = 1
        while True:
            r = self.session.get(
                f"{GITHUB_API}/repos/{self.owner}/{self.repo}/releases/{release_id}/assets",
                params={"per_page": 100, "page": page},
                timeout=30,
            )
            r.raise_for_status()
            batch = r.json()
            all_assets.extend(batch)
            if len(batch) < 100:
                break
            page += 1
        return all_assets

    def download_staging_asset(self, asset_id: int, dest_path: Path) -> Path:
        dest_path = Path(dest_path).resolve()
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        headers = {"Accept": "application/octet-stream"}
        with self.session.get(
            f"{GITHUB_API}/repos/{self.owner}/{self.repo}/releases/assets/{asset_id}",
            headers=headers,
            stream=True,
            timeout=600,
        ) as r:
            r.raise_for_status()
            with dest_path.open("wb") as fh:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        fh.write(chunk)
        return dest_path

    def delete_staging_release(self, release_id: int) -> None:
        r = self.session.delete(f"{GITHUB_API}/repos/{self.owner}/{self.repo}/releases/{release_id}", timeout=30)
        if r.status_code not in (204, 404):
            r.raise_for_status()

    def download_workflow_artifact(self, run_id: int, dest_dir: Path) -> list[Path]:
        import io
        import zipfile

        r = self.session.get(f"{GITHUB_API}/repos/{self.owner}/{self.repo}/actions/runs/{run_id}/artifacts", timeout=30)
        r.raise_for_status()
        extracted: list[Path] = []
        dest_dir.mkdir(parents=True, exist_ok=True)
        for art in r.json().get("artifacts", []):
            dl = self.session.get(art["archive_download_url"], timeout=600)
            dl.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(dl.content)) as zf:
                zf.extractall(dest_dir)
                extracted.extend(dest_dir / n for n in zf.namelist())
        return extracted


def main() -> int:
    parser = argparse.ArgumentParser(description="GitHub private repository and Actions cloud control.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("auth", help="Authenticate securely with GitHub via OAuth Device Flow")
    sub.add_parser("whoami", help="Verify GitHub authentication")
    p_repo = sub.add_parser("init-repo", help="Create or verify private GitHub repository")
    p_repo.add_argument("--name", default=None)
    sub.add_parser("push", help="Commit non-media workspace scripts and push to private GitHub repo")
    sub.add_parser("runs", help="List recent podcast_render workflow runs")
    args = parser.parse_args()

    if args.cmd == "auth":
        print(authenticate_github_device_flow())
    elif args.cmd == "whoami":
        print(GitHubCloudClient().get_authenticated_user().get("login"))
    elif args.cmd == "init-repo":
        repo = GitHubCloudClient().ensure_private_repo(args.name)
        print(f"Private repo verified: {repo['full_name']} (private={repo['private']})")
    elif args.cmd == "push":
        res = GitHubCloudClient().push_workspace(Path(__file__).resolve().parent.parent.parent)
        print(res)
    elif args.cmd == "runs":
        runs = GitHubCloudClient().list_workflow_runs()
        for r in runs:
            print(f"Run {r['id']}: status={r['status']} conclusion={r['conclusion']} url={r['html_url']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
