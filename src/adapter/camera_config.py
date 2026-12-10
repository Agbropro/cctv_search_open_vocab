"""Camera configuration adapter: env loading and cameras.json parsing."""

import json
import os
import re
import stat
from pathlib import Path

from src.domain.models import CameraCfg, CameraConfigError


def load_env_file(path: str | Path, environ: dict[str, str] | None = None) -> dict[str, str]:
    """Load KEY=VALUE lines (export/quotes/comments stripped); require POSIX-600 perms."""
    path = Path(path)
    if os.name == "posix":
        mode = stat.S_IMODE(path.stat().st_mode)
        if mode & 0o077:
            raise PermissionError(f"{path} terlalu terbuka ({oct(mode)}); jalankan chmod 600")
    target = os.environ if environ is None else environ
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = re.split(r"\s+#", value, maxsplit=1)[0].strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        target.setdefault(key.strip(), value)
    return target



def expand_env_strict(url: str, env: dict[str, str] | None = None) -> str:
    """Expand ${VAR} from env, raising (URL-free) if any variable is missing."""
    env = os.environ if env is None else env
    missing = [name for name in re.findall(r"\$\{([^}]+)\}", url) if not env.get(name)]
    if missing:
        names = ", ".join(dict.fromkeys(name for name in missing if name.isidentifier()))
        message = "URL kamera memakai environment variable yang kosong/tidak ada"
        raise CameraConfigError(f"{message}: {names}" if names else message)
    return re.sub(r"\$\{([^}]+)\}", lambda m: env[m.group(1)], url)


def load_cameras(path: str, default_fps: float = 5.0, environ: dict[str, str] | None = None) -> list[CameraCfg]:
    """Parse cameras.json, expanding ${ENV} in URLs and skipping disabled cameras."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    fps_default = float(data.get("defaults", {}).get("process_fps", default_fps))
    cams: list[CameraCfg] = []
    seen: set[str] = set()
    for c in data.get("cameras", []):
        if not c.get("enabled", True):
            continue
        cid = str(c.get("id") or f"cam{len(cams) + 1}")
        if cid in seen:
            raise CameraConfigError(f"ID kamera duplikat: {cid}")
        if not c.get("url"):
            raise CameraConfigError(f"Kamera {cid} tidak punya 'url'")
        if "/" in cid or "\\" in cid or cid in {".", ".."}:
            raise CameraConfigError("ID kamera tidak boleh memuat path separator")
        seen.add(cid)
        cams.append(CameraCfg(cid, c.get("name", cid), expand_env_strict(c["url"], environ), float(c.get("process_fps", fps_default))))
    if not cams:
        raise CameraConfigError("Tidak ada kamera aktif di file JSON")
    return cams


def mask_url(url: str) -> str:
    """Hide the password in a camera URL for logs."""
    return re.sub(r"://([^:/@]+):([^@]+)@", r"://\1:***@", url)
