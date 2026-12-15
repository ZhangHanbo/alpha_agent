"""Discover standalone wheels from metadata without installing or importing them on the host."""

from configparser import ConfigParser, Error as IniError
from contextlib import contextmanager
from dataclasses import dataclass
from email.parser import BytesHeaderParser
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
from shutil import which
from threading import RLock
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile
import zlib

from ...contracts.plugins import EnableRequest, GROUP, MAX_WHEEL, PluginManifest, PluginWorker
from ..config import local_settings
from ..inference import api_profile_names
from .transport import command


_LOCK = RLock()
_ENTRY = re.compile(r"[a-zA-Z_]\w*(?:\.[a-zA-Z_]\w*)*:[a-zA-Z_]\w*", re.ASCII)


@dataclass(frozen=True)
class Package:
    path: Path
    digest: str
    version: str
    entry: str
    spec: PluginManifest

    @property
    def identity(self):
        return {
            "id": self.spec.id,
            "digest": self.digest,
            "version": self.version,
            "contract": self.spec.contract,
            "kind": self.spec.kind,
        }

    def content(self):
        data = _read(self.path)
        if sha256(data).hexdigest() != self.digest:
            raise ValueError("Extension changed since validation")
        return data


def _read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular wheel file")
    with path.open("rb") as source:
        data = source.read(MAX_WHEEL + 1)
    if len(data) > MAX_WHEEL:
        raise ValueError("Plugin wheel exceeds 4 MiB")
    return data


class _EntryPoints(ConfigParser):
    def optionxform(self, optionstr: str) -> str:
        return optionstr


def _metadata_bytes(archive, name):
    if archive.getinfo(name).file_size > 512 * 1024:
        raise ValueError("Extension metadata exceeds 512 KiB")
    return archive.read(name)


def _distribution(archive):
    files = archive.infolist()
    if len(files) > 512 or len({entry.filename for entry in files}) != len(files):
        raise ValueError("Invalid wheel member count or duplicate files")
    if sum(entry.file_size for entry in files) > 16 << 20:
        raise ValueError("Plugin archive exceeds the uncompressed size limit")
    if any(entry.compress_type not in {ZIP_STORED, ZIP_DEFLATED} or entry.flag_bits & 1 for entry in files):
        raise ValueError("Use unencrypted stored or deflated wheel members")
    roots = [f.filename[:-8] for f in files if f.filename.endswith(".dist-info/METADATA")]
    if len(roots) != 1:
        raise ValueError("Expected one wheel distribution")
    root = roots[0]
    meta = BytesHeaderParser().parsebytes(_metadata_bytes(archive, root + "METADATA"))
    version = meta.get("Version", "")
    if not isinstance(version, str) or not re.fullmatch(r"[A-Za-z0-9.+_-]{1,80}", version):
        raise ValueError("Missing or invalid wheel version")
    if meta.get_all("Requires-Dist"):
        raise ValueError("Use a self-contained Python wheel with the worker-provided SDK")
    return root, version


def _metadata(archive):
    root, version = _distribution(archive)
    entries = _EntryPoints(interpolation=None, delimiters=("=",))
    entries.read_string(_metadata_bytes(archive, root + "entry_points.txt").decode("utf-8"))
    if set(entries.sections()) != {GROUP} or len(entries[GROUP]) != 1:
        raise ValueError(f"Expected one {GROUP} entry point")
    name, entry = next(iter(entries[GROUP].items()))
    if not _ENTRY.fullmatch(entry):
        raise ValueError("Expected a module:factory entry point")
    module = entry.split(":")[0].replace(".", "/")
    if module + ".py" not in archive.namelist() and module + "/__init__.py" not in archive.namelist():
        raise ValueError("Missing entry point module")
    spec = PluginManifest.model_validate_json(_metadata_bytes(archive, module.split("/")[0] + "/rigo.json"))
    if spec.id != name:
        raise ValueError("Entry point and manifest IDs differ")
    return version, entry, spec


def inspect_wheel(path):
    path = Path(path)
    data = _read(path)
    try:
        with ZipFile(BytesIO(data)) as archive:
            version, entry, manifest = _metadata(archive)
    except (BadZipFile, KeyError, RuntimeError, IniError, ValueError, RecursionError, EOFError, zlib.error) as error:
        raise ValueError(f"Invalid plugin wheel {path.name}: {str(error)[:280]}") from error
    return Package(path, sha256(data).hexdigest(), version, entry, manifest)


def _atomic(path, content):
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(content)
    temporary = Path(stream.name)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def _mutate(directory):
    """Serialize CLI and console read-modify-write operations on the same controller."""
    import fcntl

    if directory is None or not directory.is_dir():
        raise ValueError("Configure a plugin_worker.directory first")
    with _LOCK:
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)


class PluginCatalog:
    def __init__(self, local=None):
        settings, path = local_settings(local)
        self.local = path
        self.worker = self.root = None
        self.errors = []
        self.packages = {}
        self.enabled = {}
        if "plugin_worker" in settings:
            try:
                self.worker = PluginWorker.model_validate(settings["plugin_worker"])
            except ValueError:
                self.errors.append("Invalid plugin_worker settings. Check the directory, SSH alias and limits")
                return
            base = path.parent if path else Path.cwd()
            self.root = (base / Path(self.worker.directory).expanduser()).resolve()
            if self.worker.ssh_config:
                self.worker.ssh_config = str((base / Path(self.worker.ssh_config).expanduser()).resolve())
        if self.root and self.root.is_dir():
            with _LOCK:
                try:
                    self._discover()
                except (OSError, ValueError) as error:
                    self.enabled.clear()
                    self.errors.append(str(error))

    def _discover(self):
        if self.root is None:
            raise ValueError("Configure a plugin directory")
        duplicates = set()
        for path in sorted(self.root.glob("*.whl")):
            try:
                package = inspect_wheel(path)
                name = package.spec.id
                if name in self.packages or name in duplicates:
                    duplicates.add(name)
                    self.packages.pop(name, None)
                    raise ValueError(f"Duplicate plugin ID {name}")
                self.packages[name] = package
            except (OSError, ValueError) as exc:
                self.errors.append(str(exc))
        path = self.root / "enabled.json"
        if path.exists():
            if path.is_symlink():
                raise ValueError("Invalid plugin enablement file")
            enabled = json.loads(path.read_text())
            if not isinstance(enabled, dict):
                raise ValueError("Expected enabled plugin digests")
            self.enabled = enabled

    def active(self, package):
        return self.enabled.get(package.spec.id) == package.digest

    def require(self, name, digest=None):
        if not isinstance(name, str) or name not in self.packages:
            raise ValueError(f"Unknown extension {name!r}")
        package = self.packages[name]
        if not self.active(package) or digest is not None and digest != package.digest:
            raise ValueError(f"Extension {name!r} is disabled or its package changed")
        return package

    def unavailable(self, package):
        if package.spec.kind == "task":
            return None
        try:
            program = command(self.worker)[0]
            if not which(program):
                return f"Missing worker executable {program}"
            if "inference" in package.spec.permissions and not api_profile_names(self.local):
                return "No host inference profiles configured in api_models"
        except (ValueError, RuntimeError) as error:
            return str(error)
        return None

    def inventory(self):
        rows = []
        for package in self.packages.values():
            detail = self.unavailable(package)
            enabled = self.active(package)
            spec = package.spec
            rows.append(
                {
                    **package.identity,
                    "label": spec.label,
                    "permissions": spec.permissions,
                    "settings": spec.model_dump()["settings"],
                    "tools": spec.tools,
                    "backends": spec.backends,
                    "enabled": enabled,
                    "available": detail is None,
                    "detail": detail or ("Enabled" if enabled else "Enable this package digest before use"),
                }
            )
        return {"plugins": rows, "errors": self.errors}

    def set_enabled(self, payload):
        request = EnableRequest.model_validate(payload)
        with _mutate(self.root):
            self.packages.clear()
            self.errors.clear()
            self.enabled.clear()
            if self.root is None or not self.root.is_dir():
                raise ValueError("Configure a plugin_worker.directory first")
            self._discover()
            package = self.packages.get(request.id)
            if package is None or package.digest != request.digest:
                raise ValueError("Plugin missing or changed. Refresh the catalog")
            if request.enabled:
                self.enabled[request.id] = request.digest
            else:
                self.enabled.pop(request.id, None)
            _atomic(self.root / "enabled.json", json.dumps(self.enabled, sort_keys=True).encode())
            return self.inventory()

    def install(self, wheel):
        if self.root is None:
            raise ValueError("Configure plugin_worker.directory in your local settings")
        package = inspect_wheel(wheel)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        with _mutate(self.root):
            _atomic(self.root / (package.spec.id + ".whl"), package.content())
        return package.identity
