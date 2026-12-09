from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from html import escape
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence
try:
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
except ModuleNotFoundError:
    from dateutil.tz import gettz

    class ZoneInfoNotFoundError(KeyError):
        pass

    def ZoneInfo(key: str):
        zone = gettz(key)
        if zone is None:
            raise ZoneInfoNotFoundError(key)
        return zone

import yaml

from ..paths import ROOT

CONFIG_SCHEMA_VERSION = "novapptbench_evaluation_runtime_profile_config_v1"
MANIFEST_SCHEMA_VERSION = "novapptbench_evaluation_runtime_profile_manifest_v1"
BINDING_SCHEMA_VERSION = "novapptbench_evaluation_runtime_binding_v1"
DEFAULT_CONFIG_PATH = Path("configs/runtime/evaluation.yaml")
FONTCONFIG_ROOT_TOKEN = "{{FONT_ROOT}}"
FONT_SUFFIXES = frozenset({".otc", ".otf", ".ttc", ".ttf", ".woff", ".woff2"})
_HASH_RE = re.compile(r"^[0-9a-f]{64}$")
_PROFILE_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*-v[1-9][0-9]*$")
_VERSION_RE = re.compile(r"(?<![0-9])([0-9]+(?:\.[0-9]+){3})(?![0-9])")
_LOCALE_RE = re.compile(r"^[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})*$")
_ENV_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
_SENSITIVE_ENV_PARTS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")


class RuntimeProfileError(ValueError):
    pass


@dataclass(frozen=True)
class FontAsset:
    path: str
    sha256: str
    license: str

    def identity(self) -> dict[str, str]:
        return {"path": self.path, "sha256": self.sha256, "license": self.license}


@dataclass(frozen=True)
class EvaluationRuntimeProfile:
    profile_name: str
    profile_id: str
    profile_fingerprint_sha256: str
    chromium_executable: Path
    chromium_version: str
    chromium_sha256: str
    viewport_width: int
    viewport_height: int
    device_scale_factor: float
    locale: str
    timezone: str
    font_root: Path
    fontconfig_template_sha256: str
    fontconfig_text: str
    fontconfig_sha256: str
    fontconfig_output_name: str
    fonts: tuple[FontAsset, ...]

    def browser_context_options(self) -> dict[str, object]:
        return {
            "viewport": {"width": self.viewport_width, "height": self.viewport_height},
            "device_scale_factor": self.device_scale_factor,
            "locale": self.locale,
            "timezone_id": self.timezone,
        }

    def manifest(self) -> dict[str, object]:
        return {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "profile_id": self.profile_id,
            "profile_name": self.profile_name,
            "profile_fingerprint_sha256": self.profile_fingerprint_sha256,
            "chromium": {
                "executable": str(self.chromium_executable),
                "version": self.chromium_version,
                "sha256": self.chromium_sha256,
            },
            "viewport": {"width": self.viewport_width, "height": self.viewport_height},
            "device_scale_factor": self.device_scale_factor,
            "locale": self.locale,
            "timezone": self.timezone,
            "fontconfig": {
                "file": self.fontconfig_output_name,
                "sha256": self.fontconfig_sha256,
                "template_sha256": self.fontconfig_template_sha256,
            },
            "fonts": {
                "root": str(self.font_root),
                "inventory_mode": "exact",
                "files": [font.identity() for font in self.fonts],
            },
        }


def _fail(message: str) -> RuntimeProfileError:
    return RuntimeProfileError(message)


def _mapping(value: object, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise _fail(f"{name} must be a mapping")
    return value


def _only_keys(value: Mapping[str, Any], allowed: set[str], name: str) -> None:
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise _fail(f"{name} contains unknown keys: {', '.join(unknown)}")


def _required_string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _fail(f"{name} must be a non-empty string")
    return value.strip()


def _expected_sha256(value: object, name: str) -> str:
    digest = _required_string(value, name).lower()
    if not _HASH_RE.fullmatch(digest):
        raise _fail(f"{name} must be a lowercase SHA-256 digest")
    return digest


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_env_name(name: str, field: str) -> str:
    if not _ENV_NAME_RE.fullmatch(name):
        raise _fail(f"{field} is not a valid environment variable name")
    if any(part in name for part in _SENSITIVE_ENV_PARTS):
        raise _fail(f"{field} may not reference a credential-bearing environment variable")
    return name


def _env_names(value: object, field: str) -> tuple[str, ...]:
    if value is None:
        return ()
    raw_names: Sequence[object] = value if isinstance(value, list) else (value,)
    names = tuple(_validate_env_name(_required_string(item, field), field) for item in raw_names)
    if len(set(names)) != len(names):
        raise _fail(f"{field} contains duplicate environment variable names")
    return names


def _resolved_path(
    section: Mapping[str, Any],
    *,
    path_key: str,
    env_key: str,
    config_dir: Path,
    env: Mapping[str, str],
    field: str,
) -> Path:
    names = _env_names(section.get(env_key), f"{field}.{env_key}")
    for name in names:
        raw = env.get(name, "").strip()
        if not raw:
            continue
        candidate = Path(raw).expanduser()
        if not candidate.is_absolute():
            raise _fail(f"{name} must contain an absolute path")
        return candidate.resolve()
    configured = section.get(path_key)
    if configured is None:
        expected = ", ".join(names) if names else f"{field}.{path_key}"
        raise _fail(f"{field} is not configured; set one of: {expected}")
    raw_path = Path(_required_string(configured, f"{field}.{path_key}")).expanduser()
    return (raw_path if raw_path.is_absolute() else config_dir / raw_path).resolve()


def _regular_file(path: Path, field: str) -> None:
    if not path.is_file():
        raise _fail(f"{field} is not a regular file: {path}")


def _check_file_sha(path: Path, expected: str, field: str) -> str:
    actual = _sha256_file(path)
    if actual != expected:
        raise _fail(f"{field} SHA-256 mismatch: expected {expected}, got {actual}")
    return actual


def _probe_chromium_version(executable: Path) -> str:
    try:
        result = subprocess.run(
            [str(executable), "--version"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
            env={"LANG": "C", "LC_ALL": "C", "PATH": os.defpath},
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise _fail(f"could not read Chromium version from {executable}: {type(exc).__name__}: {exc}") from exc
    output = " ".join(part.strip() for part in (result.stdout, result.stderr) if part.strip())
    matches = _VERSION_RE.findall(output)
    if len(matches) != 1:
        raise _fail(f"Chromium --version must contain exactly one four-part version, got: {output!r}")
    return matches[0]


def _font_path(root: Path, relative: str) -> Path:
    pure = PurePosixPath(relative)
    if pure.is_absolute() or ".." in pure.parts or not pure.parts:
        raise _fail(f"font path must be a safe relative POSIX path: {relative!r}")
    if pure.suffix.lower() not in FONT_SUFFIXES:
        raise _fail(f"unsupported font file suffix: {relative!r}")
    resolved = (root / Path(*pure.parts)).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise _fail(f"font path escapes the configured root: {relative!r}") from exc
    return resolved


def _load_fonts(value: object, root: Path) -> tuple[FontAsset, ...]:
    if not isinstance(value, list) or not value:
        raise _fail("fonts.files must be a non-empty list")
    assets: list[FontAsset] = []
    for index, item in enumerate(value):
        field = f"fonts.files[{index}]"
        entry = _mapping(item, field)
        _only_keys(entry, {"path", "sha256", "license"}, field)
        relative = _required_string(entry.get("path"), f"{field}.path")
        digest = _expected_sha256(entry.get("sha256"), f"{field}.sha256")
        license_name = _required_string(entry.get("license"), f"{field}.license")
        path = _font_path(root, relative)
        _regular_file(path, f"{field}.path")
        _check_file_sha(path, digest, f"{field}.path")
        assets.append(FontAsset(path=relative, sha256=digest, license=license_name))
    paths = [asset.path for asset in assets]
    if len(set(paths)) != len(paths):
        raise _fail("fonts.files contains duplicate paths")
    return tuple(sorted(assets, key=lambda asset: asset.path))


def _render_fontconfig(template_path: Path, expected_sha: str, font_root: Path) -> tuple[str, str, str]:
    _regular_file(template_path, "fontconfig.template")
    template_bytes = template_path.read_bytes()
    template_sha = _sha256_bytes(template_bytes)
    if template_sha != expected_sha:
        raise _fail(f"fontconfig.template SHA-256 mismatch: expected {expected_sha}, got {template_sha}")
    try:
        template = template_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise _fail("fontconfig.template must be UTF-8") from exc
    if template.count(FONTCONFIG_ROOT_TOKEN) != 1:
        raise _fail(f"fontconfig.template must contain {FONTCONFIG_ROOT_TOKEN!r} exactly once")
    rendered = template.replace(FONTCONFIG_ROOT_TOKEN, escape(str(font_root), quote=False))
    if not rendered.endswith("\n"):
        rendered += "\n"
    try:
        xml_root = ET.fromstring(rendered)
    except ET.ParseError as exc:
        raise _fail(f"rendered fontconfig is not valid XML: {exc}") from exc
    if xml_root.tag != "fontconfig":
        raise _fail("fontconfig.template root element must be <fontconfig>")
    if xml_root.findall(".//include") or xml_root.findall(".//remap-dir"):
        raise _fail("fontconfig.template may not include or remap external font configuration")
    directories = [node.text.strip() for node in xml_root.findall(".//dir") if node.text and node.text.strip()]
    if directories != [str(font_root)]:
        raise _fail("fontconfig.template must expose exactly the configured font root")
    return rendered, template_sha, _sha256_bytes(rendered.encode("utf-8"))


def _identity_payload(
    *,
    profile_name: str,
    chromium_version: str,
    chromium_sha256: str,
    viewport_width: int,
    viewport_height: int,
    device_scale_factor: float,
    locale: str,
    timezone: str,
    fontconfig_template_sha256: str,
    fonts: tuple[FontAsset, ...],
) -> dict[str, object]:
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "profile_name": profile_name,
        "chromium": {"version": chromium_version, "sha256": chromium_sha256},
        "viewport": {"width": viewport_width, "height": viewport_height},
        "device_scale_factor": device_scale_factor,
        "locale": locale,
        "timezone": timezone,
        "fontconfig_template_sha256": fontconfig_template_sha256,
        "fonts": [font.identity() for font in fonts],
    }


def load_evaluation_runtime_profile(
    config_path: Path | None = None,
    *,
    root: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> EvaluationRuntimeProfile:
    active_root = (root or ROOT).resolve()
    path = (config_path or active_root / DEFAULT_CONFIG_PATH).resolve()
    _regular_file(path, "runtime profile config")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise _fail(f"could not parse runtime profile config {path}: {exc}") from exc
    config = _mapping(raw, "runtime profile config")
    _only_keys(
        config,
        {
            "schema_version",
            "profile_name",
            "chromium",
            "viewport",
            "device_scale_factor",
            "locale",
            "timezone",
            "fontconfig",
            "fonts",
        },
        "runtime profile config",
    )
    schema_version = _required_string(config.get("schema_version"), "schema_version")
    if schema_version != CONFIG_SCHEMA_VERSION:
        raise _fail(f"unsupported runtime profile schema_version: {schema_version}")
    profile_name = _required_string(config.get("profile_name"), "profile_name")
    if not _PROFILE_RE.fullmatch(profile_name):
        raise _fail("profile_name must be lowercase and end in a numeric -vN version")

    active_env = os.environ if env is None else env
    config_dir = path.parent
    chromium = _mapping(config.get("chromium"), "chromium")
    _only_keys(chromium, {"executable", "executable_env", "version", "sha256"}, "chromium")
    executable = _resolved_path(
        chromium,
        path_key="executable",
        env_key="executable_env",
        config_dir=config_dir,
        env=active_env,
        field="chromium.executable",
    )
    _regular_file(executable, "chromium.executable")
    if not os.access(executable, os.X_OK):
        raise _fail(f"chromium.executable is not executable: {executable}")
    chromium_sha = _expected_sha256(chromium.get("sha256"), "chromium.sha256")
    _check_file_sha(executable, chromium_sha, "chromium.executable")
    expected_version = _required_string(chromium.get("version"), "chromium.version")
    if not _VERSION_RE.fullmatch(expected_version):
        raise _fail("chromium.version must be a four-part numeric version")
    actual_version = _probe_chromium_version(executable)
    if actual_version != expected_version:
        raise _fail(f"Chromium version mismatch: expected {expected_version}, got {actual_version}")

    viewport = _mapping(config.get("viewport"), "viewport")
    _only_keys(viewport, {"width", "height"}, "viewport")
    width, height = viewport.get("width"), viewport.get("height")
    if isinstance(width, bool) or isinstance(height, bool) or (width, height) != (1280, 720):
        raise _fail("viewport must be exactly 1280x720")
    device_scale = config.get("device_scale_factor")
    if isinstance(device_scale, bool) or not isinstance(device_scale, (int, float)):
        raise _fail("device_scale_factor must be a positive finite number")
    device_scale = float(device_scale)
    if not math.isfinite(device_scale) or device_scale <= 0:
        raise _fail("device_scale_factor must be a positive finite number")
    locale = _required_string(config.get("locale"), "locale")
    if not _LOCALE_RE.fullmatch(locale):
        raise _fail(f"invalid locale: {locale}")
    timezone = _required_string(config.get("timezone"), "timezone")
    try:
        ZoneInfo(timezone)
    except ZoneInfoNotFoundError as exc:
        raise _fail(f"unknown timezone: {timezone}") from exc

    fonts_config = _mapping(config.get("fonts"), "fonts")
    _only_keys(fonts_config, {"root", "root_env", "files"}, "fonts")
    font_root = _resolved_path(
        fonts_config,
        path_key="root",
        env_key="root_env",
        config_dir=config_dir,
        env=active_env,
        field="fonts.root",
    )
    if not font_root.is_dir():
        raise _fail(f"fonts.root is not a directory: {font_root}")
    fonts = _load_fonts(fonts_config.get("files"), font_root)

    fontconfig = _mapping(config.get("fontconfig"), "fontconfig")
    _only_keys(fontconfig, {"template", "sha256", "output_name"}, "fontconfig")
    template_raw = Path(_required_string(fontconfig.get("template"), "fontconfig.template"))
    template_path = (template_raw if template_raw.is_absolute() else config_dir / template_raw).resolve()
    template_expected_sha = _expected_sha256(fontconfig.get("sha256"), "fontconfig.sha256")
    fontconfig_text, template_sha, rendered_sha = _render_fontconfig(
        template_path,
        template_expected_sha,
        font_root,
    )
    output_name = _required_string(fontconfig.get("output_name"), "fontconfig.output_name")
    if Path(output_name).name != output_name or not output_name.endswith(".conf"):
        raise _fail("fontconfig.output_name must be a plain .conf filename")

    identity = _identity_payload(
        profile_name=profile_name,
        chromium_version=actual_version,
        chromium_sha256=chromium_sha,
        viewport_width=width,
        viewport_height=height,
        device_scale_factor=device_scale,
        locale=locale,
        timezone=timezone,
        fontconfig_template_sha256=template_sha,
        fonts=fonts,
    )
    fingerprint = _sha256_bytes(
        json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    )
    return EvaluationRuntimeProfile(
        profile_name=profile_name,
        profile_id=f"{profile_name}-{fingerprint[:16]}",
        profile_fingerprint_sha256=fingerprint,
        chromium_executable=executable,
        chromium_version=actual_version,
        chromium_sha256=chromium_sha,
        viewport_width=width,
        viewport_height=height,
        device_scale_factor=device_scale,
        locale=locale,
        timezone=timezone,
        font_root=font_root,
        fontconfig_template_sha256=template_sha,
        fontconfig_text=fontconfig_text,
        fontconfig_sha256=rendered_sha,
        fontconfig_output_name=output_name,
        fonts=fonts,
    )


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
            temporary = Path(stream.name)
        temporary.replace(path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def write_evaluation_runtime_manifest(
    profile: EvaluationRuntimeProfile,
    manifest_path: Path,
) -> dict[str, object]:
    manifest_path = manifest_path.resolve()
    fontconfig_path = manifest_path.parent / profile.fontconfig_output_name
    _atomic_write(fontconfig_path, profile.fontconfig_text)
    manifest = profile.manifest()
    _atomic_write(
        manifest_path,
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
    )
    return manifest


def validate_evaluation_runtime_sidecar(
    profile: EvaluationRuntimeProfile,
    sidecar_path: Path,
) -> dict[str, object]:


    try:
        raw = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise _fail(f"could not read evaluation runtime sidecar {sidecar_path}: {exc}") from exc
    sidecar = _mapping(raw, "evaluation runtime sidecar")
    expected_manifest = profile.manifest()
    for key, expected in expected_manifest.items():
        if sidecar.get(key) != expected:
            raise _fail(f"evaluation runtime sidecar {key} does not match the loaded profile")

    binding = _mapping(sidecar.get("runtime_binding"), "evaluation runtime sidecar.runtime_binding")
    _only_keys(
        binding,
        {
            "schema_version",
            "state",
            "browser_launch_options",
            "browser_context_options",
            "browser_version",
            "fontconfig",
            "runtime_environment",
        },
        "evaluation runtime sidecar.runtime_binding",
    )
    if binding.get("schema_version") != BINDING_SCHEMA_VERSION or binding.get("state") != "bound":
        raise _fail("evaluation runtime sidecar was not emitted by a bound Playwright context")
    expected_launch = {
        "headless": True,
        "executable_path": str(profile.chromium_executable),
    }
    if binding.get("browser_launch_options") != expected_launch:
        raise _fail("evaluation runtime sidecar browser launch options do not match the loaded profile")
    if binding.get("browser_context_options") != profile.browser_context_options():
        raise _fail("evaluation runtime sidecar browser context options do not match the loaded profile")
    if binding.get("browser_version") != profile.chromium_version:
        raise _fail("evaluation runtime sidecar browser version does not match the loaded profile")

    actual_fontconfig = _mapping(binding.get("fontconfig"), "evaluation runtime sidecar.runtime_binding.fontconfig")
    actual_fontconfig_path = Path(str(actual_fontconfig.get("file") or "")).expanduser()
    if (
        not actual_fontconfig_path.is_absolute()
        or not actual_fontconfig_path.is_file()
        or actual_fontconfig.get("sha256") != profile.fontconfig_sha256
        or _sha256_file(actual_fontconfig_path) != profile.fontconfig_sha256
    ):
        raise _fail("evaluation runtime sidecar fontconfig does not match the loaded profile")
    expected_environment = {
        "DYNAMIC_EVAL_TEMPORAL_VIDEO_FPS": 6,
        "DYNAMIC_EVAL_INTERACTION_VIDEO_FPS": 6,
        "DYNAMIC_EVAL_GEMINI_VIDEO_FPS": 6,
    }
    if binding.get("runtime_environment") != expected_environment:
        raise _fail("evaluation runtime sidecar temporal media settings do not match the formal profile")
    return dict(sidecar)
