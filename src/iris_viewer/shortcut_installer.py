"""Headless application icon generator and desktop/menu shortcut installer for IRIS.

Creates native macOS ``IRIS.app`` bundles (with ``Info.plist``, ``iris.icns``,
and a shell launcher bound to the active Python/Conda environment) and Windows
Start Menu / Desktop ``.lnk`` shortcuts (with multi-resolution ``iris.ico``)
without importing Qt, napari, PyTorch, or TensorFlow.
"""
from __future__ import annotations

import os
import plistlib
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageOps

from iris_viewer import __version__

_IRIS_BUNDLE_ID = "org.enfieldlab.iris"
_LSREGISTER_PATH = Path(
    "/System/Library/Frameworks/CoreServices.framework/"
    "Frameworks/LaunchServices.framework/Support/lsregister"
)
_POWERSHELL_SHORTCUT_CMD = (
    "$ErrorActionPreference = 'Stop'; "
    "$ws = New-Object -ComObject WScript.Shell; "
    "$sc = $ws.CreateShortcut($env:IRIS_LNK_PATH); "
    "$sc.TargetPath = $env:IRIS_TARGET_EXE; "
    "$sc.Arguments = $env:IRIS_TARGET_ARGS; "
    "$sc.IconLocation = \"$($env:IRIS_ICON_PATH),0\"; "
    "$sc.WorkingDirectory = $env:IRIS_WORKDIR; "
    "$sc.Description = 'IRIS Spatial-Omics Desktop Viewer'; "
    "$sc.Save()"
)


def resolve_iris_blink_gif_path() -> Optional[Path]:
    """Locate ``image/iris_blink.gif`` when running from a source checkout."""
    candidate = Path(__file__).resolve().parents[2] / "image" / "iris_blink.gif"
    return candidate if candidate.is_file() else None


def _draw_squircle_mask(size: int, radius: int, inset: int = 0) -> Image.Image:
    """Create a grayscale alpha mask for a rounded squircle."""
    mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask)
    x0 = max(0, inset)
    y0 = max(0, inset)
    x1 = max(x0, size - 1 - inset)
    y1 = max(y0, size - 1 - inset)
    r = max(1, radius - inset)
    draw.rounded_rectangle([x0, y0, x1, y1], radius=r, fill=255)
    return mask


def _draw_fallback_eye_emblem(canvas: Image.Image, size: int) -> None:
    """Render a crisp vector IRIS eye emblem onto *canvas*."""
    draw = ImageDraw.Draw(canvas)
    cx = size / 2.0
    cy = size / 2.0

    # Almond eye contour sampled smoothly via symmetric parabolic arcs
    eye_half_w = size * 0.36
    eye_half_h = size * 0.22
    n_steps = 48
    upper_pts: List[Tuple[float, float]] = []
    lower_pts: List[Tuple[float, float]] = []
    for idx in range(n_steps + 1):
        t = -1.0 + 2.0 * (idx / float(n_steps))
        px = cx + t * eye_half_w
        dy = eye_half_h * (1.0 - t * t)
        upper_pts.append((px, cy - dy))
        lower_pts.append((px, cy + dy))
    almond_pts = upper_pts + list(reversed(lower_pts[1:-1]))
    outline_w = max(2, int(round(size * 0.032)))
    draw.polygon(almond_pts, fill="#0F172A")
    draw.line(almond_pts + [almond_pts[0]], fill="#38BDF8", width=outline_w, joint="curve")

    # Iris circle
    iris_r = max(3.0, size * 0.165)
    draw.ellipse(
        [cx - iris_r, cy - iris_r, cx + iris_r, cy + iris_r],
        fill="#0EA5E9",
        outline="#7DD3FC",
        width=max(1, int(round(size * 0.014))),
    )

    # Pupil circle
    pupil_r = max(2.0, size * 0.075)
    draw.ellipse(
        [cx - pupil_r, cy - pupil_r, cx + pupil_r, cy + pupil_r],
        fill="#020617",
    )

    # Specular glint
    glint_r = max(1.0, size * 0.032)
    gx = cx - size * 0.055
    gy = cy - size * 0.055
    draw.ellipse(
        [gx - glint_r, gy - glint_r, gx + glint_r, gy + glint_r],
        fill="#E0F2FE",
    )


def _extract_gif_resting_foreground(gif_path: Path, target_box: int) -> Optional[Image.Image]:
    """Extract resting frame 45 from *gif_path* with outer black background keyed transparent."""
    try:
        with Image.open(gif_path) as gif_img:
            n_frames = max(1, int(getattr(gif_img, "n_frames", 1)))
            frame_idx = min(45, n_frames - 1)
            gif_img.seek(frame_idx)
            rgba = gif_img.convert("RGBA")
    except Exception:
        return None

    bbox = rgba.convert("RGB").getbbox()
    if bbox is not None:
        rgba = rgba.crop(bbox)
    contained = ImageOps.contain(
        rgba,
        (target_box, target_box),
        method=Image.Resampling.LANCZOS,
    )
    padded = Image.new("RGBA", (contained.width + 4, contained.height + 4), (0, 0, 0, 255))
    padded.paste(contained, (2, 2))
    ImageDraw.floodfill(padded, (0, 0), (0, 0, 0, 0), thresh=28)
    fg = padded.crop((2, 2, 2 + contained.width, 2 + contained.height))
    return fg


def generate_iris_app_icon_image(
    size: int = 1024,
    *,
    gif_path: Optional[Path] = None,
) -> Image.Image:
    """Generate the rounded-squircle IRIS application icon as an RGBA Pillow image."""
    dim = max(16, int(size))
    radius = dim // 5
    border_w = max(2, dim // 64)

    canvas = Image.new("RGBA", (dim, dim), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle(
        [0, 0, dim - 1, dim - 1],
        radius=radius,
        fill="#0B1120",
    )

    resolved_gif = gif_path if gif_path is not None else resolve_iris_blink_gif_path()
    used_gif = False
    if resolved_gif is not None and Path(resolved_gif).is_file():
        inner_box = max(8, int(round(dim * 0.80)))
        fg = _extract_gif_resting_foreground(Path(resolved_gif), inner_box)
        if fg is not None:
            fg_layer = Image.new("RGBA", (dim, dim), (0, 0, 0, 0))
            ox = (dim - fg.width) // 2
            oy = (dim - fg.height) // 2
            fg_layer.paste(fg, (ox, oy), fg)
            clip_mask = _draw_squircle_mask(dim, radius=radius, inset=border_w)
            clipped_fg = Image.composite(fg_layer, Image.new("RGBA", (dim, dim), (0, 0, 0, 0)), clip_mask)
            canvas = Image.alpha_composite(canvas, clipped_fg)
            used_gif = True

    if not used_gif:
        _draw_fallback_eye_emblem(canvas, dim)

    border_draw = ImageDraw.Draw(canvas)
    border_draw.rounded_rectangle(
        [0, 0, dim - 1, dim - 1],
        radius=radius,
        outline="#38BDF8",
        width=border_w,
    )
    return canvas


def write_macos_icns(dest: Path, *, gif_path: Optional[Path] = None) -> Path:
    """Write a multi-resolution macOS ``.icns`` icon file to *dest*."""
    out_path = Path(dest)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = generate_iris_app_icon_image(1024, gif_path=gif_path)
    img.save(out_path, format="ICNS")
    return out_path


def write_windows_ico(dest: Path, *, gif_path: Optional[Path] = None) -> Path:
    """Write a multi-resolution Windows ``.ico`` icon file (16..256 px) to *dest*."""
    out_path = Path(dest)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = generate_iris_app_icon_image(256, gif_path=gif_path)
    ico_sizes = [(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
    img.save(out_path, format="ICO", sizes=ico_sizes)
    return out_path


def _normalize_platform(target_platform: Optional[str]) -> str:
    raw = (target_platform or sys.platform).strip().lower()
    if raw in ("darwin", "macos", "mac"):
        return "darwin"
    if raw in ("win32", "windows", "win"):
        return "win32"
    raise ValueError(
        f"Unsupported platform {raw!r} for IRIS shortcut installation; expected 'darwin' or 'win32'."
    )


def _escape_sh_dq(value: str) -> str:
    """Escape characters that have special meaning inside POSIX double quotes."""
    return (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("$", "\\$")
        .replace("`", "\\`")
    )


def _resolve_conda_prefix(python_exe: Path, *, using_default_python: bool) -> str:
    candidate_prefix = python_exe.parent.parent
    if (candidate_prefix / "conda-meta").is_dir():
        return str(candidate_prefix)
    if using_default_python:
        env_conda = os.environ.get("CONDA_PREFIX", "").strip()
        if env_conda:
            return env_conda
    return ""


def _build_macos_launcher_script(
    python_exe: Path,
    *,
    using_default_python: bool,
) -> str:
    bin_dir = _escape_sh_dq(str(python_exe.parent))
    py_str = _escape_sh_dq(str(python_exe))
    conda_prefix = _resolve_conda_prefix(
        python_exe, using_default_python=using_default_python
    )
    lines = [
        "#!/bin/sh",
        f'export PATH="{bin_dir}:$PATH"',
    ]
    if conda_prefix:
        lines.append(f'export CONDA_PREFIX="{_escape_sh_dq(conda_prefix)}"')
    lines.append(f'exec "{py_str}" -m iris_viewer.main "$@"')
    return "\n".join(lines) + "\n"


def _is_iris_app_bundle(path: Path) -> bool:
    if path.is_symlink():
        return True
    if not path.is_dir():
        return False
    plist_path = path / "Contents" / "Info.plist"
    if not plist_path.is_file():
        return False
    try:
        data = plistlib.loads(plist_path.read_bytes())
        return data.get("CFBundleIdentifier") == _IRIS_BUNDLE_ID
    except Exception:
        return False


def _remove_macos_entry(path: Path, *, dry_run: bool, removed: List[str]) -> None:
    if path.is_symlink():
        if not dry_run:
            path.unlink()
        removed.append(str(path))
    elif path.is_dir() and _is_iris_app_bundle(path):
        if not dry_run:
            shutil.rmtree(path)
        removed.append(str(path))


def _install_macos_shortcut(
    *,
    resolved_home: Path,
    resolved_python: Path,
    using_default_python: bool,
    desktop: Optional[bool],
    uninstall: bool,
    dry_run: bool,
    use_lsregister: bool,
    exec_runner: Callable[..., Any],
) -> Dict[str, Any]:
    app_bundle = resolved_home / "Applications" / "IRIS.app"
    desktop_link = resolved_home / "Desktop" / "IRIS.app"
    contents_dir = app_bundle / "Contents"
    info_plist_path = contents_dir / "Info.plist"
    icon_path = contents_dir / "Resources" / "iris.icns"
    launcher_path = contents_dir / "MacOS" / "iris-launcher"
    include_desktop = bool(desktop is True)

    installed_paths: List[str] = []
    removed_paths: List[str] = []

    if uninstall:
        _remove_macos_entry(desktop_link, dry_run=dry_run, removed=removed_paths)
        _remove_macos_entry(app_bundle, dry_run=dry_run, removed=removed_paths)
        return {
            "platform": "darwin",
            "action": "uninstall",
            "dry_run": bool(dry_run),
            "desktop": include_desktop,
            "python_executable": str(resolved_python),
            "target_executable": str(launcher_path),
            "app_bundle": str(app_bundle),
            "launcher_path": str(launcher_path),
            "info_plist_path": str(info_plist_path),
            "desktop_shortcut": str(desktop_link),
            "start_menu_shortcut": None,
            "icon_path": str(icon_path),
            "installed_paths": installed_paths,
            "removed_paths": removed_paths,
            "primary_path": str(app_bundle),
        }

    plist_payload = {
        "CFBundleName": "IRIS",
        "CFBundleDisplayName": "IRIS",
        "CFBundleIdentifier": _IRIS_BUNDLE_ID,
        "CFBundleVersion": __version__,
        "CFBundleShortVersionString": __version__,
        "CFBundlePackageType": "APPL",
        "CFBundleExecutable": "iris-launcher",
        "CFBundleIconFile": "iris",
        "NSHighResolutionCapable": True,
    }
    plist_text = plistlib.dumps(plist_payload).decode("utf-8")
    launcher_text = _build_macos_launcher_script(
        resolved_python, using_default_python=using_default_python
    )

    installed_paths.extend([str(app_bundle), str(info_plist_path), str(icon_path), str(launcher_path)])
    if include_desktop:
        installed_paths.append(str(desktop_link))

    if not dry_run:
        (contents_dir / "MacOS").mkdir(parents=True, exist_ok=True)
        (contents_dir / "Resources").mkdir(parents=True, exist_ok=True)
        info_plist_path.write_text(plist_text, encoding="utf-8")
        write_macos_icns(icon_path)
        launcher_path.write_text(launcher_text, encoding="utf-8")
        launcher_path.chmod(0o755)

        if include_desktop:
            desktop_link.parent.mkdir(parents=True, exist_ok=True)
            if desktop_link.is_symlink():
                desktop_link.unlink()
            elif desktop_link.exists():
                if _is_iris_app_bundle(desktop_link):
                    shutil.rmtree(desktop_link)
                else:
                    raise FileExistsError(
                        f"Refusing to overwrite non-IRIS file at Desktop path: {desktop_link}"
                    )
            desktop_link.symlink_to(app_bundle)

        if use_lsregister and _LSREGISTER_PATH.is_file():
            try:
                exec_runner(
                    [str(_LSREGISTER_PATH), "-f", str(app_bundle)],
                    check=False,
                    capture_output=True,
                    text=True,
                )
            except Exception:
                pass

    return {
        "platform": "darwin",
        "action": "install",
        "dry_run": bool(dry_run),
        "desktop": include_desktop,
        "python_executable": str(resolved_python),
        "target_executable": str(launcher_path),
        "app_bundle": str(app_bundle),
        "launcher_path": str(launcher_path),
        "info_plist_path": str(info_plist_path),
        "desktop_shortcut": str(desktop_link) if include_desktop else None,
        "start_menu_shortcut": None,
        "icon_path": str(icon_path),
        "installed_paths": installed_paths,
        "removed_paths": removed_paths,
        "primary_path": str(app_bundle),
    }


def _resolve_windows_target_exe(resolved_python: Path) -> Path:
    pythonw = resolved_python.parent / "pythonw.exe"
    if pythonw.is_file():
        return pythonw
    return resolved_python


def _install_windows_shortcut(
    *,
    resolved_home: Path,
    resolved_appdata: Path,
    resolved_localappdata: Path,
    resolved_python: Path,
    desktop: Optional[bool],
    uninstall: bool,
    dry_run: bool,
    exec_runner: Callable[..., Any],
) -> Dict[str, Any]:
    target_exe = _resolve_windows_target_exe(resolved_python)
    icon_path = resolved_localappdata / "iris" / "iris.ico"
    start_menu_lnk = (
        resolved_appdata
        / "Microsoft"
        / "Windows"
        / "Start Menu"
        / "Programs"
        / "IRIS.lnk"
    )
    desktop_lnk = resolved_home / "Desktop" / "IRIS.lnk"
    include_desktop = desktop is None or bool(desktop)

    installed_paths: List[str] = []
    removed_paths: List[str] = []

    if uninstall:
        for cand in (start_menu_lnk, desktop_lnk, icon_path):
            if cand.exists() or cand.is_symlink():
                if not dry_run:
                    cand.unlink()
                removed_paths.append(str(cand))
        return {
            "platform": "win32",
            "action": "uninstall",
            "dry_run": bool(dry_run),
            "desktop": include_desktop,
            "python_executable": str(resolved_python),
            "target_executable": str(target_exe),
            "app_bundle": None,
            "launcher_path": None,
            "info_plist_path": None,
            "desktop_shortcut": str(desktop_lnk),
            "start_menu_shortcut": str(start_menu_lnk),
            "icon_path": str(icon_path),
            "installed_paths": installed_paths,
            "removed_paths": removed_paths,
            "primary_path": str(start_menu_lnk),
        }

    target_links: List[Path] = [start_menu_lnk]
    if include_desktop:
        target_links.append(desktop_lnk)

    installed_paths.append(str(icon_path))
    installed_paths.extend(str(p) for p in target_links)

    if not dry_run:
        write_windows_ico(icon_path)
        for lnk_path in target_links:
            lnk_path.parent.mkdir(parents=True, exist_ok=True)
            ps_env = os.environ.copy()
            ps_env.update(
                {
                    "IRIS_LNK_PATH": str(lnk_path),
                    "IRIS_TARGET_EXE": str(target_exe),
                    "IRIS_TARGET_ARGS": "-m iris_viewer.main",
                    "IRIS_ICON_PATH": str(icon_path),
                    "IRIS_WORKDIR": str(resolved_home),
                }
            )
            exec_runner(
                [
                    "powershell.exe",
                    "-NoProfile",
                    "-NonInteractive",
                    "-Command",
                    _POWERSHELL_SHORTCUT_CMD,
                ],
                env=ps_env,
                check=True,
                capture_output=True,
                text=True,
            )

    return {
        "platform": "win32",
        "action": "install",
        "dry_run": bool(dry_run),
        "desktop": include_desktop,
        "python_executable": str(resolved_python),
        "target_executable": str(target_exe),
        "app_bundle": None,
        "launcher_path": None,
        "info_plist_path": None,
        "desktop_shortcut": str(desktop_lnk) if include_desktop else None,
        "start_menu_shortcut": str(start_menu_lnk),
        "icon_path": str(icon_path),
        "installed_paths": installed_paths,
        "removed_paths": removed_paths,
        "primary_path": str(desktop_lnk if include_desktop else start_menu_lnk),
    }


def install_desktop_shortcut(
    *,
    desktop: Optional[bool] = None,
    uninstall: bool = False,
    dry_run: bool = False,
    target_platform: Optional[str] = None,
    home_dir: Optional[Path] = None,
    appdata_dir: Optional[Path] = None,
    localappdata_dir: Optional[Path] = None,
    python_executable: Optional[Path] = None,
    runner: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """Install or uninstall native macOS ``IRIS.app`` or Windows ``IRIS.lnk`` shortcuts."""
    plat = _normalize_platform(target_platform)
    resolved_home = Path(home_dir).expanduser() if home_dir is not None else Path.home()
    using_default_python = python_executable is None
    resolved_python = (
        Path(python_executable)
        if python_executable is not None
        else Path(sys.executable)
    )
    exec_runner = runner if runner is not None else subprocess.run

    if plat == "darwin":
        return _install_macos_shortcut(
            resolved_home=resolved_home,
            resolved_python=resolved_python,
            using_default_python=using_default_python,
            desktop=desktop,
            uninstall=uninstall,
            dry_run=dry_run,
            use_lsregister=(home_dir is None),
            exec_runner=exec_runner,
        )

    resolved_appdata = (
        Path(appdata_dir).expanduser()
        if appdata_dir is not None
        else Path(os.environ.get("APPDATA") or (resolved_home / "AppData" / "Roaming"))
    )
    resolved_localappdata = (
        Path(localappdata_dir).expanduser()
        if localappdata_dir is not None
        else Path(
            os.environ.get("LOCALAPPDATA") or (resolved_home / "AppData" / "Local")
        )
    )
    return _install_windows_shortcut(
        resolved_home=resolved_home,
        resolved_appdata=resolved_appdata,
        resolved_localappdata=resolved_localappdata,
        resolved_python=resolved_python,
        desktop=desktop,
        uninstall=uninstall,
        dry_run=dry_run,
        exec_runner=exec_runner,
    )
