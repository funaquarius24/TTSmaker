#!/usr/bin/env python3
"""Generate speech audio for one or more scenes using a chosen TTS API."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from providers import (
    ConfigError,
    Env,
    Provider,
    ProviderError,
    get_provider,
    get_providers,
)

RAW_FORMATS = {"pcm", "ulaw", "alaw"}

_DELIMITER_RE = re.compile(r"^\s*(?:-{3,}|={3,})\s*$")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_BOLD_TITLE_RE = re.compile(r"^\s*(?:\*\*(.+?)\*\*|__(.+?)__)\s*:?\s*$")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_SCENE_LABEL_RE = re.compile(r"^\s*scene\s+\d+\s*(?:[:\-.\u2013\u2014]\s*(.*))?$", re.IGNORECASE)
_ENV_LINE_RE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$")


@dataclass
class Scene:
    text: str
    name: str | None = None
    voice: str | None = None
    model: str | None = None
    speed: float | None = None
    instructions: str | None = None


@dataclass
class Job:
    scene: Scene
    voice: str
    model: str | None
    speed: float
    instructions: str | None
    language: str | None
    chunks: list[str]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tts.py",
        description="Generate speech audio from one or more scenes using a TTS API.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
        epilog="""Examples:
  python tts.py --api openai --scene "Hello there." --scene "General Kenobi!"
  python tts.py --api openai --input scenes.json --combine --out-dir audio
  python tts.py --api elevenlabs --input script.md --voice 21m00Tcm4TlvDq8ikWAM
  python tts.py --api openai --input scenes.json --format wav --speed 1.1
  python tts.py --input scenes.json --dry-run --api openai

Scene input:
  --scene TEXT       Repeatable; each value is one scene.
  --input FILE       .json: a list of strings/objects or {"scenes": [...]}. Scene object keys:
                     text (required; aliases: content, scene, prompt, script), name/title/id,
                     voice, model, speed, instructions (optional per-scene overrides).
                     .md/.txt/other: scenes separated by lines of --- or ===. Markdown headings,
                     standalone bold titles (e.g. **Scene 1**), and lines like "Scene 1: Title"
                     start a new scene and become its name. Fenced code blocks (``` or ~~~)
                     around scene text are unwrapped automatically.
                     Piped stdin is used when neither --scene nor --input is given.

Supported APIs (keys are read from the env file or existing environment variables):
  openai       OPENAI_API_KEY
               default model gpt-4o-mini-tts, voice alloy, instructions supported
               formats: mp3, wav, opus, aac, flac, pcm
  elevenlabs   ELEVENLABS_API_KEY (or XI_API_KEY)
               default model eleven_multilingual_v2, voice 21m00Tcm4TlvDq8ikWAM
               formats: mp3, mp3_high, pcm, ulaw, alaw, opus, or raw output_format
  google       GOOGLE_API_KEY (Google Cloud TTS)
               default voice en-US-Neural2-F, formats: mp3, wav, ogg
  azure        AZURE_SPEECH_KEY and AZURE_SPEECH_REGION
               default voice en-US-JennyNeural, formats: mp3, wav, ogg

The API key file is --env-file if given; otherwise the first .env.py or .env found in
the current directory or next to this script is used. Existing environment variables
take precedence over values in the file.
""",
    )
    parser.add_argument(
        "--api",
        "--provider",
        dest="api",
        help="TTS API: openai, elevenlabs, google, azure (default: auto-detect from available keys)",
    )
    parser.add_argument(
        "--scene",
        action="append",
        default=[],
        metavar="TEXT",
        help="Scene text; repeat for multiple scenes",
    )
    parser.add_argument(
        "--input",
        "-i",
        metavar="FILE",
        help="Read scenes from a JSON, Markdown, or text file (use '-' for stdin)",
    )
    parser.add_argument(
        "--out-dir",
        "-o",
        default="output",
        help="Output directory (default: output)",
    )
    parser.add_argument("--voice", help="Voice name or ID (overrides the provider default)")
    parser.add_argument("--model", help="Model name (provider-specific)")
    parser.add_argument(
        "--format",
        "-f",
        dest="fmt",
        default="mp3",
        help="Audio format (default: mp3; options depend on the API)",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Speech speed multiplier (default: 1.0)",
    )
    parser.add_argument(
        "--language",
        help="Language code for Google/Azure, e.g. en-US (default: derived from voice)",
    )
    parser.add_argument(
        "--instructions",
        help="Voice style instructions (OpenAI gpt-4o-mini-tts only)",
    )
    parser.add_argument(
        "--combine",
        action="store_true",
        help="Also join all scenes into out-dir/combined.<ext>",
    )
    parser.add_argument(
        "--env-file",
        metavar="FILE",
        help="Path to the env file (default: .env.py or .env)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the generation plan without calling the API",
    )
    return parser


def parse_env_file(path: Path) -> dict[str, str]:
    try:
        content = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise ConfigError(f"Could not read env file {path}: {exc}") from None
    values: dict[str, str] = {}
    for line in content.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ENV_LINE_RE.match(line)
        if not match:
            continue
        key, raw = match.group(1), match.group(2)
        if raw[:1] in ("'", '"'):
            quote = raw[0]
            closing = raw.find(quote, 1)
            value = raw[1:closing] if closing != -1 else raw[1:]
        else:
            value = re.split(r"\s+#", raw, maxsplit=1)[0].strip()
        values[key] = value
    return values


def _unique_paths(paths: Iterable[Path]) -> list[Path]:
    seen: set[Path] = set()
    result: list[Path] = []
    for path in paths:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        result.append(path)
    return result


def resolve_env_file(explicit: str | None) -> Path | None:
    if explicit:
        path = Path(explicit).expanduser()
        if not path.is_file():
            raise ConfigError(f"Env file not found: {path}")
        return path
    cwd = Path.cwd()
    here = Path(__file__).resolve().parent
    candidates: list[Path] = []
    for base in (cwd, here):
        candidates.extend((base / ".env.py", base / ".env"))
    for candidate in _unique_paths(candidates):
        if candidate.is_file():
            return candidate
    return None


def load_env(args: argparse.Namespace) -> tuple[dict[str, str], Path | None]:
    env = dict(os.environ)
    path = resolve_env_file(args.env_file)
    if path is not None:
        for key, value in parse_env_file(path).items():
            env.setdefault(key, value)
    return env, path


def resolve_provider(name: str | None, env: Env) -> Provider:
    if name:
        return get_provider(name)
    for provider in get_providers():
        if not provider.missing_env(env):
            return provider
    needed = "; ".join(
        f"{provider.name}: "
        + " and ".join(" or ".join(group) for group in provider.env_vars)
        for provider in get_providers()
    )
    raise ConfigError(
        "No API key found for any provider. Set one of these in .env.py/.env "
        f"or the environment ({needed}), or pass --api with its key configured."
    )


def _scene_from_mapping(data: dict, index: int, source: str) -> Scene:
    text: str | None = None
    for key in ("text", "content", "scene", "prompt", "script"):
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            text = value.strip()
            break
    if text is None:
        raise ConfigError(f"{source}: scene {index} needs a non-empty 'text' field")

    name: str | None = None
    for key in ("name", "title", "id"):
        value = data.get(key)
        if value is not None and str(value).strip():
            name = str(value).strip()
            break

    voice = data.get("voice")
    if voice is not None:
        voice = str(voice).strip() or None
    model = data.get("model")
    if model is not None:
        model = str(model).strip() or None

    speed = data.get("speed")
    if speed is not None:
        if isinstance(speed, bool) or not isinstance(speed, (int, float)):
            raise ConfigError(f"{source}: scene {index} has invalid 'speed' (must be a number)")
        speed = float(speed)

    instructions = data.get("instructions")
    if instructions is not None:
        if not isinstance(instructions, str):
            raise ConfigError(f"{source}: scene {index} has invalid 'instructions' (must be a string)")
        instructions = instructions.strip() or None

    return Scene(
        text=text,
        name=name,
        voice=voice,
        model=model,
        speed=speed,
        instructions=instructions,
    )


def _parse_json_scenes(data: object, source: str) -> list[Scene]:
    if isinstance(data, dict) and "scenes" in data:
        items = data["scenes"]
        if not isinstance(items, list):
            raise ConfigError(f"{source}: 'scenes' must be a list")
    elif isinstance(data, list):
        items = data
    elif isinstance(data, dict):
        items = [data]
    else:
        raise ConfigError(
            f"{source}: JSON must be a list of scenes, an object with 'scenes', or a scene object"
        )
    scenes: list[Scene] = []
    for index, item in enumerate(items, 1):
        if isinstance(item, str):
            text = item.strip()
            if not text:
                raise ConfigError(f"{source}: scene {index} is empty")
            scenes.append(Scene(text=text))
        elif isinstance(item, dict):
            scenes.append(_scene_from_mapping(item, index, source))
        else:
            raise ConfigError(f"{source}: scene {index} must be a string or object")
    if not scenes:
        raise ConfigError(f"{source}: no scenes found")
    return scenes


def _parse_text_scenes(content: str, source: str) -> list[Scene]:
    scenes: list[Scene] = []
    name: str | None = None
    lines: list[str] = []
    fence: str | None = None

    def flush() -> None:
        nonlocal name, lines
        text = "\n".join(lines).strip()
        if text:
            scenes.append(Scene(text=text, name=name))
        name = None
        lines = []

    for line in content.splitlines():
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if fence is None:
                fence = marker
                continue
            if marker[0] == fence[0] and len(marker) >= len(fence) and line.strip() == marker:
                fence = None
                continue
        if fence is not None:
            lines.append(line)
            continue
        if _DELIMITER_RE.match(line):
            flush()
            continue
        heading = _HEADING_RE.match(line.strip())
        if heading:
            flush()
            name = heading.group(2).strip()
            continue
        bold = _BOLD_TITLE_RE.match(line)
        if bold:
            flush()
            title = (bold.group(1) or bold.group(2) or "").strip().rstrip(":").strip()
            name = title or None
            continue
        has_text = any(existing.strip() for existing in lines)
        if not has_text and _SCENE_LABEL_RE.match(line):
            name = line.strip().rstrip(":").strip() or None
            lines = []
            continue
        lines.append(line)
    flush()
    if not scenes:
        raise ConfigError(f"{source}: no scene text found")
    return scenes


def _parse_content(content: str, source: str, json_hint: bool | None) -> list[Scene]:
    is_json = json_hint if json_hint is not None else content.lstrip().startswith(("{", "["))
    if is_json:
        try:
            data = json.loads(content)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"{source}: invalid JSON: {exc}") from None
        return _parse_json_scenes(data, source)
    return _parse_text_scenes(content, source)


def _read_scenes(path_arg: str) -> list[Scene]:
    if path_arg == "-":
        content = sys.stdin.read()
        if not content.strip():
            raise ConfigError("stdin is empty")
        return _parse_content(content, "<stdin>", json_hint=None)
    path = Path(path_arg).expanduser()
    try:
        content = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        raise ConfigError(f"Input file not found: {path}") from None
    except OSError as exc:
        raise ConfigError(f"Could not read input file {path}: {exc}") from None
    if not content.strip():
        raise ConfigError(f"{path}: file is empty")
    is_json = path.suffix.lower() == ".json"
    return _parse_content(content, str(path), json_hint=is_json)


def collect_scenes(args: argparse.Namespace) -> list[Scene]:
    scenes: list[Scene] = []
    if args.input:
        scenes.extend(_read_scenes(args.input))
    for text in args.scene or []:
        cleaned = text.strip()
        if not cleaned:
            if not args.input:
                raise ConfigError("--scene text must not be empty")
            continue
        scenes.append(Scene(text=cleaned))
    if not args.input and not (args.scene or []) and not sys.stdin.isatty():
        content = sys.stdin.read()
        if content.strip():
            scenes.extend(_parse_content(content, "<stdin>", json_hint=None))
    if not scenes:
        raise ConfigError(
            "No scenes provided. Use --scene TEXT, --input FILE, or pipe text on stdin."
        )
    return scenes


def build_jobs(scenes: Sequence[Scene], args: argparse.Namespace, provider: Provider) -> list[Job]:
    provider.resolve_format(args.fmt)
    arg_instructions = args.instructions.strip() if args.instructions else None
    arg_language = args.language.strip() if args.language else None
    jobs: list[Job] = []
    for scene in scenes:
        voice = (scene.voice or args.voice or provider.default_voice or "").strip()
        model = (
            scene.model
            if scene.model is not None
            else (args.model if args.model is not None else provider.default_model)
        )
        if isinstance(model, str):
            model = model.strip() or None
        speed = scene.speed if scene.speed is not None else args.speed
        instructions = scene.instructions or arg_instructions
        provider.validate(
            model=model,
            voice=voice,
            fmt=args.fmt,
            speed=speed,
            instructions=instructions,
            language=arg_language,
        )
        try:
            chunks = provider.split_text(scene.text)
        except ConfigError as exc:
            label = scene.name or scene.text[:30]
            raise ConfigError(f"scene '{label}': {exc}") from None
        jobs.append(
            Job(
                scene=scene,
                voice=voice,
                model=model,
                speed=speed,
                instructions=instructions,
                language=arg_language,
                chunks=chunks,
            )
        )
    return jobs


def _slugify(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^\w\s-]", "", value, flags=re.UNICODE)
    value = re.sub(r"[\s_-]+", "_", value).strip("_")
    return value[:60].rstrip("_")


def make_output_paths(jobs: Sequence[Job], out_dir: Path, ext: str) -> list[Path]:
    used: set[str] = set()
    paths: list[Path] = []
    for index, job in enumerate(jobs, 1):
        slug = _slugify(job.scene.name or "")
        stem = f"{index:02d}_{slug}" if slug else f"{index:02d}_scene"
        candidate = stem
        suffix = 2
        while candidate.lower() in used:
            candidate = f"{stem}_{suffix}"
            suffix += 1
        used.add(candidate.lower())
        paths.append(out_dir / f"{candidate}.{ext}")
    return paths


def find_ffmpeg() -> str | None:
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _ffmpeg_concat(ffmpeg: str, inputs: Sequence[Path], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    list_path = destination.parent / f".{destination.name}.concat.txt"
    try:
        entries: list[str] = []
        for path in inputs:
            as_posix = path.resolve().as_posix().replace("'", "'\\''")
            entries.append(f"file '{as_posix}'")
        list_path.write_text("\n".join(entries) + "\n", encoding="utf-8")
        base = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_path),
        ]
        attempts = [
            base + ["-c", "copy", str(destination)],
            base + [str(destination)],
        ]
        last_error = ""
        for command in attempts:
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode == 0 and destination.is_file() and destination.stat().st_size > 0:
                return
            last_error = result.stderr.strip() or f"exit code {result.returncode}"
        raise ProviderError(f"ffmpeg could not join audio: {last_error[:500]}")
    finally:
        try:
            list_path.unlink()
        except OSError:
            pass


def join_audio_parts(parts: Sequence[bytes], destination: Path, ext: str) -> None:
    if len(parts) == 1:
        destination.write_bytes(parts[0])
        return
    if ext in RAW_FORMATS:
        destination.write_bytes(b"".join(parts))
        return
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        if ext == "mp3":
            destination.write_bytes(b"".join(parts))
            return
        raise ProviderError(
            f"ffmpeg is needed to join multiple '{ext}' parts. Install ffmpeg "
            "(or 'pip install imageio-ffmpeg'), or shorten the scene."
        )
    with tempfile.TemporaryDirectory(prefix="tts_parts_") as tmp_dir:
        part_paths: list[Path] = []
        for index, data in enumerate(parts):
            part = Path(tmp_dir) / f"part_{index:04d}.{ext}"
            part.write_bytes(data)
            part_paths.append(part)
        _ffmpeg_concat(ffmpeg, part_paths, destination)


def join_scene_files(inputs: Sequence[Path], destination: Path, ext: str) -> None:
    if len(inputs) == 1:
        shutil.copyfile(inputs[0], destination)
        return
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        raise ProviderError(
            "ffmpeg is required for --combine. Install ffmpeg or 'pip install imageio-ffmpeg'."
        )
    _ffmpeg_concat(ffmpeg, inputs, destination)


def print_plan(
    provider: Provider,
    jobs: Sequence[Job],
    paths: Sequence[Path],
    args: argparse.Namespace,
    env_path: Path | None,
    out_dir: Path,
    ext: str,
    missing: Sequence[str],
) -> None:
    print(f"API      : {provider.name} ({provider.display_name})")
    print(f"Format   : {args.fmt} -> .{ext}")
    if env_path is not None:
        print(f"Env file : {env_path}")
    if missing:
        print(f"Missing  : {', '.join(missing)} (needed for a real run)")
    for index, (job, path) in enumerate(zip(jobs, paths), 1):
        label = job.scene.name or "untitled"
        print(
            f"{index}. [scene: {label}] {len(job.scene.text)} chars, "
            f"{len(job.chunks)} request(s) | voice={job.voice} "
            f"model={job.model or '-'} speed={job.speed:g} -> {path}"
        )
    if args.combine:
        print(f"Combined : {out_dir / f'combined.{ext}'}")
    print("Dry run: no API calls were made.")


def run(args: argparse.Namespace) -> None:
    env, env_path = load_env(args)
    provider = resolve_provider(args.api, env)
    missing = provider.missing_env(env)
    if missing and not args.dry_run:
        raise ConfigError(
            f"{provider.display_name} requires {', '.join(missing)}. "
            "Add it to .env.py (or .env) or set it in your environment."
        )
    scenes = collect_scenes(args)
    jobs = build_jobs(scenes, args, provider)
    _, ext = provider.resolve_format(args.fmt)
    if args.combine and ext in RAW_FORMATS:
        raise ConfigError(
            f"--combine is not supported for raw '{ext}' audio; choose mp3, wav, or ogg"
        )
    out_dir = Path(args.out_dir).expanduser()
    paths = make_output_paths(jobs, out_dir, ext)

    if args.dry_run:
        print_plan(provider, jobs, paths, args, env_path, out_dir, ext, missing)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"API: {provider.name} ({provider.display_name}) | format={args.fmt} (.{ext})")
    written: list[Path] = []
    total = len(jobs)
    for index, (job, path) in enumerate(zip(jobs, paths), 1):
        label = job.scene.name or "untitled"
        print(f"[{index}/{total}] {label}: {len(job.scene.text)} chars ...", end=" ", flush=True)
        try:
            parts = provider.synthesize(
                job.chunks,
                voice=job.voice,
                model=job.model,
                fmt=args.fmt,
                speed=job.speed,
                instructions=job.instructions,
                language=job.language,
                env=env,
            )
        except (ConfigError, ProviderError) as exc:
            raise type(exc)(f"scene {index} ({label}): {exc}") from exc
        join_audio_parts(parts, path, ext)
        written.append(path)
        print(f"-> {path}")

    if args.combine:
        combined = out_dir / f"combined.{ext}"
        join_scene_files(written, combined, ext)
        print(f"Combined: {combined}")

    print(f"Done: {len(written)} scene file(s) in {out_dir}")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run(args)
    except (ConfigError, ProviderError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
