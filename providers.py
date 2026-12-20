"""TTS API providers used by tts.py.

Requests use only the Python standard library. ffmpeg (system install or the
imageio-ffmpeg package) is used only when audio parts must be joined.
"""

from __future__ import annotations

import base64
import json
import math
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from typing import Mapping, Sequence
from xml.sax.saxutils import escape as _xml_escape

Env = Mapping[str, str]

_RETRY_STATUSES = {429, 500, 502, 503, 504}
_MAX_ATTEMPTS = 3
_TIMEOUT = 120.0


class ConfigError(RuntimeError):
    """Invalid configuration, option, or input."""


class ProviderError(RuntimeError):
    """An API request failed."""


def _find_message(value: object, depth: int = 0) -> str | None:
    if depth > 6:
        return None
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, dict):
        for key in ("message", "detail", "error", "detail_message", "Message"):
            if key in value:
                message = _find_message(value[key], depth + 1)
                if message:
                    return message
        return None
    if isinstance(value, list):
        for item in value:
            message = _find_message(item, depth + 1)
            if message:
                return message
    return None


def _extract_http_error(exc: urllib.error.HTTPError) -> str:
    try:
        raw = exc.read().decode("utf-8", errors="replace")
    except Exception:
        return str(exc.reason) or "request failed"
    text = raw.strip()
    if text:
        message: str | None = None
        try:
            message = _find_message(json.loads(text))
        except ValueError:
            pass
        if not message:
            plain = re.sub(r"<[^>]+>", " ", text)
            message = re.sub(r"\s+", " ", plain).strip()
        if message:
            return message[:500]
    return str(exc.reason) or "request failed"


def _post(url: str, *, headers: dict[str, str], body: bytes, timeout: float = _TIMEOUT) -> bytes:
    last_error: ProviderError | None = None
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        request = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            last_error = ProviderError(f"HTTP {exc.code}: {_extract_http_error(exc)}")
            if exc.code not in _RETRY_STATUSES or attempt == _MAX_ATTEMPTS:
                raise last_error from None
            delay = 1.0 * (2 ** (attempt - 1))
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            if retry_after:
                try:
                    delay = min(max(float(retry_after), 0.0), 10.0)
                except ValueError:
                    pass
        except urllib.error.URLError as exc:
            last_error = ProviderError(f"Network error: {exc.reason}")
            if attempt == _MAX_ATTEMPTS:
                raise last_error from None
            delay = 1.0 * (2 ** (attempt - 1))
        except OSError as exc:
            last_error = ProviderError(f"Network error: {exc}")
            if attempt == _MAX_ATTEMPTS:
                raise last_error from None
            delay = 1.0 * (2 ** (attempt - 1))
        time.sleep(delay)
    raise last_error or ProviderError("request failed")


def _fits(text: str, max_chars: int, max_bytes: int | None) -> bool:
    if len(text) > max_chars:
        return False
    return max_bytes is None or len(text.encode("utf-8")) <= max_bytes


def _hard_split(piece: str, max_chars: int, max_bytes: int | None) -> list[str]:
    parts: list[str] = []
    current = ""
    for char in piece:
        candidate = current + char
        if current and not _fits(candidate, max_chars, max_bytes):
            parts.append(current)
            current = char
        else:
            current = candidate
    if current:
        parts.append(current)
    return parts


def _split_words(text: str, max_chars: int, max_bytes: int | None) -> list[str]:
    parts: list[str] = []
    current = ""
    for word in text.split():
        candidate = f"{current} {word}" if current else word
        if _fits(candidate, max_chars, max_bytes):
            current = candidate
            continue
        if current:
            parts.append(current)
            current = ""
        if _fits(word, max_chars, max_bytes):
            current = word
        else:
            pieces = _hard_split(word, max_chars, max_bytes)
            parts.extend(pieces[:-1])
            current = pieces[-1] if pieces else ""
    if current:
        parts.append(current)
    return parts


def chunk_text(text: str, max_chars: int, max_bytes: int | None = None) -> list[str]:
    raw = text.strip()
    if not raw:
        raise ConfigError("Scene text is empty")
    if _fits(raw, max_chars, max_bytes):
        return [raw]

    units: list[str] = []
    for paragraph in re.split(r"\n\s*\n", raw):
        paragraph = re.sub(r"\s+", " ", paragraph).strip()
        if not paragraph:
            continue
        if _fits(paragraph, max_chars, max_bytes):
            units.append(paragraph)
            continue
        for sentence in re.split(r"(?<=[.!?\u2026])[\"')\]]*\s+", paragraph):
            sentence = sentence.strip()
            if not sentence:
                continue
            if _fits(sentence, max_chars, max_bytes):
                units.append(sentence)
            else:
                units.extend(_split_words(sentence, max_chars, max_bytes))

    chunks: list[str] = []
    current = ""
    for unit in units:
        candidate = f"{current} {unit}" if current else unit
        if _fits(candidate, max_chars, max_bytes):
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = unit
    if current:
        chunks.append(current)
    return chunks


class Provider(ABC):
    name: str = ""
    display_name: str = ""
    env_vars: tuple[tuple[str, ...], ...] = ()
    default_voice: str = ""
    default_model: str | None = None
    formats: dict[str, tuple[str, str]] = {}
    chunk_chars: int = 4000
    chunk_bytes: int | None = None
    speed_range: tuple[float, float] = (0.25, 4.0)
    supports_model: bool = True
    supports_instructions: bool = False
    uses_language: bool = False

    def missing_env(self, env: Env) -> list[str]:
        missing: list[str] = []
        for alternatives in self.env_vars:
            if not any((env.get(key) or "").strip() for key in alternatives):
                missing.append(" or ".join(alternatives))
        return missing

    def require_env(self, env: Env, index: int) -> str:
        alternatives = self.env_vars[index]
        for key in alternatives:
            value = (env.get(key) or "").strip()
            if value:
                return value
        raise ConfigError(
            f"{self.display_name} requires {' or '.join(alternatives)} "
            "(add it to .env.py or .env)"
        )

    def resolve_format(self, fmt: str) -> tuple[str, str]:
        key = fmt.strip().lower()
        if key not in self.formats:
            raise ConfigError(
                f"{self.name} does not support format '{fmt}'. "
                f"Supported: {', '.join(self.formats)}"
            )
        return self.formats[key]

    def validate(
        self,
        *,
        model: str | None,
        voice: str,
        fmt: str,
        speed: float,
        instructions: str | None,
        language: str | None,
    ) -> None:
        if not str(voice or "").strip():
            raise ConfigError(f"{self.name}: voice must not be empty")
        self.resolve_format(fmt)
        if self.supports_model:
            if not model:
                raise ConfigError(f"{self.name}: a model is required")
        elif model:
            raise ConfigError(f"{self.name} does not support the 'model' option")
        if instructions and not self.supports_instructions:
            raise ConfigError(f"{self.name} does not support 'instructions'")
        if language and not self.uses_language:
            raise ConfigError(f"{self.name} does not support the 'language' option")
        if not isinstance(speed, (int, float)) or not math.isfinite(speed):
            raise ConfigError(f"{self.name}: speed must be a finite number")
        low, high = self.speed_range
        if not (low <= speed <= high):
            raise ConfigError(
                f"{self.name}: speed must be between {low} and {high} (got {speed})"
            )

    def split_text(self, text: str) -> list[str]:
        return chunk_text(text, self.chunk_chars, self.chunk_bytes)

    def synthesize(
        self,
        chunks: Sequence[str],
        *,
        voice: str,
        model: str | None,
        fmt: str,
        speed: float,
        instructions: str | None,
        language: str | None,
        env: Env,
    ) -> list[bytes]:
        if model is None:
            model = self.default_model
        self.validate(
            model=model,
            voice=voice,
            fmt=fmt,
            speed=speed,
            instructions=instructions,
            language=language,
        )
        return [
            self._synthesize_chunk(
                chunk,
                voice=voice,
                model=model,
                fmt=fmt,
                speed=speed,
                instructions=instructions,
                language=language,
                env=env,
            )
            for chunk in chunks
        ]

    @abstractmethod
    def _synthesize_chunk(
        self,
        text: str,
        *,
        voice: str,
        model: str | None,
        fmt: str,
        speed: float,
        instructions: str | None,
        language: str | None,
        env: Env,
    ) -> bytes:
        raise NotImplementedError


class OpenAIProvider(Provider):
    name = "openai"
    display_name = "OpenAI"
    env_vars = (("OPENAI_API_KEY",),)
    default_voice = "alloy"
    default_model = "gpt-4o-mini-tts"
    formats = {
        "mp3": ("mp3", "mp3"),
        "wav": ("wav", "wav"),
        "opus": ("opus", "opus"),
        "aac": ("aac", "aac"),
        "flac": ("flac", "flac"),
        "pcm": ("pcm", "pcm"),
    }
    chunk_chars = 4000
    supports_instructions = True
    speed_range = (0.25, 4.0)

    def validate(self, *, model, voice, fmt, speed, instructions, language) -> None:
        super().validate(
            model=model,
            voice=voice,
            fmt=fmt,
            speed=speed,
            instructions=instructions,
            language=language,
        )
        if instructions and model in {"tts-1", "tts-1-hd"}:
            raise ConfigError(
                "openai: 'instructions' requires a gpt-4o-mini-tts model "
                "(tts-1 and tts-1-hd do not support instructions)"
            )

    def _synthesize_chunk(
        self, text, *, voice, model, fmt, speed, instructions, language, env
    ) -> bytes:
        api_key = self.require_env(env, 0)
        native_format, _ = self.resolve_format(fmt)
        payload: dict[str, object] = {
            "model": model,
            "input": text,
            "voice": voice,
            "response_format": native_format,
        }
        if abs(speed - 1.0) > 1e-9:
            payload["speed"] = round(float(speed), 3)
        if instructions:
            payload["instructions"] = instructions
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        return _post(
            "https://api.openai.com/v1/audio/speech",
            headers=headers,
            body=json.dumps(payload).encode("utf-8"),
        )


class ElevenLabsProvider(Provider):
    name = "elevenlabs"
    display_name = "ElevenLabs"
    env_vars = (("ELEVENLABS_API_KEY", "XI_API_KEY"),)
    default_voice = "21m00Tcm4TlvDq8ikWAM"
    default_model = "eleven_multilingual_v2"
    formats = {
        "mp3": ("mp3_44100_128", "mp3"),
        "mp3_high": ("mp3_44100_192", "mp3"),
        "pcm": ("pcm_44100", "pcm"),
        "ulaw": ("ulaw_8000", "ulaw"),
        "alaw": ("alaw_8000", "alaw"),
        "opus": ("opus_48000_128", "opus"),
    }
    _RAW_FORMAT_RE = re.compile(r"^(?:mp3|pcm|ulaw|alaw|opus)_\d+_\d+$")
    chunk_chars = 4000
    speed_range = (0.7, 1.2)

    def resolve_format(self, fmt: str) -> tuple[str, str]:
        key = fmt.strip().lower()
        if key in self.formats:
            return self.formats[key]
        if self._RAW_FORMAT_RE.match(key):
            return key, key.split("_", 1)[0]
        supported = ", ".join(self.formats)
        raise ConfigError(
            f"elevenlabs does not support format '{fmt}'. Supported: {supported}, "
            "or an explicit output_format such as mp3_44100_192"
        )

    def _synthesize_chunk(
        self, text, *, voice, model, fmt, speed, instructions, language, env
    ) -> bytes:
        api_key = self.require_env(env, 0)
        output_format, _ = self.resolve_format(fmt)
        query = urllib.parse.urlencode({"output_format": output_format})
        encoded_voice = urllib.parse.quote(voice, safe="")
        url = f"https://api.elevenlabs.io/v1/text-to-speech/{encoded_voice}?{query}"
        payload: dict[str, object] = {"text": text, "model_id": model}
        if abs(speed - 1.0) > 1e-9:
            payload["voice_settings"] = {"speed": round(float(speed), 3)}
        headers = {
            "xi-api-key": api_key,
            "Content-Type": "application/json",
        }
        return _post(url, headers=headers, body=json.dumps(payload).encode("utf-8"))


class GoogleProvider(Provider):
    name = "google"
    display_name = "Google Cloud"
    env_vars = (("GOOGLE_API_KEY", "GCP_API_KEY", "GOOGLE_TTS_API_KEY"),)
    default_voice = "en-US-Neural2-F"
    default_model = None
    supports_model = False
    uses_language = True
    formats = {
        "mp3": ("MP3", "mp3"),
        "wav": ("LINEAR16", "wav"),
        "ogg": ("OGG_OPUS", "ogg"),
    }
    chunk_chars = 5000
    chunk_bytes = 4500
    speed_range = (0.25, 4.0)

    @staticmethod
    def _language(voice: str, language: str | None) -> str:
        if language:
            return language
        match = re.match(r"^([a-z]{2,3}-[A-Z]{2})(?:-|$)", voice)
        return match.group(1) if match else "en-US"

    def _synthesize_chunk(
        self, text, *, voice, model, fmt, speed, instructions, language, env
    ) -> bytes:
        api_key = self.require_env(env, 0)
        native_format, _ = self.resolve_format(fmt)
        query = urllib.parse.urlencode({"key": api_key})
        url = f"https://texttospeech.googleapis.com/v1/text:synthesize?{query}"
        lang = self._language(voice, language)
        payload = {
            "input": {"text": text},
            "voice": {"languageCode": lang, "name": voice},
            "audioConfig": {
                "audioEncoding": native_format,
                "speakingRate": round(float(speed), 3),
            },
        }
        headers = {"Content-Type": "application/json"}
        raw = _post(url, headers=headers, body=json.dumps(payload).encode("utf-8"))
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ProviderError("Google TTS returned an invalid JSON response") from exc
        encoded = data.get("audioContent") if isinstance(data, dict) else None
        if not encoded:
            message = _find_message(data) or "response did not include audioContent"
            raise ProviderError(f"Google TTS error: {message}")
        try:
            return base64.b64decode(encoded)
        except Exception as exc:
            raise ProviderError("Google TTS returned invalid base64 audio") from exc


class AzureProvider(Provider):
    name = "azure"
    display_name = "Azure Speech"
    env_vars = (("AZURE_SPEECH_KEY", "AZURE_TTS_KEY"), ("AZURE_SPEECH_REGION",))
    default_voice = "en-US-JennyNeural"
    default_model = None
    supports_model = False
    uses_language = True
    formats = {
        "mp3": ("audio-24khz-48kbitrate-mono-mp3", "mp3"),
        "wav": ("riff-24khz-16bit-mono-pcm", "wav"),
        "ogg": ("ogg-24khz-16bit-mono-opus", "ogg"),
    }
    chunk_chars = 4000
    speed_range = (0.25, 4.0)

    @staticmethod
    def _language(voice: str, language: str | None) -> str:
        if language:
            if not re.match(r"^[A-Za-z]{2,3}(?:-[A-Za-z0-9]+)*$", language):
                raise ConfigError(f"invalid language code '{language}'")
            return language
        match = re.match(r"^([a-z]{2,3}-[A-Z]{2})(?:-|$)", voice)
        return match.group(1) if match else "en-US"

    def _synthesize_chunk(
        self, text, *, voice, model, fmt, speed, instructions, language, env
    ) -> bytes:
        api_key = self.require_env(env, 0)
        region = self.require_env(env, 1)
        if not re.match(r"^[A-Za-z0-9-]+$", region):
            raise ConfigError(f"invalid Azure region '{region}'")
        native_format, _ = self.resolve_format(fmt)
        lang = self._language(voice, language)
        escaped_voice = _xml_escape(voice, {'"': "&quot;", "'": "&apos;"})
        spoken = _xml_escape(text)
        if abs(speed - 1.0) > 1e-9:
            rate_percent = round((float(speed) - 1.0) * 100)
            rate = f"{rate_percent:+d}%"
            spoken = f"<prosody rate='{rate}'>{spoken}</prosody>"
        ssml = (
            f"<speak version='1.0' xml:lang='{lang}'>"
            f"<voice xml:lang='{lang}' name='{escaped_voice}'>{spoken}</voice>"
            "</speak>"
        )
        url = f"https://{region.lower()}.tts.speech.microsoft.com/cognitiveservices/v1"
        headers = {
            "Ocp-Apim-Subscription-Key": api_key,
            "Content-Type": "application/ssml+xml",
            "X-Microsoft-OutputFormat": native_format,
            "User-Agent": "ttsmaker",
        }
        return _post(url, headers=headers, body=ssml.encode("utf-8"))


_PROVIDER_CLASSES = (OpenAIProvider, ElevenLabsProvider, GoogleProvider, AzureProvider)
_ALIASES = {
    "openai": "openai",
    "elevenlabs": "elevenlabs",
    "11labs": "elevenlabs",
    "google": "google",
    "googlecloud": "google",
    "googlecloudtts": "google",
    "gcp": "google",
    "azure": "azure",
    "azurespeech": "azure",
    "microsoft": "azure",
    "microsoftazure": "azure",
}


def get_providers() -> list[Provider]:
    return [cls() for cls in _PROVIDER_CLASSES]


def get_provider(name: str) -> Provider:
    normalized = re.sub(r"[\s_.-]+", "", name.strip().lower())
    canonical = _ALIASES.get(normalized)
    if not canonical:
        raise ConfigError(
            f"Unknown API '{name}'. Choose one of: openai, elevenlabs, google, azure"
        )
    for provider in get_providers():
        if provider.name == canonical:
            return provider
    raise ConfigError(f"Unknown API '{name}'")
