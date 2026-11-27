"""Config disk persistence, caching, quarantine, generation_overrides, and secret storage."""

import json
import os
from pathlib import Path


def _cfg():
    import argent.config as cfg
    return cfg


def quarantine_config(reason: str) -> Path | None:
    """Move an unreadable config aside and return the backup path."""
    import sys
    from datetime import datetime

    cfg = _cfg()
    config_file = cfg.CONFIG_FILE
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = config_file.with_name(f"{config_file.name}.broken-{stamp}")
    try:
        config_file.replace(backup)
    except OSError as e:
        print(
            f"[Argent] Конфиг нечитаем ({reason}), и отложить его не удалось: {e}",
            file=sys.stderr,
        )
        return None
    print(
        f"[Argent] Конфиг нечитаем ({reason}). Он сохранён как {backup.name}; "
        "Argent продолжает на настройках по умолчанию.",
        file=sys.stderr,
    )
    return backup


def _file_signature():
    """Identity of the config file as (mtime_ns, size, inode), or None."""
    config_file = _cfg().CONFIG_FILE
    try:
        st = config_file.stat()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size, st.st_ino)


def load_config() -> dict:
    """Load configuration from disk with caching and file-identity verification."""
    cfg = _cfg()
    config_file = cfg.CONFIG_FILE
    mtime = cfg._file_signature()

    if cfg._CONFIG_CACHE is not None and mtime == cfg._CONFIG_MTIME:
        return cfg._CONFIG_CACHE

    if config_file.exists():
        try:
            with open(config_file, encoding="utf-8") as f:
                loaded = json.load(f)
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            cfg.quarantine_config(str(e))
        except FileNotFoundError:
            pass
        else:
            if isinstance(loaded, dict):
                cfg._CONFIG_CACHE = loaded
                cfg._CONFIG_MTIME = mtime
                return cfg._CONFIG_CACHE
            cfg.quarantine_config(f"ожидался объект, получен {type(loaded).__name__}")

    cfg._CONFIG_CACHE = {"model": cfg.DEFAULT_MODEL}
    cfg._CONFIG_MTIME = mtime if config_file.exists() else None
    return cfg._CONFIG_CACHE


def save_config(config: dict):
    """Save configuration atomically to disk and update cache."""
    cfg = _cfg()
    config_file = cfg.CONFIG_FILE
    cfg._CONFIG_CACHE = config
    from argent.atomic_io import atomic_write_text

    try:
        atomic_write_text(config_file, json.dumps(config, indent=4))
    except OSError as e:
        try:
            from argent.logger import get_logger
            get_logger("config").error("config not saved to %s: %s", config_file, e)
        except Exception:
            pass
        if not cfg._CONFIG_SAVE_WARNED:
            cfg._CONFIG_SAVE_WARNED = True
            try:
                from argent.ui import print_system
                print_system(
                    "[yellow]Настройки не сохраняются на диск: нет прав на "
                    f"{config_file} ({e}). Изменение действует до перезапуска.[/yellow]"
                )
            except Exception:
                pass
        return

    try:
        os.chmod(config_file, 0o600)
    except OSError:
        pass
    cfg._CONFIG_MTIME = cfg._file_signature()


GENERATION_KEYS = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repeat_penalty",
    "reasoning_effort",
    "thinking_budget",
)


def _get(key: str, default=None):
    cfg = _cfg()
    if cfg._GENERATION_STACK and key in cfg.GENERATION_KEYS:
        import argent.run_scope as run_scope
        for owner, layer in reversed(list(cfg._GENERATION_STACK)):
            if key in layer and run_scope.visible(owner):
                return layer[key]
    config = cfg.load_config()
    return (config if isinstance(config, dict) else {}).get(key, default)


class generation_overrides:
    """Scoped override for generation parameters within a `with` block."""

    def __init__(self, values):
        cfg = _cfg()
        self._layer = {
            k: v for k, v in (values or {}).items()
            if k in cfg.GENERATION_KEYS and v is not None
        }
        self._entry = None

    def __enter__(self):
        if self._layer:
            import argent.run_scope as run_scope
            self._entry = (run_scope.current(), self._layer)
            _cfg()._GENERATION_STACK.append(self._entry)
        return self

    def __exit__(self, *exc):
        entry, self._entry = self._entry, None
        if entry is not None:
            stack = _cfg()._GENERATION_STACK
            for i in range(len(stack) - 1, -1, -1):
                if stack[i] is entry:
                    del stack[i]
                    break
        return False


def _set(key: str, value):
    cfg = _cfg()
    config = cfg.load_config()
    config[key] = value
    cfg.save_config(config)


def _unset(key: str):
    """Remove a key from the config file."""
    cfg = _cfg()
    config = cfg.load_config()
    if key in config:
        config.pop(key, None)
        cfg.save_config(config)


def _secret_store():
    from src.agent import secret_store
    return secret_store


def _store_api_key(key: str, value):
    """Save an API key in the OS credential store, falling back to config."""
    cfg = _cfg()
    value = (value or "").strip()
    store = cfg._secret_store()
    if not value:
        store.delete_secret(key)
        cfg._unset(key)
        return
    if store.set_secret(key, value):
        cfg._unset(key)
    else:
        cfg._set(key, value)


def _api_key(stored_key: str, *env_names: str):
    """Retrieve API key from vault first, legacy config entry second, then env."""
    cfg = _cfg()
    store = cfg._secret_store()
    value = store.get_secret(stored_key)
    if value:
        return value
    legacy = cfg._get(stored_key)
    if legacy:
        if store.set_secret(stored_key, legacy):
            cfg._unset(stored_key)
        return legacy
    for name in env_names:
        from_env = os.environ.get(name)
        if from_env and from_env.strip():
            return from_env.strip()
    return legacy
