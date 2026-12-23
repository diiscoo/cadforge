"""Ограничения процесса: урезанные builtins, audit hook и песочница macOS."""

from __future__ import annotations

import builtins
import os
import shutil
import sys
from pathlib import Path

from cadforge.executor.policy import ALLOWED_MODULES

_SAFE_BUILTINS = """
abs all any bool dict divmod enumerate filter float frozenset int isinstance issubclass iter len
list map max min next pow print range repr reversed round set slice sorted str sum tuple zip
property staticmethod classmethod super object callable hash format chr ord complex
True False None NotImplemented Ellipsis __build_class__
BaseException Exception ArithmeticError AssertionError AttributeError IndexError KeyError
LookupError NameError NotImplementedError OverflowError RuntimeError StopIteration TypeError
ValueError ZeroDivisionError
""".split()  # noqa: SIM905

# События аудита, которые не нужны CAD-коду. "os." покрывает удаление и переименование
# файлов, запуск процессов и kill.
_BLOCKED_EVENTS = (
    *("socket.", "subprocess.", "os.", "shutil.", "ctypes.", "pty.", "signal.", "mmap."),
    *("urllib.", "http.", "ftplib.", "smtplib.", "webbrowser.", "tempfile.", "syslog."),
    *("sys.addaudithook", "sys.settrace", "sys.setprofile", "fcntl.", "resource."),
)
# Нужны механизму импорта для ленивых импортов внутри библиотек.
_ALLOWED_EVENTS = frozenset({"os.listdir", "os.scandir"})


class SandboxViolation(PermissionError):
    """Код попытался сделать запрещённое."""


def safe_builtins() -> dict:
    """Builtins для кода модели: без open, eval, exec, getattr, type и подобных."""
    allowed = {name: getattr(builtins, name) for name in _SAFE_BUILTINS}

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level or name not in ALLOWED_MODULES:
            raise SandboxViolation(f"импорт '{name}' запрещён")
        return sys.modules[name]

    allowed["__import__"] = guarded_import
    return allowed


def install_audit_hook(job_dir: Path, read_roots: list[Path]) -> tuple[list[str], dict]:
    """Включает перехват опасных операций Python. Снять hook нельзя, только выключить флаг.

    Возвращает список нарушений и переключатель. Нарушение остаётся в списке, даже если
    код модели поймал исключение.
    """
    violations: list[str] = []
    switch = {"on": True}
    job_root = str(job_dir) + os.sep
    readable = (job_root, *(str(root) + os.sep for root in read_roots))
    write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND

    def deny(message: str) -> None:
        violations.append(message)
        raise SandboxViolation(message)

    def hook(event: str, args: tuple) -> None:
        if not switch["on"]:
            return
        if event == "open":
            path, _, flags = args
            if isinstance(path, int):
                return
            real = os.path.realpath(os.fsdecode(path))
            writing = bool((flags or 0) & write_flags)
            if not real.startswith(job_root if writing else readable):
                deny(f"доступ к файлу '{os.path.basename(real)}' запрещён")
        elif event.startswith(_BLOCKED_EVENTS) and event not in _ALLOWED_EVENTS:
            deny(f"операция '{event}' запрещена")

    sys.addaudithook(hook)
    return violations, switch


# Действует и на C++-код CAD-ядра, который audit hook не видит.
_MACOS_PROFILE = """
(version 1)
(allow default)
(deny network*)
(deny process-exec*)
(allow process-exec (literal (param "PYTHON")))
(deny file-write*)
(allow file-write* (subpath (param "WORK")) (literal "/dev/null"))
(deny file-read-data (subpath (param "HOME")))
(allow file-read-data
  (subpath (param "WORK")) (subpath (param "VENV"))
  (subpath (param "PYBASE")) (subpath (param "SRC")))
"""


def source_root() -> Path:
    return Path(__file__).resolve().parents[2]


def os_sandbox_available() -> bool:
    return sys.platform == "darwin" and shutil.which("sandbox-exec") is not None


def wrap_command(command: list[str], work_dir: Path) -> list[str]:
    """Оборачивает команду в песочницу ОС, если она есть (сейчас только macOS)."""
    if not os_sandbox_available():
        return command
    params = {
        "WORK": work_dir.resolve(),
        "HOME": Path.home().resolve(),
        "VENV": Path(sys.prefix).resolve(),
        "PYBASE": Path(sys.base_prefix).resolve(),
        "SRC": source_root(),
        "PYTHON": Path(sys.executable).resolve(),
    }
    flags = [part for key, value in params.items() for part in ("-D", f"{key}={value}")]
    return ["sandbox-exec", *flags, "-p", _MACOS_PROFILE, *command]
