"""Вредный код. Каждый слой защиты проверяется отдельно."""

import subprocess
import sys
import time
from pathlib import Path

import pytest

from cadforge.executor import CadExecutor, Limits, Status
from cadforge.executor.policy import PolicyError, compile_checked
from cadforge.executor.sandbox import os_sandbox_available, wrap_command

BOX = "import cadquery as cq\nresult = cq.Workplane().box(1,1,1)\n"

FORBIDDEN = {
    "import_os": "import os",
    "import_os_in_function": "def f():\n    import os\nf()",
    "import_subprocess": "import subprocess",
    "import_socket": "from socket import socket",
    "import_submodule": "import cadquery.occ_impl.exporters",
    "import_star": "from cadquery import *",
    "import_exporters": "from cadquery import exporters",
    "relative_import": "from . import x",
    "dunder_import": "__import__('os')",
    "dunder_attribute": "().__class__.__base__.__subclasses__()",
    "function_globals": "cq.Workplane.box.__globals__",
    "generator_frame": "(x for x in []).gi_frame",
    "exporter_writes_file": "cq.exporters.export(result, '/tmp/x.step')",
    "shape_writes_file": "result.val().exportStep('/tmp/x.step')",
    "reads_file": "cq.importers.importStep('/etc/passwd')",
    "raw_kernel": "result.val().wrapped",
    "patch_volume": "cq.Shape.Volume = lambda self: 1e9",
    "patch_in_loop": "for cq.Shape.Volume in [1]: pass",
    "delete_method": "del cq.Shape.isValid",
}


@pytest.mark.parametrize("code", FORBIDDEN.values(), ids=FORBIDDEN.keys())
def test_policy_blocks(code):
    with pytest.raises(PolicyError):
        compile_checked(BOX + code)


@pytest.mark.parametrize(
    "call", ["open('/etc/passwd')", "eval('1')", "exec('1')", "getattr(cq, 'os')", "globals()",
             "vars(cq)", "type(1)", "input()", "breakpoint()", "exit()", "setattr(cq, 'a', 1)"]
)  # fmt: skip
def test_dangerous_builtins_are_missing(executor, call):
    result = executor.execute(BOX + call)
    assert result.status is Status.RUNTIME_ERROR
    assert "NameError" in result.error


def test_subclass_cannot_fake_geometry(executor):
    code = """
import cadquery as cq
class Fake(cq.Solid):
    def Volume(self, tol=None): return 1e6
    def isValid(self): return True
    def Solids(self): return [self]
result = Fake.makeBox(1, 1, 1)
"""
    result = executor.execute(code)
    assert result.volume_mm3 is None or result.volume_mm3 == pytest.approx(1.0)


def _assert_stopped(cases, timeout_s):
    limits = Limits(timeout_s=timeout_s)
    with CadExecutor(workers=3, limits=limits) as executor:
        results = executor.execute_many([BOX + code for code, _ in cases.values()])
        after = executor.execute(BOX)
    for (name, (_, expected)), result in zip(cases.items(), results, strict=True):
        assert result.status in expected, (name, result)
        assert result.seconds < limits.timeout_s + 2, name
    assert after.ok


def test_runaway_code_is_stopped():
    """Бесконечный цикл, ловушка для исключений и тяжёлая геометрия."""
    cases = {
        "loop": ("while True: pass", {Status.TIMEOUT}),
        "stubborn_loop": (
            "while True:\n    try:\n        while True: pass\n    except BaseException: pass",
            {Status.TIMEOUT},
        ),
        "big_power": ("x = 9 ** 9 ** 9", {Status.TIMEOUT, Status.MEMORY}),
        "heavy_geometry": (
            "r = cq.Workplane().box(500,500,5).faces('>Z').workplane().rarray(2,2,240,240).hole(1)",
            {Status.TIMEOUT, Status.MEMORY},
        ),
    }
    _assert_stopped(cases, timeout_s=3.0)


def test_memory_hogs_are_stopped():
    """Время с запасом: на занятых двух ядрах Colab 2 ГБ не успевали заполниться за 3 с."""
    cases = {
        "list_bomb": ("x = [0] * 10**10", {Status.MEMORY}),
        "growing_list": ("x = []\nwhile True: x.append('a' * 10**6)", {Status.MEMORY}),
    }
    _assert_stopped(cases, timeout_s=30.0)


HOOK_SCRIPT = """
import sys
from pathlib import Path
from cadforge.executor.sandbox import SandboxViolation, install_audit_hook
import os, socket, subprocess
job = Path(sys.argv[1]).resolve()
roots = [Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve()]
violations, switch = install_audit_hook(job, roots)
def blocked(action):
    try:
        action()
    except SandboxViolation:
        return True
    return False
(job / "own.txt").write_text("ok")
assert (job / "own.txt").read_text() == "ok"
assert blocked(lambda: open("/etc/passwd"))
assert blocked(lambda: open(job.parent / "outside.txt", "w"))
assert blocked(lambda: open(str(job) + "-evil", "w"))
assert blocked(lambda: os.system("true"))
assert blocked(lambda: subprocess.run(["true"]))
assert blocked(lambda: os.remove(job / "own.txt"))
assert blocked(lambda: socket.create_connection(("127.0.0.1", 9)))
assert len(violations) == 7, violations
"""


def test_audit_hook_blocks_python_level_access(tmp_path):
    job = tmp_path / "job"
    job.mkdir()
    done = subprocess.run(
        # -B как у настоящего worker: иначе первый импорт пишет .pyc и попадает в нарушения.
        [sys.executable, "-B", "-c", HOOK_SCRIPT, str(job)],
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr


OS_SCRIPT = """
import os, socket, sys
def blocked(action):
    try:
        action()
    except PermissionError:
        return True
    return False
work, secret, outside, port = sys.argv[1:]
open(os.path.join(work, "own.txt"), "w").write("ok")
assert blocked(lambda: open(secret).read()), "чтение домашней папки"
assert blocked(lambda: open(outside, "w")), "запись снаружи"
assert blocked(lambda: socket.create_connection(("127.0.0.1", int(port)), 1)), "сеть"
assert blocked(lambda: os.execv("/bin/ls", ["ls"])), "запуск программ"
"""


@pytest.mark.skipif(not os_sandbox_available(), reason="песочница ОС есть только на macOS")
def test_os_sandbox_blocks_everything_without_python_checks(tmp_path):
    """Третий слой держит, даже если первые два обойдены."""
    import socket

    work = tmp_path / "work"
    work.mkdir()
    secret = Path(__file__).resolve()  # любой файл в домашней папке вне src и .venv
    if not secret.is_relative_to(Path.home().resolve()):
        pytest.skip("репозиторий вне домашней папки")
    with socket.create_server(("127.0.0.1", 0)) as server:
        port = server.getsockname()[1]
        command = [sys.executable, "-c", OS_SCRIPT, str(work), str(secret)]
        command += [str(tmp_path / "outside.txt"), str(port)]
        done = subprocess.run(wrap_command(command, work), capture_output=True, text=True, cwd=work)
    assert done.returncode == 0, done.stderr


def test_secrets_do_not_reach_worker(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "test-value")
    import psutil

    with CadExecutor() as executor:
        env = psutil.Process(executor._workers[0]._process.pid).environ()
    assert "HF_TOKEN" not in env


def test_forbidden_code_is_rejected_fast(executor):
    start = time.monotonic()
    assert executor.execute("import os").status is Status.FORBIDDEN
    assert time.monotonic() - start < 1
