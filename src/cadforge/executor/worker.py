"""Рабочий процесс исполнителя: `python -m cadforge.executor.worker`.

Один раз импортирует CadQuery (около 2 с), затем на каждое задание делает fork.
Каждая деталь получает чистый процесс за миллисекунды, а зависание, утечка памяти или
падение CAD-ядра убивают только этот процесс.

Протокол: одна строка JSON на входе — одна строка JSON на выходе.
"""

from __future__ import annotations

import contextlib
import json
import os
import resource
import signal
import sys
import time
import traceback
from pathlib import Path

import cadquery as cq
import numpy as np
import psutil
import trimesh

from cadforge.executor.policy import PolicyError, compile_checked
from cadforge.executor.sandbox import (
    SandboxViolation,
    install_audit_hook,
    safe_builtins,
    source_root,
)
from cadforge.executor.types import Limits, Status
from cadforge.metrics import geometry

_POLL_S = 0.005
_MAX_ERROR_CHARS = 500
_MAX_FILE_BYTES = 200 * 2**20


def _error(status: Status, message: str) -> dict:
    return {"status": status, "error": message[:_MAX_ERROR_CHARS]}


def _describe(exc: BaseException) -> str:
    """Тип, текст и строка кода модели, в которой возникла ошибка."""
    lines = [f.lineno for f in traceback.extract_tb(exc.__traceback__) if f.filename == "<cad>"]
    where = f"строка {lines[-1]}: " if lines else ""
    return f"{where}{type(exc).__name__}: {exc}"


def _solids(result: object) -> list[cq.Solid] | None:
    """Все твёрдые тела результата. None, если это вообще не CAD-объект."""
    if isinstance(result, cq.Assembly):
        shapes = [result.toCompound()]
    elif isinstance(result, cq.Workplane):
        shapes = [v for v in result.vals() if isinstance(v, cq.Shape)]
    elif isinstance(result, cq.Shape):
        shapes = [result]
    else:
        return None
    # Shape.cast возвращает чистые классы CadQuery: иначе код модели мог бы вернуть
    # наследника cq.Solid с подменёнными Volume или isValid.
    return [solid for shape in shapes for solid in cq.Shape.cast(shape.wrapped).Solids()]


def _execute(job: dict, job_dir: Path, limits: Limits) -> dict:
    try:
        bytecode = compile_checked(job["code"])
    except SyntaxError as exc:
        return _error(Status.SYNTAX_ERROR, f"строка {exc.lineno}: {exc.msg}")
    except PolicyError as exc:
        return _error(Status.FORBIDDEN, str(exc))

    read_roots = [Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve(), source_root()]
    violations, hook = install_audit_hook(job_dir, read_roots)
    namespace = {
        "__builtins__": safe_builtins(),
        "__name__": "__main__",
        "show_object": lambda *args, **kwargs: None,  # привычка из CQ-editor
    }
    try:
        exec(bytecode, namespace)
    except MemoryError:
        return _error(Status.MEMORY, "MemoryError")
    except SandboxViolation as exc:
        return _error(Status.FORBIDDEN, str(exc))
    except BaseException as exc:
        if violations:
            return _error(Status.FORBIDDEN, violations[0])
        return _error(Status.RUNTIME_ERROR, _describe(exc))

    if "result" not in namespace:
        return _error(Status.NO_RESULT, "нет переменной result")
    solids = _solids(namespace["result"])
    if violations:
        return _error(Status.FORBIDDEN, violations[0])
    hook["on"] = False  # дальше только наш код
    if solids is None:
        kind = type(namespace["result"]).__name__
        return _error(Status.NO_RESULT, f"result имеет тип {kind}, а не CAD-объект")
    if not solids:
        return _error(Status.EMPTY, "в result нет твёрдого тела")
    return _check_and_export(solids, job_dir, limits)


def _check_and_export(solids: list[cq.Solid], job_dir: Path, limits: Limits) -> dict:
    n_input = len(solids)
    # Пересекающиеся тела объединяем, иначе общий объём посчитается дважды.
    shape = solids[0] if n_input == 1 else solids[0].fuse(*solids[1:])
    volume = shape.Volume()
    if not volume > limits.min_volume_mm3:
        return _error(Status.EMPTY, f"объём {volume:.3g} мм³")
    if not shape.isValid():
        return _error(Status.INVALID, "ядро считает геометрию невалидной")

    # До экспорта: сетка STL искажает габариты.
    box = shape.BoundingBox()
    bbox = (box.xlen, box.ylen, box.zlen)
    if max(bbox) > limits.max_dimension_mm:
        return _error(Status.INVALID, f"габарит {max(bbox):.4g} мм больше допустимого")

    step, stl = job_dir / "part.step", job_dir / "part.stl"
    cq.exporters.export(cq.Workplane(shape), str(step))
    tolerance = geometry.mesh_tolerance(bbox)
    cq.exporters.export(
        cq.Workplane(shape), str(stl), tolerance=tolerance, angularTolerance=geometry.ANGULAR_TOL
    )
    if not geometry.clean_mesh(trimesh.load_mesh(stl)).is_watertight:
        return _error(Status.INVALID, "сетка не замкнута")
    return {
        "status": Status.OK,
        "volume_mm3": volume,
        "bbox_mm": bbox,
        "n_solids": len(shape.Solids()),
    }


def _compare(job: dict, job_dir: Path, limits: Limits) -> dict:
    result = geometry.compare_steps(
        job_dir / "candidate.step", job_dir / "reference.step", **job["options"]
    )
    return {"status": Status.OK, "comparison": result}


_JOBS = {"execute": _execute, "compare": _compare}


def _child(job: dict, limits: Limits, write_fd: int) -> None:
    """Тело дочернего процесса. Никогда не возвращается."""
    try:
        cpu = int(limits.timeout_s) + 5
        # OCC может считать в несколько потоков, поэтому лимит CPU только страховочный.
        resource.setrlimit(resource.RLIMIT_CPU, (cpu * 16, cpu * 16))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        # Мгновенно останавливает одно огромное выделение памяти. Постепенный рост
        # на macOS так не ловится, поэтому есть ещё опрос в _kill_reason.
        address_space = psutil.Process().memory_info().vms + limits.memory_mb * 2**20
        resource.setrlimit(resource.RLIMIT_AS, (address_space, address_space))
        resource.setrlimit(resource.RLIMIT_FSIZE, (_MAX_FILE_BYTES, _MAX_FILE_BYTES))
        np.random.seed(0)
        job_dir = Path(job["dir"])
        os.chdir(job_dir)
        response = _JOBS[job["kind"]](job, job_dir, limits)
    except BaseException as exc:
        # Сюда попадают ошибки ядра в наших проверках, а не в коде модели.
        status = Status.INVALID if job["kind"] == "execute" else Status.INTERNAL_ERROR
        response = _error(status, _describe(exc))
    with contextlib.suppress(BaseException):
        os.write(write_fd, json.dumps(response).encode())
    os._exit(0)


def _memory_error(limits: Limits) -> dict:
    return _error(Status.MEMORY, f"больше {limits.memory_mb} МБ")


def _kill_reason(process: psutil.Process, start: float, limits: Limits) -> dict | None:
    # NoSuchProcess: процесс успел завершиться между waitpid и опросом.
    with contextlib.suppress(psutil.NoSuchProcess):
        if process.memory_info().rss > limits.memory_mb * 2**20:
            return _memory_error(limits)
    if time.monotonic() - start > limits.timeout_s:
        return _error(Status.TIMEOUT, f"дольше {limits.timeout_s:g} с")
    return None


def _supervise(job: dict, limits: Limits) -> dict:
    """Запускает задание в fork и следит за временем и памятью."""
    read_fd, write_fd = os.pipe()
    start = time.monotonic()
    pid = os.fork()
    if pid == 0:
        os.close(read_fd)
        _child(job, limits, write_fd)
    os.close(write_fd)
    process = psutil.Process(pid)
    killed = None
    try:
        while True:
            done, wait_status, usage = os.wait4(pid, os.WNOHANG)
            if done:
                break
            if killed := _kill_reason(process, start, limits):
                os.kill(pid, signal.SIGKILL)
                _, wait_status, usage = os.wait4(pid, 0)
                break
            time.sleep(_POLL_S)
        # Ответ короче буфера канала, поэтому читать после завершения безопасно.
        payload = os.read(read_fd, 65536)
    finally:
        os.close(read_fd)
    # ru_maxrss: байты на macOS, килобайты на Linux.
    peak = usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    if killed:
        # Под нагрузкой опрос может запоздать, тогда причину уточняет пик памяти.
        response = _memory_error(limits) if peak > limits.memory_mb * 2**20 else killed
    elif payload:
        response = json.loads(payload)
    elif os.WIFSIGNALED(wait_status):
        name = signal.Signals(os.WTERMSIG(wait_status)).name
        response = _error(Status.CRASH, f"процесс упал: {name}")
    else:
        response = _error(Status.CRASH, "процесс завершился без ответа")
    return response | {"seconds": time.monotonic() - start}


def main() -> None:
    # Ответы идут в копию stdout, а сам stdout закрыт: CAD-ядро пишет туда свои сообщения.
    protocol_fd = os.dup(1)
    os.set_inheritable(protocol_fd, False)
    null = os.open(os.devnull, os.O_RDWR)
    os.dup2(null, 1)
    os.dup2(null, 2)
    with os.fdopen(protocol_fd, "w", encoding="utf-8") as out:
        print(json.dumps({"ready": True}), file=out, flush=True)
        for line in sys.stdin:
            request = json.loads(line)
            limits = Limits(**request["limits"])
            print(json.dumps(_supervise(request, limits)), file=out, flush=True)


if __name__ == "__main__":
    main()
