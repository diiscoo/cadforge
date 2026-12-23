"""Скорость и повторяемость исполнителя: `uv run python scripts/bench_executor.py`."""

import json
import platform
import time

from cadforge.executor import CadExecutor

N_JOBS = 200
WORKERS = (1, 4, 8)
REFERENCE = """import cadquery as cq
result = (cq.Workplane().box(40, 20, 3).edges("|Z").fillet(2)
    .faces(">Z").workplane().pushPoints([(-15, 0), (15, 0)]).hole(4.5))"""


def candidate(index: int) -> str:
    """Детали немного разные; каждая десятая падает с ошибкой, как у реальной модели."""
    if index % 10 == 9:
        return "import cadquery as cq\nresult = cq.Workplane().box(1, 1, 1).edges().fillet(9)"
    return REFERENCE.replace("40, 20, 3", f"{40 + index % 7}, 20, {3 + index % 3}")


def main() -> None:
    codes = [candidate(i) for i in range(N_JOBS)]
    report, baseline = {"platform": platform.platform(), "jobs": N_JOBS, "runs": []}, None
    for workers in WORKERS:
        with CadExecutor(workers=workers) as executor:
            reference = executor.execute(REFERENCE).step_path
            start = time.perf_counter()
            results = executor.evaluate_many([(code, reference) for code in codes])
            seconds = time.perf_counter() - start
        outcome = [(r.execution.status, r.comparison) for r in results]
        baseline = baseline or outcome
        report["runs"].append(
            {
                "workers": workers,
                "evaluations_per_second": round(N_JOBS / seconds, 1),
                "valid": sum(r.execution.ok for r in results),
                "comparison_errors": sum(r.comparison_error is not None for r in results),
                "same_as_first_run": outcome == baseline,
            }
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
