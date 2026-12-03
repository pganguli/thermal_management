"""Edge worker process: reconstructs holograms one after another."""

import os
import sys
import traceback
from typing import TYPE_CHECKING, Any, Iterable, Optional, Sequence, Tuple

from .dprc import ModelArgs, edge_reconstruct, load_dprc, save_png
from .jetson import CLOCK

if TYPE_CHECKING:
    from multiprocessing.queues import Queue
    from multiprocessing.synchronize import Event

    Message = Tuple[Any, ...]


def edge_worker(
    worker_id: int,
    allowed_cores: Iterable[int],
    job_ids: Iterable[int],
    bitstreams: Sequence[Any],
    model_args: ModelArgs,
    use_affinity: bool,
    ready_q: "Queue[Message]",
    go_event: "Event",
    result_q: "Queue[Message]",
    recon_dir: Optional[str],
) -> None:
    """Load the model, warm up, report ready, wait for ``go_event``, then run ``job_ids``.

    Messages on ``ready_q``:
        ``("ready", worker_id, pid)`` or ``("error", worker_id, traceback)``.
    Messages on ``result_q``:
        ``("job", worker_id, job_id, image_index, t_start, t_end, cores_now)``.
    """
    try:
        if use_affinity:
            os.sched_setaffinity(0, set(allowed_cores))
        import torch

        torch.set_num_threads(1)
        net, propagator, _ = load_dprc(*model_args)
        edge_reconstruct(net, propagator, bitstreams[0])  # warm-up, not timed
        ready_q.put(("ready", worker_id, os.getpid()))
        go_event.wait()

        first = None
        for job_id in job_ids:
            image_index = job_id % len(bitstreams)
            t_start = CLOCK()
            phase, recon = edge_reconstruct(net, propagator, bitstreams[image_index])
            t_end = CLOCK()
            cores_now = len(os.sched_getaffinity(0)) if use_affinity else -1
            result_q.put(("job", worker_id, job_id, image_index, t_start, t_end, cores_now))
            if first is None:
                first = (job_id, phase, recon)

        if recon_dir and first is not None:
            job_id, phase, recon = first
            prefix = os.path.join(recon_dir, f"worker{worker_id}_job{job_id:03d}")
            save_png(phase, prefix + "_phase.png")
            save_png(recon, prefix + "_recon.png")
    except Exception:
        ready_q.put(("error", worker_id, traceback.format_exc()))
        raise
    exit_without_finalizing(ready_q, result_q)


def exit_without_finalizing(*queues: "Queue[Message]") -> None:
    """Flush ``queues`` and end the process, skipping interpreter shutdown.

    With torch 1.7.1 on Python 3.9 (Debian bullseye, as on the Odroid XU4), a process
    that has built DPRC's entropy-coding tables segfaults while the interpreter shuts
    down, after its work is done. The parent would count that as a failed worker.
    Each queue's feeder thread is joined first so no queued result is lost.
    """
    for queue in queues:
        queue.close()
        queue.join_thread()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
