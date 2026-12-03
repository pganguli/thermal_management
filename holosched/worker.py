"""Edge worker process: reconstructs holograms one after another."""
import os
import traceback

from .dprc import edge_reconstruct, load_dprc, save_png
from .jetson import CLOCK


def edge_worker(worker_id, allowed_cores, job_ids, bitstreams, model_args, use_affinity,
                ready_q, go_event, result_q, recon_dir):
    """Load the model, warm up, report ready, wait for ``go_event``, then run ``job_ids``.

    Messages on ``ready_q``: ``("ready", worker_id, pid)`` or ``("error", worker_id, traceback)``.
    Messages on ``result_q``: ``("job", worker_id, job_id, image_index, t_start, t_end, cores_now)``.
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
            save_png(phase, os.path.join(recon_dir, "worker%d_job%03d_phase.png" % (worker_id, job_id)))
            save_png(recon, os.path.join(recon_dir, "worker%d_job%03d_recon.png" % (worker_id, job_id)))
    except Exception:
        ready_q.put(("error", worker_id, traceback.format_exc()))
        raise
