import multiprocessing as mp

from holosched.worker import exit_without_finalizing

N_MESSAGES = 2000


def _producer(ready_q, result_q):
    ready_q.put(("ready", 0, 0))
    for i in range(N_MESSAGES):
        result_q.put(("job", 0, i))
    exit_without_finalizing(ready_q, result_q)
    raise AssertionError("exit_without_finalizing returned")  # pragma: no cover


def test_exit_without_finalizing_flushes_queues_and_exits_zero():
    ctx = mp.get_context("spawn")  # same start method as the real run
    ready_q, result_q = ctx.Queue(), ctx.Queue()
    proc = ctx.Process(target=_producer, args=(ready_q, result_q))
    proc.start()
    assert ready_q.get(timeout=30) == ("ready", 0, 0)
    received = [result_q.get(timeout=30) for _ in range(N_MESSAGES)]
    proc.join(timeout=30)
    assert proc.exitcode == 0
    assert [m[2] for m in received] == list(range(N_MESSAGES))
