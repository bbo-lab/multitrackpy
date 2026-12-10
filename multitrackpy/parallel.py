"""Running work packages on several processes, or in this process if there is only one of either."""
from multiprocessing import Pool

_context = None  # Per process: the object that the context factory made (only set in worker processes)


def _init_process(factory, args):
    global _context
    _context = factory(*args)


def _call_with_context(item):
    func, task = item
    return func(_context, task)


def imap(func, tasks, n_cpu=1, context=None, ordered=True):
    """Yields func(task) for all tasks, computed on up to n_cpu processes.

    func: a module level function (it is sent to the worker processes by name).
    context: (factory, args) for work that needs something expensive to set up or large to send, e.g. a solver or
        all detections. Every process calls factory(*args) once, and func is then called as func(context, task).
        The arguments are handed to the processes when they start, not with every task.
    ordered: yield results in the order of the tasks (otherwise as they are finished).

    With n_cpu == 1 or a single task, everything runs in the calling process, which also keeps tracebacks and
    debuggers usable.
    """
    tasks = list(tasks)
    if n_cpu > 1 and len(tasks) > 1:
        if context is None:
            pool, call, items = Pool(min(n_cpu, len(tasks))), func, tasks
        else:
            pool = Pool(min(n_cpu, len(tasks)), initializer=_init_process, initargs=context)
            call, items = _call_with_context, [(func, task) for task in tasks]
        with pool:
            yield from (pool.imap if ordered else pool.imap_unordered)(call, items)
    elif context is None:
        for task in tasks:
            yield func(task)
    else:
        ctx = context[0](*context[1])
        for task in tasks:
            yield func(ctx, task)
