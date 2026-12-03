"""The write queue: one worker, FIFO, never on the request path.

Capture, outcome learning and procedure extraction all run here, so a request
never waits on a write.

The queue orders its own jobs; it is not the only writer. `remember()` on the
caller's thread, the MCP server, the proxy's request threads (tool results,
outcomes) and other processes write to the same file while it runs. Those
writes are serialized by SQLite transactions, not by this queue: `Store.add`
does its lookup and the write it leads to in one BEGIN IMMEDIATE transaction.

## Ordering contract

  1. **Jobs run in submission order** -- capture order is queue order. One
     worker draining a FIFO queue is what provides this, so there is no worker
     count to tune: two workers would make supersession order undefined, and
     supersession is how "the user changed their mind" is represented. More
     throughput, if ever needed, means one queue PER IDENTITY, never a pool
     over a shared one.
  2. **A job is fully committed before the next starts.**
  3. **Not guaranteed: read-after-write.** A turn captured in the background is
     usually not retrievable by the very next request. `in_flight()` makes the
     lag visible; nothing waits on it.
  4. **Never dropped silently.** A full queue makes `submit` wait up to
     `timeout` seconds (`Config.write_timeout`) for room. A job still not
     queued then is dropped, counted in `dropped`, always logged, and `submit`
     returns False.

## Two modes

  - `thread=True` (default): a daemon thread runs jobs as they arrive.
  - `thread=False`: nothing runs until the owner calls `pump()`. For an app
    whose resources are not thread-safe -- a llama.cpp context it is generating
    on -- and that wants writes to happen only at idle points it chooses.

sqlite connections are thread-affine, so each job receives a context built on
the thread that runs it, by the `open_context` factory.
"""

import queue
import threading
import time

STOP = object()


class WriteQueue:
    def __init__(self, open_context, thread=True, maxsize=256, name="aimemory-write",
                 log=None, timeout=5.0):
        self.open_context = open_context
        self.threaded = thread
        self.queue = queue.Queue(maxsize=maxsize)
        self.name = name
        self.log = log or (lambda message: print(f"[aimemory] {message}", flush=True))
        # Seconds submit() waits for room in a full queue before dropping.
        self.timeout = timeout
        self.worker = None
        self.contexts = {}
        self.lock = threading.Lock()
        self.pending = 0
        self.done = 0
        self.dropped = 0
        self.failed = 0
        if thread:
            self.start()

    def start(self):
        if self.worker is not None or not self.threaded:
            return
        self.worker = threading.Thread(target=self.run, name=self.name, daemon=True)
        self.worker.start()

    def submit(self, job, *args, **kwargs):
        """Queue `job(context, *args, **kwargs)`. True once it is queued.

        A full queue is waited on, up to `timeout` seconds, instead of refused
        at once: refused, a burst longer than the queue -- an import, a run of
        long messages against a slow embedder -- lost every write past the
        queue's size, and a False return was the only trace. A job still not
        queued when the wait runs out is dropped, counted, logged whatever the
        verbosity, and False is returned. With `thread=False` the wait can only
        end early if another thread pumps.
        """
        with self.lock:
            self.pending += 1
        try:
            self.queue.put((job, args, kwargs), timeout=self.timeout)
            return True
        except queue.Full:
            with self.lock:
                self.pending -= 1
                self.dropped += 1
                dropped = self.dropped
            self.log(f"write queue full for {self.timeout:g}s: dropped "
                     f"{getattr(job, '__name__', 'a write')} ({dropped} dropped so far)")
            return False

    def context(self):
        key = threading.get_ident()
        ctx = self.contexts.get(key)
        if ctx is None:
            ctx = self.open_context()
            self.contexts[key] = ctx
        return ctx

    def execute(self, item):
        job, args, kwargs = item
        try:
            job(self.context(), *args, **kwargs)
            with self.lock:
                self.done += 1
        except Exception as error:
            with self.lock:
                self.failed += 1
            self.log(f"background write failed: {type(error).__name__}: {error}")
        finally:
            with self.lock:
                self.pending -= 1

    def close_own_context(self):
        """Close the calling thread's context -- only its own thread may."""
        ctx = self.contexts.pop(threading.get_ident(), None)
        close = getattr(ctx, "close_context", None)
        if close:
            try:
                close()
            except Exception:
                pass

    def run(self):
        while True:
            item = self.queue.get()
            if item is STOP:
                self.close_own_context()
                self.queue.task_done()
                return
            self.execute(item)
            self.queue.task_done()

    def pump(self, max_items=None):
        """Run queued jobs on the calling thread. Returns how many ran.

        Only meaningful with thread=False; with a worker running it would race
        the worker for items, so it refuses.
        """
        if self.threaded:
            raise RuntimeError("pump() is for thread=False queues; this one has a worker")
        ran = 0
        while max_items is None or ran < max_items:
            try:
                item = self.queue.get_nowait()
            except queue.Empty:
                break
            if item is STOP:
                self.queue.task_done()
                break
            self.execute(item)
            self.queue.task_done()
            ran += 1
        return ran

    def in_flight(self):
        with self.lock:
            return self.pending

    def drain(self, timeout=60.0):
        """Block until queued work is finished. For tests, tools and shutdown."""
        if not self.threaded:
            self.pump()
            return self.in_flight() == 0
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.in_flight() == 0:
                return True
            time.sleep(0.02)
        return False

    def stop(self, timeout=10.0):
        """Run every job queued before this call, then end the worker.

        STOP goes in behind those jobs with a blocking put, kept up for as long
        as the worker lives. Given up after a timeout, as it once was, a queue
        that stayed full left the worker running with nothing to stop it and
        its connection never closed.
        """
        if self.worker is not None:
            while self.worker.is_alive():
                try:
                    self.queue.put(STOP, timeout=0.1)
                    break
                except queue.Full:
                    continue
            self.worker.join(timeout=timeout)
            self.worker = None
        self.close_own_context()

    def stats(self):
        with self.lock:
            return {"pending": self.pending, "done": self.done, "dropped": self.dropped,
                    "failed": self.failed, "threaded": self.threaded}
