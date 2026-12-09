"""Test the resident CUDA copy transaction without Stata or a GPU."""

from collections import deque, namedtuple
from contextlib import contextmanager, redirect_stdout
import gc
from importlib.util import module_from_spec, spec_from_file_location
from io import StringIO
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from weakref import ref

import numpy as np


WORDS = np.array([[0x8000000000000000, 0x7ff8000000000095, 1, 0xfff0000000000000]],
                 dtype=np.uint64)
Snapshot = namedtuple("Snapshot", "names host values pool geometry_cache")


class ModelError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class Pool:
    def malloc(self, size):
        raise AssertionError("allocate through the test GPU")


class FakeCuda:
    def __init__(self, copy_error=None, sync_errors=()):
        self.copy_error = copy_error
        self.sync_errors = deque(sync_errors)
        self.pending = None
        self.allocated = 0
        self.sync_count = 0
        self.allocator = None
        self.cuda = SimpleNamespace(MemoryPool=Pool, using_allocator=self.use_pool,
                                    get_current_stream=lambda: self)

    @contextmanager
    def use_pool(self, allocator):
        assert self.allocator is None
        self.allocator = allocator
        try:
            yield
        finally:
            self.allocator = None

    def empty(self, shape, *, dtype, order):
        assert shape == WORDS.shape and dtype == np.float64 and order == "C"
        assert self.allocator is not None
        self.allocated += 1
        return Resident(self, shape)

    def synchronize(self):
        self.sync_count += 1
        assert self.pending is not None
        host, destination, pool = (reference() for reference in self.pending)
        assert host is not None and destination is not None and pool is not None
        if self.sync_errors:
            raise self.sync_errors.popleft()()
        np.copyto(destination.words, host.view(np.uint64))
        self.pending = None


class Resident:
    def __init__(self, runtime, shape):
        self.runtime = runtime
        self.words = np.zeros(shape, dtype=np.uint64)
        self.nbytes = self.words.nbytes

    def set(self, host, *, stream):
        assert stream is self.runtime
        assert host.flags.c_contiguous and not host.flags.writeable
        # The fake DMA queue holds addresses through weak references.
        self.runtime.pending = (ref(host), ref(self), ref(self.runtime.allocator.__self__))
        if self.runtime.copy_error is not None:
            raise self.runtime.copy_error()


class TransferLifetime(unittest.TestCase):
    def setUp(self):
        self.locals, self.globals = {}, {}
        macro = SimpleNamespace(getLocal=lambda key: self.locals.get(key, ""),
                                setLocal=self.locals.__setitem__, setGlobal=self.globals.__setitem__)
        sfi = SimpleNamespace(Data=SimpleNamespace(getObsTotal=lambda: WORDS.shape[1]), Macro=macro,
                              BreakError=type("BreakError", (Exception,), {}))

        def capture_frame(names, host, program):
            host.view(np.uint64)[:] = WORDS
            return True

        binding = SimpleNamespace(capture_frame=capture_frame)
        bridge = SimpleNamespace(ModelError=ModelError, Snapshot=Snapshot, _CHUNK=2,
                                 _frame_identity=lambda: ("synthetic", 17),
                                 _sibling=lambda name: binding)
        source = Path(__file__).resolve().parents[2] / "stata/xhdfe_rgpu_upload.py"
        spec = spec_from_file_location("upload_under_test", source)
        self.upload = module_from_spec(spec)
        with patch.dict(sys.modules, {spec.name: self.upload, "sfi": sfi, "xhdfe_rgpu_bridge": bridge}):
            spec.loader.exec_module(self.upload)

    def run_upload(self, runtime):
        self.locals.clear()
        self.locals.update(varlist="x", upload_program="synthetic")
        with patch.object(self.upload, "_readiness", return_value=(runtime, "test GPU")):
            with redirect_stdout(StringIO()):
                self.upload.manage()
        self.assertIsNone(runtime.allocator)

    def test_synchronised_copy_publishes_exact_bits(self):
        runtime = FakeCuda()
        self.run_upload(runtime)
        self.assertEqual(runtime.sync_count, 1)
        self.assertIsNone(runtime.pending)
        self.assertIsNone(self.upload._pending_transfer)
        snapshot = self.upload.current()
        self.assertEqual(self.locals["upload_reader"], "native")
        self.assertEqual(self.locals["upload_capture_threads"], "1")
        self.assertEqual(self.globals["XHDFE_UPLOAD_ACTIVE"], "1")
        np.testing.assert_array_equal(snapshot.host.view(np.uint64), WORDS)
        np.testing.assert_array_equal(snapshot.values.words, WORDS)

    def test_failure_after_enqueue_drains_before_releasing_buffers(self):
        self.run_upload(FakeCuda())
        previous = self.upload.current()
        runtime = FakeCuda(sync_errors=(KeyboardInterrupt,))
        self.run_upload(runtime)
        self.assertEqual(self.locals["upload_rc"], "1")
        self.assertIs(self.upload.current(), previous)
        self.assertEqual(runtime.sync_count, 2)
        self.assertIsNone(runtime.pending)
        self.assertIsNone(self.upload._pending_transfer)

    def test_failed_recovery_retains_buffers_until_a_later_drain(self):
        self.run_upload(FakeCuda())
        previous = self.upload.current()
        runtime = FakeCuda(copy_error=MemoryError, sync_errors=(RuntimeError, RuntimeError))
        self.run_upload(runtime)
        self.assertEqual(self.locals["upload_rc"], "909")
        self.assertIs(self.upload.current(), previous)
        refs = runtime.pending
        self.upload.clear()
        self.assertIsNone(self.upload.current())
        gc.collect()
        self.assertTrue(all(reference() is not None for reference in refs))

        subsequent = FakeCuda()
        self.run_upload(subsequent)
        self.assertEqual(self.locals["upload_rc"], "498")
        self.assertEqual(subsequent.allocated, 0)
        self.assertIs(runtime.pending, refs)
        self.run_upload(subsequent)
        self.assertIsNone(self.upload._pending_transfer)
        self.assertEqual(runtime.sync_count, 3)
        gc.collect()
        self.assertTrue(all(reference() is None for reference in refs))
        np.testing.assert_array_equal(self.upload.current().values.words, WORDS)


if __name__ == "__main__":
    unittest.main()
