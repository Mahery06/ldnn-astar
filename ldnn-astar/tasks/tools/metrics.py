import ctypes
import sys
import threading
import time

try:
    import psutil
    _process = psutil.Process()
except Exception:
    psutil = None
    _process = None


_win_cycles = None
_cycles_per_sec = 0.0

if sys.platform == "win32":
    try:
        from ctypes import wintypes

        _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        _k32.GetCurrentThread.restype = wintypes.HANDLE
        _k32.QueryThreadCycleTime.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(ctypes.c_ulonglong)
        ]
        _k32.QueryThreadCycleTime.restype = wintypes.BOOL

        def _win_cycles():
            cycles = ctypes.c_ulonglong()
            if _k32.QueryThreadCycleTime(_k32.GetCurrentThread(), ctypes.byref(cycles)):
                return cycles.value
            return None

        def _calibrate_cycles():
            c0, t0 = _win_cycles(), time.perf_counter()
            if c0 is None:
                return 0.0
            x = 0
            deadline = t0 + 0.05
            while time.perf_counter() < deadline:
                x += 1
            c1, t1 = _win_cycles(), time.perf_counter()
            if c1 is None or c1 <= c0 or t1 <= t0:
                return 0.0
            return (c1 - c0) / (t1 - t0)

        _cycles_per_sec = _calibrate_cycles()
        if _cycles_per_sec <= 0:
            _win_cycles = None
    except Exception:
        _win_cycles = None
        _cycles_per_sec = 0.0


def _read_cpu_clock():
    if _win_cycles is not None and _cycles_per_sec > 0:
        return _win_cycles()
    return time.thread_time()


class _MemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def current_rss_bytes() -> int:

    if _process is not None:
        return _process.memory_info().rss

    # 没有 psutil 时在 Windows 上用 GetProcessMemoryInfo 兜底
    counters = _MemoryCounters()
    counters.cb = ctypes.sizeof(_MemoryCounters)
    handle = ctypes.windll.kernel32.GetCurrentProcess()
    if ctypes.windll.psapi.GetProcessMemoryInfo(
        handle, ctypes.byref(counters), counters.cb
    ):
        return counters.WorkingSetSize

    
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    except Exception:
        return 0


class Profile:


    def __init__(self, interval: float = 0.005):
        self.interval = interval
        self.cpu_time = 0.0
        self.wall_time = 0.0
        self.peak_memory_bytes = 0
        self.start_memory_bytes = 0
        self._stop = threading.Event()
        self._thread = None
        self._start_cycles = 0
        self._start_thread_time = 0.0

    def _sample(self):
        while not self._stop.wait(self.interval):
            try:
                rss = current_rss_bytes()
            except Exception:
                continue
            if rss > self.peak_memory_bytes:
                self.peak_memory_bytes = rss

    def __enter__(self):
        self.start_memory_bytes = current_rss_bytes()
        self.peak_memory_bytes = self.start_memory_bytes
        if _win_cycles is not None and _cycles_per_sec > 0:
            c = _win_cycles()
            if c is not None:
                self._start_cycles = c
        else:
            self._start_thread_time = time.thread_time()
        self._start_wall = time.perf_counter()
        self._stop.clear()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        if _win_cycles is not None and _cycles_per_sec > 0:
            end = _win_cycles()
            if end is not None:
                self.cpu_time = max(0.0, (end - self._start_cycles) / _cycles_per_sec)
            else:
                self.cpu_time = max(0.0, time.thread_time() - self._start_thread_time)
        else:
            self.cpu_time = max(0.0, time.thread_time() - self._start_thread_time)
        self.wall_time = time.perf_counter() - self._start_wall
        return False

    @property
    def peak_memory_mb(self) -> float:
        return self.peak_memory_bytes / (1024 * 1024)

    @property
    def peak_delta_memory_mb(self) -> float:
        return max(0, self.peak_memory_bytes - self.start_memory_bytes) / (1024 * 1024)
