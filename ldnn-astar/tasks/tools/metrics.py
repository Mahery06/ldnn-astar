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


def peak_rss_bytes() -> int:
    """进程自启动以来的内存峰值（高水位），包含 Python 解释器、numpy/openai、
    TensorFlow、两个 Keras 模型加载以及 q_all.json 等基线占用。"""
    if sys.platform == "win32":
        from ctypes import wintypes

        _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        _psapi = ctypes.WinDLL("psapi", use_last_error=True)
        _k32.GetCurrentProcess.restype = wintypes.HANDLE
        _psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD
        ]
        _psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

        counters = _MemoryCounters()
        counters.cb = ctypes.sizeof(_MemoryCounters)
        handle = _k32.GetCurrentProcess()
        if _psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return max(counters.PeakWorkingSetSize, counters.WorkingSetSize)
        return 0

    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    except Exception:
        return 0


# ── 剥离 TensorFlow 运行时内存 ───────────────────────────────────────
# 启动流程在各关键 import 之后调用 checkpoint() 记录当前工作集：
#   start -> pre_tf -> post_tf -> post_models -> post_warmup -> post_q
# 扣除项：
#   post_tf - pre_tf          : import tensorflow 的运行时开销
#   post_warmup - post_models : TF 首次 predict 的运行时初始化开销（warmup 不参与实验计时）
# 保留项：Python 解释器、numpy/openai、两个 Keras 模型加载（权重/图）、q_all.json、
#         以及任务运行期间的分配。
_checkpoints = {}


def checkpoint(name: str):
    try:
        _checkpoints[name] = current_rss_bytes()
    except Exception:
        pass


def tf_runtime_overhead_bytes() -> int:
    if "pre_tf" not in _checkpoints or "post_tf" not in _checkpoints:
        return 0
    overhead = max(0, _checkpoints["post_tf"] - _checkpoints["pre_tf"])
    if "post_models" in _checkpoints and "post_warmup" in _checkpoints:
        overhead += max(0, _checkpoints["post_warmup"] - _checkpoints["post_models"])
    return overhead


class Profile:


    def __init__(self, interval: float = 0.005):
        self.interval = interval
        self.cpu_time = 0.0
        self.wall_time = 0.0
        self.peak_memory_bytes = 0
        self._raw_peak_bytes = 0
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
            if rss > self._raw_peak_bytes:
                self._raw_peak_bytes = rss

    def __enter__(self):
        self.start_memory_bytes = current_rss_bytes()
        self._raw_peak_bytes = self.start_memory_bytes
        self.peak_memory_bytes = max(0, self.start_memory_bytes - tf_runtime_overhead_bytes())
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
        try:
            raw_peak = max(self._raw_peak_bytes, peak_rss_bytes())
            self.peak_memory_bytes = max(0, raw_peak - tf_runtime_overhead_bytes())
        except Exception:
            pass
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


checkpoint("start")
