"""Read-only NVML sampling. Global GPU counters, not per-process utilization."""

import ctypes as C
import os
import time
from pathlib import Path


class Usage(C.Structure):
    _fields_ = [("gpu", C.c_uint), ("memory", C.c_uint)]


class Memory(C.Structure):
    _fields_ = [("total", C.c_ulonglong), ("free", C.c_ulonglong), ("used", C.c_ulonglong)]


class Card:
    def __init__(self):
        if os.name == "nt":
            self.api = C.WinDLL(str(Path(os.environ["SystemRoot"]) / "System32/nvml.dll"))
        else:
            self.api = C.CDLL("libnvidia-ml.so.1")
        self.call("Init_v2")
        self.handle = C.c_void_p()
        self.call("DeviceGetHandleByIndex_v2", 0, C.byref(self.handle))
        buf = C.create_string_buffer(190)
        self.call("DeviceGetName", self.handle, buf, len(buf))
        self.name = buf.value.decode()
        if "RTX 2080" not in self.name:
            raise RuntimeError(self.name)
        self.call("SystemGetDriverVersion", buf, len(buf))
        self.driver = buf.value.decode()

    def call(self, name, *args):
        rc = getattr(self.api, "nvml" + name)(*args)
        if rc:
            raise RuntimeError(f"NVML {name} returned {rc}")

    def sample(self):
        m = Memory()
        u = Usage()
        watt, temp, clock, ramclock = C.c_uint(), C.c_uint(), C.c_uint(), C.c_uint()
        begin = time.time_ns() // 1000
        self.call("DeviceGetMemoryInfo", self.handle, C.byref(m))
        self.call("DeviceGetUtilizationRates", self.handle, C.byref(u))
        self.call("DeviceGetPowerUsage", self.handle, C.byref(watt))
        self.call("DeviceGetTemperature", self.handle, 0, C.byref(temp))
        self.call("DeviceGetClockInfo", self.handle, 0, C.byref(clock))
        self.call("DeviceGetClockInfo", self.handle, 2, C.byref(ramclock))
        end = time.time_ns() // 1000
        return dict(
            us=(begin + end) // 2,
            read_us=end - begin,
            used_mib=m.used / (1 << 20),
            gpu_pct=u.gpu,
            mem_pct=u.memory,
            power_w=watt.value * 0.001,
            temp_c=temp.value,
            graphics_mhz=clock.value,
            memory_mhz=ramclock.value,
        )

    def close(self):
        self.call("Shutdown")


if __name__ == "__main__":
    card = Card()
    print(card.name, card.driver)
    print(card.sample())
    card.close()
