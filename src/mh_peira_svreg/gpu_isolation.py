"""Verify CUDA runtime UUID rather than container-dependent process IDs."""
import ctypes
import os
import subprocess
import uuid

import torch


def verify_gpu1():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("CUDA_VISIBLE_DEVICES must be exactly 1 before importing CUDA")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("exactly one CUDA device must be visible")
    torch.cuda.set_device(0)
    allocation = torch.ones(8, device="cuda:0")
    allocation.sum().item()
    # Driver API queries the device of PyTorch's active context. The runtime
    # does not export cudaDeviceGetUuid in all supported CUDA versions.
    driver = ctypes.CDLL("libcuda.so.1")
    device = ctypes.c_int()
    if driver.cuCtxGetDevice(ctypes.byref(device)) != 0:
        raise RuntimeError("cannot query PyTorch's active CUDA context")
    get_uuid = getattr(driver, "cuDeviceGetUuid_v2", driver.cuDeviceGetUuid)
    get_uuid.argtypes = [ctypes.c_void_p, ctypes.c_int]
    buffer = ctypes.create_string_buffer(16)
    if get_uuid(buffer, device.value) != 0:
        raise RuntimeError("CUDA device UUID query failed")
    actual = "GPU-" + str(uuid.UUID(bytes=buffer.raw))
    expected = subprocess.check_output(["nvidia-smi", "--id=1", "--query-gpu=uuid", "--format=csv,noheader"], text=True).strip()
    if actual != expected:
        raise RuntimeError(f"logical device 0 is {actual}, expected physical GPU 1 {expected}")
    processes = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader"], text=True).strip()
    return {"container_pid": os.getpid(), "cuda_uuid": actual, "physical_gpu": 1, "process_listing": processes}
