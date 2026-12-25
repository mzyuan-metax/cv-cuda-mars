"""cv-cuda-mars 功能测试公用工具（自包含，不依赖上游套件）。

数据面：numpy -> torch CUDA buffer -> __cuda_array_interface__ -> nvcv.Tensor
（与上游 tests/cvcuda/python/cvcuda_util.py 同口径，torch 仅作数据面桥接）。

运行前提：HPCC_PATH 已设置（run_all.sh 自动 export），CUDA_VISIBLE_DEVICES 指向
空闲 Mars GPU，测试 venv 已安装移植 wheel（cvcuda + nvcv）与 torch。
"""
import copy

import numpy as np
import torch


class CudaBuffer:
    __cuda_array_interface__ = None
    obj = None


def _torch_dtype(dtype):
    """torch 不支持的无符号整型映射到有符号（数据面桥接口径，同上游 util）。"""
    if dtype == np.uint16:
        return np.dtype(np.int16)
    if dtype == np.uint32:
        return np.dtype(np.int32)
    if dtype == np.uint64:
        return np.dtype(np.int64)
    return np.dtype(dtype)


def to_cuda_buffer(host_data):
    """host numpy -> CudaBuffer（torch CUDA tensor 的 array interface 包装）。"""
    orig_dtype = copy.copy(host_data.dtype)
    host_data = np.ascontiguousarray(host_data)
    td = _torch_dtype(orig_dtype)
    hh = host_data if host_data.dtype == td else host_data.astype(td)
    dev = torch.as_tensor(hh, device="cuda")
    buf = CudaBuffer()
    buf.__cuda_array_interface__ = dev.__cuda_array_interface__
    buf.__cuda_array_interface__["typestr"] = orig_dtype.str
    buf.obj = dev
    return buf


def to_nvcv_tensor(data, layout):
    """host numpy（或已有 cuda buffer）-> nvcv.Tensor（layout 如 HWC/NHWC/N/HW）。"""
    import nvcv

    cuda_data = data
    if not hasattr(cuda_data, "__cuda_array_interface__") or cuda_data.__cuda_array_interface__ is None:
        cuda_data = to_cuda_buffer(data)
    shape = tuple(cuda_data.__cuda_array_interface__["shape"])
    if layout is not None:
        if len(shape) < len(layout):
            shape = (1,) * (len(layout) - len(shape)) + shape
    cuda_data.__cuda_array_interface__["shape"] = shape
    return nvcv.as_tensor(cuda_data, layout=layout)


def to_cpu_numpy(nvcv_tensor):
    """nvcv.Tensor（GPU）-> host numpy。"""
    ca = nvcv_tensor.cuda()
    buf = CudaBuffer()
    buf.obj = ca
    buf.__cuda_array_interface__ = ca.__cuda_array_interface__
    return torch.as_tensor(buf).cpu().numpy()


def scalar_param(value, shape=(1,), dtype=np.float64):
    """构造算子参数张量（如 threshold 的 thresh/maxval、brightness_contrast 参数）。"""
    return to_nvcv_tensor(np.full(shape, value, dtype=dtype), "N")


def rng():
    return np.random.default_rng(0)