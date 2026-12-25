# 决定性探针：resize shape 元组语义 + morphology CONSTANT 边界值
import numpy as np, torch, nvcv, cvcuda

class _Buf:
    __cuda_array_interface__ = None
    obj = None

def _td(d):
    if d == np.uint16: return np.int16
    if d == np.uint32: return np.int32
    if d == np.uint64: return np.int64
    return d

def gpu(h, layout="HWC"):
    td = _td(h.dtype)
    hh = h if h.dtype == td else h.astype(td)
    dev = torch.as_tensor(hh, device="cuda")
    b = _Buf()
    b.__cuda_array_interface__ = dev.__cuda_array_interface__
    b.__cuda_array_interface__["typestr"] = h.dtype.str
    b.obj = dev
    shape = b.__cuda_array_interface__["shape"]
    if len(shape) < len(layout):
        shape = (1,) * (len(layout) - len(shape)) + shape
    b.__cuda_array_interface__["shape"] = shape
    return nvcv.as_tensor(b, layout=layout)

np.set_printoptions(linewidth=250, suppress=True)

img = np.arange(24, dtype=np.uint8).reshape(4, 6, 1)  # H=4 W=6
tr = gpu(img, "HWC")
for shape_req in [(8, 12, 1), (12, 8, 1), (6, 9, 1), (9, 6, 1), (3, 2, 1), (2, 3, 1)]:
    o = cvcuda.resize(tr, shape_req, cvcuda.Interp.NEAREST)
    a = o.cuda()
    b = _Buf(); b.obj = a; b.__cuda_array_interface__ = a.__cuda_array_interface__
    arr = torch.as_tensor(b).cpu().numpy()
    print(f"req {shape_req} -> out shape {arr.shape}")
    print(arr[..., 0])

print("=== morphology CONSTANT border ===")
rnd = (np.random.default_rng(1).integers(0, 2, (8, 8, 1)) * 255).astype(np.uint8)
tr2 = gpu(rnd, "HWC")
ws = gpu(np.zeros((8, 8, 1), dtype=np.uint8), "HWC")
ge = cvcuda.morphology(tr2, cvcuda.MorphologyType.ERODE, (3, 3), (-1, -1), iteration=1,
                       border=cvcuda.Border.CONSTANT, workspace=ws)
gd = cvcuda.morphology(tr2, cvcuda.MorphologyType.DILATE, (3, 3), (-1, -1), iteration=1,
                       border=cvcuda.Border.CONSTANT, workspace=ws)
def back(t):
    a = t.cuda(); b = _Buf(); b.obj = a; b.__cuda_array_interface__ = a.__cuda_array_interface__
    return torch.as_tensor(b).cpu().numpy()[..., 0]
print("input:\n", rnd[..., 0])
print("erode CONST:\n", back(ge))
print("dilate CONST:\n", back(gd))
print("DONE")