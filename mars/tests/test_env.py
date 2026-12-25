"""环境探针：import 链 / GPU 可见性 / 版本信息。

PASS 判据：cvcuda + nvcv + torch 导入成功，torch.cuda 可用且可见 >=1 设备，
HPCC_PATH 已设置。输出 RESULT: env PASS/FAIL <detail>（供 run_all.sh 解析）。
"""
import os
import sys

def main():
    import numpy
    import torch
    import nvcv
    import cvcuda

    hpcc = os.environ.get("HPCC_PATH", "")
    assert hpcc, "HPCC_PATH not set"
    assert torch.cuda.is_available(), "torch.cuda not available"
    n = torch.cuda.device_count()
    assert n >= 1, "no cuda device visible"

    # 运行时库落位（wheel 自带 cvcuda.libs/）
    import cvcuda as _c
    print(f"python={sys.version.split()[0]} numpy={numpy.__version__} torch={torch.__version__}")
    print(f"HPCC_PATH={hpcc} devices={n} cuda0={torch.cuda.get_device_name(0)}")
    print(f"cvcuda file={getattr(_c, '__file__', '?')}")
    print("RESULT: env PASS " + f"torch={torch.__version__} devices={n}")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"RESULT: env FAIL {type(e).__name__}: {e}")
        sys.exit(1)