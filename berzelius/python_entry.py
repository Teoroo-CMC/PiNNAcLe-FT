"""Apply the benchmark's GPU/precision policy before executing workflow Python.

Supports script files, stdin, -c and -m, as used by the PiNNAcLe-FT wrappers.
"""
import os
import runpy
import sys
from pathlib import Path

if os.environ.get("BERZELIUS_REQUIRE_GPU") == "1":
    threads = int(os.environ.get("OMP_NUM_THREADS", "4"))
    if os.environ.get("BERZELIUS_ENGINE") == "mace":
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("The MACE GPU allocation has no usable CUDA device")
        torch.set_num_threads(threads)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    else:
        import tensorflow as tf
        devices = tf.config.list_physical_devices("GPU")
        if not devices:
            raise RuntimeError("The PiNN GPU allocation has no usable CUDA device")
        tf.config.threading.set_intra_op_parallelism_threads(threads)
        tf.config.threading.set_inter_op_parallelism_threads(1)
        tf.config.experimental.enable_tensor_float_32_execution(False)
        for device in devices:
            tf.config.experimental.set_memory_growth(device, True)

args = sys.argv[1:]
if not args or args[0] == "-":
    sys.argv = ["-"] + args[1:]
    sys.path[0] = os.getcwd()
    exec(compile(sys.stdin.read(), "<stdin>", "exec"), {"__name__": "__main__", "__file__": "<stdin>"})
elif args[0] == "-c":
    if len(args) < 2:
        raise SystemExit("-c requires a command")
    sys.argv = ["-c"] + args[2:]
    sys.path[0] = os.getcwd()
    exec(compile(args[1], "<string>", "exec"), {"__name__": "__main__"})
elif args[0] == "-m":
    if len(args) < 2:
        raise SystemExit("-m requires a module")
    sys.argv = args[1:]
    sys.path[0] = os.getcwd()
    runpy.run_module(args[1], run_name="__main__", alter_sys=True)
else:
    sys.argv = args
    sys.path[0] = str(Path(args[0]).resolve().parent)
    runpy.run_path(args[0], run_name="__main__")
