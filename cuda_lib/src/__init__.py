import os
import shutil
import torch
from torch.utils.cpp_extension import load

cwd = os.path.dirname(os.path.realpath(__file__))
gpu_path = os.path.join(cwd, 'gpu')
# shutil.rmtree(gpu_path)

# if torch.cuda.is_available():
#     print("loading gpconv_cuda...")
#     gpu = load('gpconv_cuda', [
#         os.path.join(gpu_path, 'operator.cpp'),
#         os.path.join(gpu_path, 'assign_score_withk_gpu.cu'),
#         os.path.join(gpu_path, 'assign_score_withk_halfkernel_gpu.cu'),
#     ], build_directory=gpu_path, verbose=False)
#     print("loaded gpconv_cuda!")

if torch.cuda.is_available():
    print("CUDA is available.")
    gpu_path = gpu_path
    print("Loading gpconv_cuda...")

    try:
        gpu = load('gpconv_cuda', [
            os.path.join(gpu_path, 'operator.cpp'),
            os.path.join(gpu_path, 'assign_score_withk_gpu.cu'),
            os.path.join(gpu_path, 'assign_score_withk_halfkernel_gpu.cu'),
        ], build_directory=gpu_path, verbose=True)

        print("Loaded gpconv_cuda!")
    except Exception as e:
        print(f"Error loading gpconv_cuda: {e}")
else:
    print("CUDA is not available.")



