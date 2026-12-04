import sys, json, importlib, subprocess, os

def get_version(pkg):
    try:
        m = importlib.import_module(pkg)
        return getattr(m, '__version__', '')
    except Exception:
        return ''

def cuda_available():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False

def gpu_name():
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:
        pass
    return ''

def gpu_memory():
    try:
        import torch
        if torch.cuda.is_available():
            total = torch.cuda.get_device_properties(0).total_memory
            return total // (1024**2)  # MB
    except Exception:
        pass
    return 0

info = {
    'python_version': sys.version.split()[0],
    'torch_version': get_version('torch'),
    'torchvision_version': get_version('torchvision'),
    'opencv_version': get_version('cv2'),
    'numpy_version': get_version('numpy'),
    'cuda_available': cuda_available(),
    'gpu_name': gpu_name(),
    'gpu_vram_mb': gpu_memory(),
    'cwd': os.getcwd()
}
print(json.dumps(info))
