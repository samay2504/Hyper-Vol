import sys
import torch
from importlib import import_module
print('python', sys.executable)
print('torch', getattr(torch,'__version__',None))
print('cuda_available', torch.cuda.is_available())
print('cuda_device_count', torch.cuda.device_count())
if torch.cuda.is_available():
    idx=0
    props = torch.cuda.get_device_properties(idx)
    print('device_name', props.name)
    print('total_memory_bytes', props.total_memory)
    # Try a moderate allocation (~512MB) to detect obvious OOM
    try:
        size=(128,1024,1024)
        print('attempting_alloc', size)
        a = torch.empty(size, dtype=torch.float32, device='cuda')
        print('alloc_success bytes', a.numel()*4)
        del a
        torch.cuda.empty_cache()
    except Exception as e:
        print('alloc_error', repr(e))
        sys.exit(2)
    # Try a forward pass through the model if available
    try:
        mod = import_module('vcore.models.tcn')
        VolatilityTCN = getattr(mod, 'VolatilityTCN')
        model = VolatilityTCN(input_dim=15, hidden_channels=16, num_levels=2, kernel_size=3, dropout=0.0)
        model = model.cuda()
        x = torch.randn(2,8,15, device='cuda')
        y = model(x)
        print('model_forward_ok', y.shape)
    except Exception as e:
        print('model_forward_error', repr(e))
print('done')
