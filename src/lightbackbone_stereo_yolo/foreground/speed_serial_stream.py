"""Optional serial non-default-stream island, with full CPU delivery boundary."""
from threading import Lock
import torch

def use_serial_cuda_stream(route):
    if route.device.type!='cuda':raise ValueError('CUDA route required')
    original=route.run;side=torch.cuda.Stream(device=route.device);guard=Lock()
    def run(frame,**kwargs):
        with guard:
            caller=torch.cuda.current_stream(route.device)
            side.wait_stream(caller)
            try:
                with torch.cuda.stream(side):
                    return original(frame,**kwargs)
            finally:
                side.synchronize()
                caller.wait_stream(side)
    route.run=run
    route.serial_stream=side
    return route
