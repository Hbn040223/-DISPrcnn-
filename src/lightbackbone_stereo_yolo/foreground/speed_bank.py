"""Validated real-window prefixes; never duplicate windows to claim heavy load."""
import torch
from ..roi import CropMetadata

def select_bank(bank,count,device):
    if bank.get('provenance',{}).get('kind')!='real_roi_features':
        raise ValueError('real feature provenance required')
    shapes={'left':(96,56,56),'right':(96,56,56),'p3':(96,28,28),'p4':(96,14,14),
        'spatial_valid':(1,56,56),'right_spatial_valid':(1,56,56)}
    n=len(bank['left'])
    if count<1 or count>n: raise ValueError('requested windows unavailable; no repetition allowed')
    for key,shape in shapes.items():
        x=bank[key]
        if tuple(x.shape)!=(n,*shape): raise ValueError('shape mismatch: '+key)
        if key.endswith('valid'):
            if x.dtype!=torch.bool: raise ValueError('boolean spatial support required')
        elif not x.is_floating_point() or not torch.isfinite(x).all():
            raise ValueError('finite floating features required')
    keys=('c_l','c_r','c','y0','h_crop','w_roi','h_roi')
    for key in keys:
        x=bank['crop'][key]
        if tuple(x.shape)!=(n,) or not torch.isfinite(x).all(): raise ValueError('invalid crop: '+key)
    if not (bank['crop']['c']>0).all() or not (bank['crop']['h_crop']>0).all(): raise ValueError('positive crop size required')
    if not all((bank['crop'][k]==56).all() for k in ('w_roi','h_roi')): raise ValueError('fixed56 geometry required')
    crop=CropMetadata(*(bank['crop'][k][:count].to(device) for k in keys),fixed_size=56)
    features=[bank[k][:count].to(device) for k in ('left','right','p3','p4')]
    return features,crop,bank['spatial_valid'][:count].to(device),bank['right_spatial_valid'][:count].to(device)
