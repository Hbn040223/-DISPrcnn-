"""Strict adaptation loading without weakening the immutable B1 loader."""
import torch
from .shared_encoder import state_digest
from .stereo_neck import StereoNeck
from .speed_candidates import NeckLite
from .preflight import file_sha256

PARENT='813be61c83126b176ba1dc1b155be4d5c10460cc9b02a58fde89ec812048dc9f'

def check_bundle(bundle,frontend,reference,detector):
    arches={'neck-control-v1':'control','neck-lite-v1':'lite'}
    if (bundle.get('arch_id') not in arches or bundle.get('effective_steps') not in range(500,6001,500)
        or bundle.get('parent_sha256')!=PARENT or bundle.get('frontend_sha256')!=frontend
        or bundle.get('reference_sha256')!=reference or bundle.get('frozen_detector_hash')!=detector):
        raise ValueError('adaptation architecture, steps, parent or frozen graph differs')
    return arches[bundle['arch_id']]

def load_adaptation(route,path):
    bundle=torch.load(path,map_location='cpu',weights_only=True)
    arm=check_bundle(bundle,route.frontend.weights_sha256,route.weights_hashes['stereo_reference'],state_digest(route.frontend.shared))
    neck=(NeckLite() if arm=='lite' else StereoNeck()).to(route.device)
    neck.load_state_dict(bundle['neck'],strict=True)
    route.idisp.load_state_dict(bundle['idisp'],strict=True)
    route.encoder.neck=neck.eval();route.idisp.eval()
    route.weights_hashes['adaptation']=file_sha256(path)
    return dict(arm=arm,step=bundle['effective_steps'],arch_id=bundle['arch_id'],sha256=file_sha256(path))
