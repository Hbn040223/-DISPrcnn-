"""A candidate must belong to the same frozen graph and selected fixed budget."""
from pathlib import Path
import pytest
import torch
from lightbackbone_stereo_yolo.foreground.route_b import RouteB
from lightbackbone_stereo_yolo.foreground.shared_encoder import state_digest


@pytest.fixture(scope='module')
def source():
    torch.set_num_threads(2)
    root=Path(__file__).resolve().parents[1]
    weights=root/'outputs/foreground-stereo-route-b-20261203/assets/yolo26n-seg.pt'
    reference=root/'outputs/v2-050/formal/best_r2.pt'
    route=RouteB.from_weights(weights,reference,torch.device('cpu'))
    payload=dict(neck=route.encoder.neck.state_dict(),idisp=route.idisp.state_dict(),
        frontend_sha256=route.weights_hashes['official_frontend'],reference_sha256=route.weights_hashes['stereo_reference'],
        effective_steps=2000,frozen_detector_hash=state_digest(route.frontend.shared))
    return weights,reference,payload


@pytest.mark.parametrize('field,value',[('frontend_sha256','0'*64),('reference_sha256','0'*64),
                                       ('effective_steps',1999),('frozen_detector_hash','0'*64)])
def test_rejects_candidate_from_changed_source_or_incomplete_budget(source,tmp_path,field,value):
    weights,reference,payload=source
    changed=dict(payload);changed[field]=value
    candidate=tmp_path/'wrong.pt';torch.save(changed,candidate)
    with pytest.raises(ValueError,match='candidate provenance'):
        RouteB.from_weights(weights,reference,torch.device('cpu'),candidate)


def test_valid_candidate_strictly_loads_only_b_stereo_modules(source,tmp_path):
    weights,reference,payload=source
    candidate=tmp_path/'valid.pt';torch.save(payload,candidate)
    route=RouteB.from_weights(weights,reference,torch.device('cpu'),candidate)
    assert state_digest(route.frontend.shared)==payload['frozen_detector_hash']
    for key,value in route.encoder.neck.state_dict().items():assert torch.equal(value,payload['neck'][key])
