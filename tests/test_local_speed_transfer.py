import torch
from lightbackbone_stereo_yolo.foreground.speed_transfer import LookupStereoPreparation
from lightbackbone_stereo_yolo.foreground.rgb_transfer import prepare_stereo_inputs

def test_byte_lookup_preserves_every_value_normalization_and_memory_layout():
    norm=dict(mean=(.1,.2,.3),std=(.7,.8,.9))
    convert=LookupStereoPreparation(norm,torch.device('cpu'))
    image=torch.arange(256,dtype=torch.uint8).reshape(1,16,16).expand(3,-1,-1).clone()
    for source in (image,image.permute(1,2,0).contiguous().permute(2,0,1)):
        reference=prepare_stereo_inputs(source,source,norm,torch.device('cpu'),right_only=True)
        result=convert(source,source,norm,torch.device('cpu'),right_only=True)
        assert result[0] is None and torch.equal(result[1],reference[1])
        assert result[1].stride()==reference[1].stride()
