from types import SimpleNamespace
import torch
from lightbackbone_stereo_yolo.foreground.contracts import ImageGeometry
from lightbackbone_stereo_yolo.foreground.official_frontend import adapt_official_result
from lightbackbone_stereo_yolo.foreground.speed_front_metadata import adapt_cpu_metadata

def test_native_metadata_is_transferred_once_before_scalar_access():
    geometry=ImageGeometry((16,24),(32,32),(1.,1.),(0.,0.))
    data=torch.tensor([[-2.,1.,27.,19.,.8,2.],[0.,0.,3.,3.,.7,11.],[2.,3.,8.,12.,.9,0.]])
    masks=SimpleNamespace(shape=(3,32,32),data=torch.rand(3,32,32)>.5)
    result=SimpleNamespace(boxes=SimpleNamespace(data=data),masks=masks,names={0:'person',2:'car',11:'stop sign'})
    expected=adapt_official_result(result,geometry,frame_id='f',weights_sha256='a'*64)
    calls=[]
    class DeviceData:
        dtype=torch.float32
        def cpu(self):calls.append('copy');return data
        def __getitem__(self,index):raise AssertionError('device scalar access')
    result.boxes.data=DeviceData()
    actual=adapt_cpu_metadata(result,geometry,frame_id='f',weights_sha256='a'*64)
    assert calls==['copy']
    for key in ('model_instance_ids','boxes_original','scores','source_classes'):
        assert torch.equal(getattr(actual,key),getattr(expected,key))
    assert actual.target_groups==expected.target_groups and actual.stage_counts==expected.stage_counts
    for a,b in zip(actual.masks,expected.masks):
        assert a.extent_input_xyxy==b.extent_input_xyxy and torch.equal(a.values,b.values)
