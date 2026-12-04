import pytest
from check_local_speed_trt_interleaved import balanced_orders

def test_each_backend_gets_equal_position_exposure():
    names=('pt','fp32','fp16','opt18','level3')
    orders=balanced_orders(names,25)
    for position in range(5):
        assert {name:sum(order[position]==name for order in orders) for name in names}==dict.fromkeys(names,5)
    assert all(set(order)==set(names) and len(order)==5 for order in orders)
    with pytest.raises(ValueError):balanced_orders(names,24)
