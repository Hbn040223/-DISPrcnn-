from dataclasses import dataclass, asdict
import json
@dataclass(frozen=True)
class BuildPolicy:
    tf32: bool = False
    builder_level: int = 0
    opt_batch: int = 8
    def __post_init__(self):
        if type(self.tf32) is not bool or not 0 <= self.builder_level <= 5 or not 1 <= self.opt_batch <= 24:
            raise ValueError('invalid build policy')
    def identity(self):
        return json.dumps(asdict(self), sort_keys=True)
    def apply_to(self, config, trt):
        config.builder_optimization_level = self.builder_level
        if self.tf32:
            config.set_flag(trt.BuilderFlag.TF32)
        else:
            config.clear_flag(trt.BuilderFlag.TF32)
