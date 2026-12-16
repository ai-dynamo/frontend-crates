"""Video goldens for tests/nemotron_shortcut.rs: the frame rule and prompt
text of the remote-code Nemotron4Processor (sample_video_frames,
get_video_prompt).

    python generate_video.py <remote-code-dir> > video.json

The directory needs processing_nemotron4.py and image_processing_nemotron4.py.
"""

import importlib.util
import json
import pathlib
import sys
import types

root = pathlib.Path(sys.argv[1])
package = types.ModuleType("nm")
package.__path__ = [str(root)]
sys.modules["nm"] = package
spec = importlib.util.spec_from_file_location("nm.processing_nemotron4", root / "processing_nemotron4.py")
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
Processor = module.Nemotron4Processor

frames = []
for n, fps in [(1, 30.0), (5, 30.0), (7, 24.0), (60, 30.0), (300, 30.0), (301, 29.97),
               (1000, 23.976), (3000, 30.0), (45, 25.0), (16, 8.0)]:
    for t in (1, 2):
        self = types.SimpleNamespace(video_temporal_patch_size=t)
        indices, times = Processor.sample_video_frames(self, n, fps)
        frames.append({"num_source_frames": n, "fps": fps, "temporal_patch_size": t,
                       "indices": indices, "timestamps": times})

prompts = []
for times, t in [([0.25, 0.75, 1.25, 1.75], 2), ([0.0, 0.5, 1.0], 2), ([-0.375, 0.125], 1), ([2.005], 2)]:
    self = types.SimpleNamespace(video_temporal_patch_size=t, image_token="<nemo:img>")
    prompts.append({"timestamps": times, "temporal_patch_size": t,
                    "prompt": Processor.get_video_prompt(self, times, t)})
json.dump({"frames": frames, "prompts": prompts}, sys.stdout, indent=1)
