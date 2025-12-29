import onnx
from onnx import helper, TensorProto
import os

def roi_align_rotated():
    x = helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 48, 5, 5])
    rois = helper.make_tensor_value_info('rois', TensorProto.FLOAT, [3, 6])

    y = helper.make_tensor_value_info('y', TensorProto.FLOAT, [3, 48, 2, 2])
	
    node_def = onnx.helper.make_node(
        'RoiAlignRotated',
        inputs=['x', 'rois'],
        outputs=['y'],
        aligned=True,
        clockwise=False,
        output_height=2,
        output_width=2,
        sampling_ratio=0,
        spatial_scale=1.0
    )

    graph_def = helper.make_graph(
        [node_def],
        'test_model',
        [x, rois],
        [y]
    )

    model_def = helper.make_model(graph_def)
    model_def.opset_import[0].version = 11
    current_path = os.path.abspath(__file__)
    idx = current_path.rfind('/')
    current_path = current_path[:idx]
    onnx.save(model_def, current_path + "/roi_align_rotated.onnx") 
	
if __name__ == "__main__":
    roi_align_rotated()
