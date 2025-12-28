import onnx
from onnx import helper
import os

def make_grid_sample_success():
    node = helper.make_node('GridSample',
                            inputs=['X', 'Grid'],
                            outputs=['Y'],
                            mode='bilinear',
                            padding_mode='zeros',
                            align_corners=0,
                            name='GridSample')
    graph = helper.make_graph(
        nodes=[node],
        name="test_grid_sample_success_case",
        inputs=[helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [1, 1, 4, 4]),
                helper.make_tensor_value_info("Grid", onnx.TensorProto.FLOAT, [1, 6, 6, 2])],
        outputs=[helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [1, 1, 6, 6])],
    )

    model = helper.make_model(graph, producer_name="onnx-parser_test")
    model.opset_import[0].version = 16
    onnx.save(model, "./test_grid_sample_success_case.onnx")
    onnx.checker.check_model(model)


def make_grid_sample_default_mode():
    node = helper.make_node('GridSample',
                            inputs=['X', 'Grid'],
                            outputs=['Y'],
                            padding_mode='zeros',
                            align_corners=0,
                            name='GridSample')
    graph = helper.make_graph(
        nodes=[node],
        name="test_grid_sample_default_mode_case",
        inputs=[helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [1, 1, 4, 4]),
                helper.make_tensor_value_info("Grid", onnx.TensorProto.FLOAT, [1, 6, 6, 2])],
        outputs=[helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [1, 1, 6, 6])],
    )

    model = helper.make_model(graph, producer_name="onnx-parser_test")
    model.opset_import[0].version = 16
    onnx.save(model, "./test_grid_sample_default_mode_case.onnx")
    onnx.checker.check_model(model)


def make_grid_sample_default_align_corners():
    node = helper.make_node('GridSample',
                            inputs=['X', 'Grid'],
                            outputs=['Y'],
                            mode='bilinear',
                            padding_mode='zeros',
                            name='GridSample')
    graph = helper.make_graph(
        nodes=[node],
        name="test_grid_sample_default_align_corners_case",
        inputs=[helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [1, 1, 4, 4]),
                helper.make_tensor_value_info("Grid", onnx.TensorProto.FLOAT, [1, 6, 6, 2])],
        outputs=[helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [1, 1, 6, 6])],
    )

    model = helper.make_model(graph, producer_name="onnx-parser_test")
    model.opset_import[0].version = 16
    onnx.save(model, "./test_grid_sample_default_align_corners_case.onnx")
    onnx.checker.check_model(model)


def make_grid_sample_default_padding_mode():
    node = helper.make_node('GridSample',
                            inputs=['X', 'Grid'],
                            outputs=['Y'],
                            mode='bilinear',
                            align_corners=0,
                            name='GridSample')
    graph = helper.make_graph(
        nodes=[node],
        name="test_grid_sample_default_padding_mode_case",
        inputs=[helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [1, 1, 4, 4]),
                helper.make_tensor_value_info("Grid", onnx.TensorProto.FLOAT, [1, 6, 6, 2])],
        outputs=[helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [1, 1, 6, 6])],
    )

    model = helper.make_model(graph, producer_name="onnx-parser_test")
    model.opset_import[0].version = 16
    onnx.save(model, "./test_grid_sample_default_padding_mode_case.onnx")
    onnx.checker.check_model(model)


def make_grid_sample_extrema_align_corners_left():
    node = helper.make_node('GridSample',
                            inputs=['X', 'Grid'],
                            outputs=['Y'],
                            mode='bilinear',
                            padding_mode='zeros',
                            align_corners=-1,
                            name='GridSample')
    graph = helper.make_graph(
        nodes=[node],
        name="test_grid_extrema_align_corners_left_case",
        inputs=[helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [1, 1, 4, 4]),
                helper.make_tensor_value_info("Grid", onnx.TensorProto.FLOAT, [1, 6, 6, 2])],
        outputs=[helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [1, 1, 6, 6])],
    )

    model = helper.make_model(graph, producer_name="onnx-parser_test")
    model.opset_import[0].version = 16
    onnx.save(model, "./test_grid_sample_extrema_align_corners_left_case.onnx")
    onnx.checker.check_model(model)


def make_grid_sample_extrema_align_corners_right():
    node = helper.make_node('GridSample',
                            inputs=['X', 'Grid'],
                            outputs=['Y'],
                            mode='bilinear',
                            padding_mode='zeros',
                            align_corners=1,
                            name='GridSample')
    graph = helper.make_graph(
        nodes=[node],
        name="test_grid_sample_extrema_align_corners_right_case",
        inputs=[helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [1, 1, 4, 4]),
                helper.make_tensor_value_info("Grid", onnx.TensorProto.FLOAT, [1, 6, 6, 2])],
        outputs=[helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [1, 1, 6, 6])],
    )

    model = helper.make_model(graph, producer_name="onnx-parser_test")
    model.opset_import[0].version = 16
    onnx.save(model, "./test_grid_sample_extrema_align_corners_right_case.onnx")
    onnx.checker.check_model(model)


def make_grid_sample_mode_bicubic():
    node = helper.make_node('GridSample',
                            inputs=['X', 'Grid'],
                            outputs=['Y'],
                            mode='bicubic',
                            padding_mode='zeros',
                            align_corners=0,
                            name='GridSample')
    graph = helper.make_graph(
        nodes=[node],
        name="test_grid_sample_mode_bicubic_case",
        inputs=[helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [1, 1, 4, 4]),
                helper.make_tensor_value_info("Grid", onnx.TensorProto.FLOAT, [1, 6, 6, 2])],
        outputs=[helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [1, 1, 6, 6])],
    )

    model = helper.make_model(graph, producer_name="onnx-parser_test")
    model.opset_import[0].version = 16
    onnx.save(model, "./test_grid_sample_mode_bicubic_case.onnx")
    onnx.checker.check_model(model)


def make_grid_sample_mode_nearest():
    node = helper.make_node('GridSample',
                            inputs=['X', 'Grid'],
                            outputs=['Y'],
                            mode='nearest',
                            padding_mode='zeros',
                            align_corners=0,
                            name='GridSample')
    graph = helper.make_graph(
        nodes=[node],
        name="test_grid_sample_mode_nearest_case",
        inputs=[helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [1, 1, 4, 4]),
                helper.make_tensor_value_info("Grid", onnx.TensorProto.FLOAT, [1, 6, 6, 2])],
        outputs=[helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [1, 1, 6, 6])],
    )

    model = helper.make_model(graph, producer_name="onnx-parser_test")
    model.opset_import[0].version = 16
    onnx.save(model, "./test_grid_sample_mode_nearest_case.onnx")
    onnx.checker.check_model(model)


def make_grid_sample_padding_mode_border():
    node = helper.make_node('GridSample',
                            inputs=['X', 'Grid'],
                            outputs=['Y'],
                            mode='bilinear',
                            padding_mode='border',
                            align_corners=0,
                            name='GridSample')
    graph = helper.make_graph(
        nodes=[node],
        name="test_grid_sample_padding_mode_border_case",
        inputs=[helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [1, 1, 4, 4]),
                helper.make_tensor_value_info("Grid", onnx.TensorProto.FLOAT, [1, 6, 6, 2])],
        outputs=[helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [1, 1, 6, 6])],
    )

    model = helper.make_model(graph, producer_name="onnx-parser_test")
    model.opset_import[0].version = 16
    onnx.save(model, "./test_grid_sample_padding_mode_border_case.onnx")
    onnx.checker.check_model(model)


def make_grid_sample_padding_mode_reflection():
    node = helper.make_node('GridSample',
                            inputs=['X', 'Grid'],
                            outputs=['Y'],
                            mode='bilinear',
                            padding_mode='reflection',
                            align_corners=0,
                            name='GridSample')
    graph = helper.make_graph(
        nodes=[node],
        name="test_grid_sample_padding_mode_reflection_case",
        inputs=[helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [1, 1, 4, 4]),
                helper.make_tensor_value_info("Grid", onnx.TensorProto.FLOAT, [1, 6, 6, 2])],
        outputs=[helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [1, 1, 6, 6])],
    )

    model = helper.make_model(graph, producer_name="onnx-parser_test")
    model.opset_import[0].version = 16
    onnx.save(model, "./test_grid_sample_padding_mode_reflection_case.onnx")
    onnx.checker.check_model(model)


def make_grid_sample_3d_16_success():
    node = helper.make_node('GridSample3D',
                            inputs=['X', 'Grid'],
                            outputs=['Y'],
                            mode='bilinear',
                            padding_mode='zeros',
                            align_corners=0,
                            name='GridSample3D')
    graph = helper.make_graph(
        nodes=[node],
        name="test_grid_sample_3d_16_success_case",
        inputs=[helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [2, 1, 1, 3, 3]),
                helper.make_tensor_value_info("Grid", onnx.TensorProto.FLOAT, [2, 1, 2, 2, 3])],
        outputs=[helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [2, 1, 1, 2, 2])],
        )

    model = helper.make_model(graph, producer_name="onnx-parser_test")
    model.opset_import[0].version = 16
    current_path = os.path.abspath(__file__)
    idx = current_path.rfind('/')
    current_path = current_path[:idx]
    onnx.save(model, current_path + "/test_grid_sample_3d_16_success_case.onnx")


def make_grid_sample_3d_17_success():
    node = helper.make_node('GridSample3D',
                            inputs=['X', 'Grid'],
                            outputs=['Y'],
                            mode='bilinear',
                            padding_mode='zeros',
                            align_corners=0,
                            name='GridSample3D')
    graph = helper.make_graph(
        nodes=[node],
        name="test_grid_sample_3d_17_success_case",
        inputs=[helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [2, 1, 1, 3, 3]),
        helper.make_tensor_value_info("Grid", onnx.TensorProto.FLOAT, [2, 1, 2, 2, 3])],
        outputs=[helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [2, 1, 1, 2, 2])],
        )

    model = helper.make_model(graph, producer_name="onnx-parser_test")
    model.opset_import[0].version = 17
    current_path = os.path.abspath(__file__)
    idx = current_path.rfind('/')
    current_path = current_path[:idx]
    onnx.save(model, current_path + "/test_grid_sample_3d_17_success_case.onnx")

def make_grid_sample_3d_18_success():
    node = helper.make_node('GridSample3D',
                            inputs=['X', 'Grid'],
                            outputs=['Y'],
                            mode='bilinear',
                            padding_mode='zeros',
                            align_corners=0,
                            name='GridSample3D')
    graph = helper.make_graph(
        nodes=[node],
        name="test_grid_sample_3d_18_success_case",
        inputs=[helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [2, 1, 1, 3, 3]),
        helper.make_tensor_value_info("Grid", onnx.TensorProto.FLOAT, [2, 1, 2, 2, 3])],
        outputs=[helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [2, 1, 1, 2, 2])],
        )

    model = helper.make_model(graph, producer_name="onnx-parser_test")
    model.opset_import[0].version = 18
    current_path = os.path.abspath(__file__)
    idx = current_path.rfind('/')
    current_path = current_path[:idx]
    onnx.save(model, current_path + "/test_grid_sample_3d_18_success_case.onnx")

if __name__ == '__main__':
    make_grid_sample_success()
    make_grid_sample_default_mode()
    make_grid_sample_default_align_corners()
    make_grid_sample_default_padding_mode()
    make_grid_sample_extrema_align_corners_left()
    make_grid_sample_extrema_align_corners_right()
    make_grid_sample_mode_bicubic()
    make_grid_sample_mode_nearest()
    make_grid_sample_padding_mode_border()
    make_grid_sample_padding_mode_reflection()
    make_grid_sample_3d_16_success()
    make_grid_sample_3d_17_success()
    make_grid_sample_3d_18_success()
