from bornova.preprocess.yolo_lines import clip_box, reading_order


def test_reading_order_top_to_bottom():
    boxes = [(0, 200, 100, 240), (0, 10, 100, 50), (0, 100, 100, 140)]
    assert reading_order(boxes) == [(0, 10, 100, 50), (0, 100, 100, 140), (0, 200, 100, 240)]


def test_clip_box_keeps_inside_image():
    assert clip_box((-5, -3, 120, 90), 100, 80) == (0, 0, 100, 80)


def test_module_imports_without_ultralytics():
    # the detector class must not import ultralytics until it is created
    import bornova.preprocess.yolo_lines as m
    assert hasattr(m, "YoloLineDetector")
