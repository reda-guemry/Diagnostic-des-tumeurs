from diagnostic_des_tumeurs.yolo.helpers.annotations import parse_yolo_label


def test_parse_valid_label(tmp_path):
    label = tmp_path / "a.txt"
    label.write_text("0 0.5 0.5 0.2 0.2\n1 0.4 0.4 0.1 0.1\n", encoding="utf-8")

    boxes, errors = parse_yolo_label(label, num_classes=4)

    assert errors == []
    assert [box[0] for box in boxes] == [0, 1]


def test_parse_rejects_out_of_range_class(tmp_path):
    label = tmp_path / "a.txt"
    label.write_text("9 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    boxes, errors = parse_yolo_label(label, num_classes=4)

    assert boxes == []
    assert errors


def test_empty_label_is_a_valid_negative(tmp_path):
    label = tmp_path / "a.txt"
    label.write_text("", encoding="utf-8")

    boxes, errors = parse_yolo_label(label, num_classes=4)

    assert boxes == []
    assert errors == []
