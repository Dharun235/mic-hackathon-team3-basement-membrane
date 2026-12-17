import numpy as np

from review import IGNORE, review_labels


def test_review_labels(tmp_path):
    boxes = tmp_path / "boxes.csv"
    boxes.write_text(
        "image,box_id,type,x0,y0,x1,y1,reason\n"
        "a,R1,not_membrane,0,0,60,60,\n"
        "a,G1,ignore,300,0,400,400,\n"
        "b,R1,not_membrane,0,0,400,400,\n"
    )
    mask = np.zeros((400, 400), bool)
    mask[50:70, 50:350] = True  # a good line: its corner is in R1 and its end is in G1
    mask[10:20, 10:40] = True  # a wrong mark in R1
    labels = review_labels(mask, "a", boxes)
    assert (labels[10:20, 10:40] == 0).all()
    assert (labels[60:70, 60:300] == 1).all()
    assert (labels[50:60, 50:60] == IGNORE).all()
    assert (labels[:, 300:] == IGNORE).all()
    assert (labels[~mask] == IGNORE).all()
