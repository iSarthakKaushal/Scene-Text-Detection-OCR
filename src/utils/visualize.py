import cv2
import numpy as np

def draw_boxes(image_path, boxes, save_path):

    image = cv2.imread(image_path)

    for box in boxes:

        pts = np.array(box).astype(int)

        cv2.polylines(
            image,
            [pts],
            True,
            (0,255,0),
            2
        )

    cv2.imwrite(save_path, image)