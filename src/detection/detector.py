from paddleocr import PaddleOCR

class TextDetector:

    def __init__(self):
        self.model = PaddleOCR(
            use_angle_cls=True,
            lang='en',
            use_gpu=True,
            det=True,
            rec=False
        )

    def detect(self, image_path):

        result = self.model.ocr(image_path)

        boxes = []

        for line in result:
            for word in line:
                boxes.append(word[0])

        return boxes