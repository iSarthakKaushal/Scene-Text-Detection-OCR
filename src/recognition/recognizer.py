from paddleocr import PaddleOCR

class TextRecognizer:

    def __init__(self):

        self.model = PaddleOCR(
            use_angle_cls=True,
            lang='en',
            use_gpu=True,
            det=False,
            rec=True
        )

    def recognize(self, image_path):

        result = self.model.ocr(image_path)

        texts = []

        for line in result:
            for word in line:
                texts.append(word[1][0])

        return texts