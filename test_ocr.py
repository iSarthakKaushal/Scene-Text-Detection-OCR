from paddleocr import PaddleOCR

ocr = PaddleOCR(use_angle_cls=True, lang="en", use_gpu=True)

result = ocr.ocr("data/test/img_10.jpg")

print(result)