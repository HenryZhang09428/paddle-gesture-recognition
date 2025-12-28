import numpy as np
from PIL import Image
import paddle
from paddle.vision.transforms import Compose, Resize, Transpose, Normalize
import cv2
from Train import MyLeNet

def load_image(path):
    transform = Compose([
        Resize(size=(32, 32)),
        Transpose(),  # HWC -> CHW
        Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    img = Image.open(path).convert('RGB')
    return transform(img)

def predict_image(model_path, image_path):
    # 加载模型
    model = MyLeNet()
    model_state = paddle.load(model_path)
    model.load_dict(model_state)
    model.eval()
    
    # 预处理图像
    img = load_image(image_path)
    img = img[np.newaxis, ...]  # 增加batch维度
    
    # 预测
    with paddle.no_grad():
        result = model(paddle.to_tensor(img))
    
    # 获取预测类别
    pred_class = np.argmax(result.numpy())  # 这行是新增的，定义pred_class
    
    # 显示结果
    img_display = cv2.imread(image_path)
    # 设置固定显示尺寸
    img_display = cv2.resize(img_display, (400, 400))  # 调整为400x400大小
    
    cv2.putText(img_display, f"Pred: {pred_class}", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow("Gesture Recognition", img_display)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    return pred_class  # 返回预测类别

if __name__ == '__main__':
    model_path = 'MyLeNet.pdparams'
    image_path = 'test/1.jpg'
    prediction = predict_image(model_path, image_path)
    print(f"Predicted class: {prediction}")