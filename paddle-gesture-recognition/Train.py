import os
import numpy as np
from PIL import Image
import paddle
from paddle.vision.transforms import Compose, Resize, RandomRotation, RandomHorizontalFlip, Transpose, Normalize
from paddle.vision.transforms import ColorJitter
from multiprocessing import cpu_count
from paddle.nn import Conv2D, MaxPool2D, Linear, Dropout
from paddle.nn.functional import cross_entropy
import paddle.optimizer as optim
from paddle.io import Dataset, DataLoader
from paddle.metric import Accuracy

def makeListFile(data_path):
    """生成训练和测试列表文件"""
    character_folders = os.listdir(data_path)
    if os.path.exists('./train_data.list'):
        os.remove('./train_data.list')
    if os.path.exists('./test_data.list'):
        os.remove('./test_data.list')

    for character_folder in character_folders:
        with open('./train_data.list', 'a') as f_train, \
             open('./test_data.list', 'a') as f_test:
            character_imgs = os.listdir(os.path.join(data_path, character_folder))
            count = 0
            for img in character_imgs:
                if count % 10 == 0:  # 10%作为测试集
                    f_test.write(f"{os.path.join(data_path, character_folder, img)}\t{character_folder}\n")
                else:
                    f_train.write(f"{os.path.join(data_path, character_folder, img)}\t{character_folder}\n")
                count += 1
    print('数据列表已生成')

class CustomDataset(Dataset):
    """增强版数据集类，支持数据增强"""
    def __init__(self, data_list_path, is_train=True):
        super().__init__()
        self.data_list = []
        with open(data_list_path, 'r') as f:
            for line in f:
                img_path, label = line.strip().split('\t')
                self.data_list.append((img_path, int(label)))
        
        # 增强的数据预处理
        if is_train:
            self.transform = Compose([
                Resize(size=(48, 48)),  # 提高输入分辨率
                RandomRotation(15),     # 随机旋转
                RandomHorizontalFlip(), # 水平翻转
                ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),  # 颜色抖动
                Transpose(),            # HWC -> CHW
                Normalize(mean=[0.5]*3, std=[0.5]*3)
            ])
        else:
            self.transform = Compose([
                Resize(size=(48, 48)),
                Transpose(),
                Normalize(mean=[0.5]*3, std=[0.5]*3)
            ])
    
    def __getitem__(self, idx):
        img_path, label = self.data_list[idx]
        try:
            img = Image.open(img_path).convert('RGB')
            return self.transform(img), label
        except Exception as e:
            print(f"加载图片 {img_path} 出错: {str(e)}")
            return paddle.zeros([3, 48, 48]), 0  # 返回空数据
    
    def __len__(self):
        return len(self.data_list)

class ImprovedLeNet(paddle.nn.Layer):
    """改进的LeNet网络结构"""
    def __init__(self):
        super().__init__()
        self.features = paddle.nn.Sequential(
            Conv2D(3, 32, 3, padding=1),  # 第一层增加通道数
            paddle.nn.ReLU(),
            MaxPool2D(2, 2),
            Conv2D(32, 64, 3, padding=1),
            paddle.nn.ReLU(),
            MaxPool2D(2, 2),
            Conv2D(64, 128, 3, padding=1),
            paddle.nn.ReLU()
        )
        self.classifier = paddle.nn.Sequential(
            Linear(128 * 12 * 12, 512),  # 调整全连接层大小
            paddle.nn.ReLU(),
            Dropout(0.5),           # 添加Dropout防止过拟合
            Linear(512, 10)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = paddle.flatten(x, 1)
        x = self.classifier(x)
        return x

if __name__ == '__main__':
    # 数据准备
    data_path = './Dataset'
    makeListFile(data_path)

    # 创建数据集 - 训练集使用数据增强
    train_dataset = CustomDataset('./train_data.list', is_train=True)
    test_dataset = CustomDataset('./test_data.list', is_train=False)

    # 创建数据加载器 
    train_loader = DataLoader(
        train_dataset, 
        batch_size=32, 
        shuffle=True, 
        num_workers=cpu_count()
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=32, 
        shuffle=False, 
        num_workers=cpu_count()
    )

    # 创建改进版模型
    model = ImprovedLeNet()
    
    # 定义优化器
    optimizer = optim.AdamW(
        learning_rate=0.001,
        parameters=model.parameters(),
        weight_decay=0.001  # 直接传入数值
    )
    
    # 定义损失函数
    loss_fn = cross_entropy
    
    # 定义评估指标
    metric = Accuracy()
    
    # 训练参数
    epochs = 50
    best_acc = 0.0

    # 训练循环
    for epoch in range(epochs):
        model.train()
        for batch_id, (images, labels) in enumerate(train_loader):
            # 跳过无效数据
            if images.shape[0] == 0:
                continue
                
            # 前向计算
            predicts = model(images)
            loss = loss_fn(predicts, labels)
            
            # 反向传播
            loss.backward()
            optimizer.step()
            optimizer.clear_grad()
            
            # 计算准确率
            correct = metric.compute(predicts, labels)
            metric.update(correct)
            
            if batch_id % 50 == 0:
                acc = metric.accumulate()
                print(f"Epoch: {epoch:03d}, Batch: {batch_id:04d}, "
                      f"Loss: {loss.numpy().item():.4f}, Accuracy: {acc:.4f}")
                metric.reset()
        
        # 每个epoch结束后在测试集上验证
        model.eval()
        metric.reset()
        for images, labels in test_loader:
            predicts = model(images)
            metric.update(metric.compute(predicts, labels))
        
        test_acc = metric.accumulate()
        print(f"Epoch: {epoch:03d}, Test Accuracy: {test_acc:.4f}")
        
        # 保存最佳模型
        if test_acc > best_acc:
            best_acc = test_acc
            paddle.save(model.state_dict(), 'Best_Model.pdparams')
            print(f"保存新的最佳模型，准确率: {best_acc:.4f}")
    
    print(f"训练完成，最佳测试准确率: {best_acc:.4f}")