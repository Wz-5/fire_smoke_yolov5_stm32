# Fire and Smoke Detection Based on YOLOv5n

本项目基于 YOLOv5n 实现火焰/烟雾目标检测，用于嵌入式智能消防系统的前期视觉识别验证。

## 功能

- 使用 YOLOv5n 训练火焰/烟雾检测模型
- 提取图片中的检测参数
- 输出类别、置信度、目标框、中心点、面积占比和风险等级
- 绘制训练损失曲线
- 生成混淆矩阵，用于判断模型准确性

## 项目结构

```text
.
├── train_fire_yolov5n.py
├── extract_image_params.py
├── analyze_train_results.py
├── dataset_config/
│   └── data.yaml
├── .gitignore
└── README.md
