import os
import subprocess
from pathlib import Path


def train_yolov5n():
    """
    使用 YOLOv5n 训练火焰/烟雾检测模型
    """

    # YOLOv5 工程路径
    yolov5_dir = Path("fire_yolov5_project/yolov5")

    # 数据集配置文件
    data_yaml = Path("fire_yolov5_project/fire_smoke_dataset/data.yaml")

    # 预训练权重
    weights = "yolov5n.pt"

    # 输入尺寸
    img_size = 320

    # batch size
    batch_size = 16

    # 训练轮数
    epochs = 100

    # 实验名称
    project_name = "runs/train"
    exp_name = "fire_smoke_yolov5n_320"

    if not yolov5_dir.exists():
        raise FileNotFoundError("未找到 yolov5 文件夹，请先 git clone YOLOv5 仓库")

    if not data_yaml.exists():
        raise FileNotFoundError("未找到 data.yaml，请检查数据集路径")

    cmd = [
        "python",
        str(yolov5_dir / "train.py"),
        "--img", str(img_size),
        "--batch", str(batch_size),
        "--epochs", str(epochs),
        "--data", str(data_yaml),
        "--weights", weights,
        "--project", project_name,
        "--name", exp_name,
        "--exist-ok"
    ]

    print("开始训练 YOLOv5n...")
    print("执行命令：")
    print(" ".join(cmd))

    subprocess.run(cmd, check=True)

    print("\n训练完成！")
    print(f"训练结果保存在：{project_name}/{exp_name}")
    print(f"最优权重路径：{project_name}/{exp_name}/weights/best.pt")


if __name__ == "__main__":
    train_yolov5n()