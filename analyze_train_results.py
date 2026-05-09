import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import shutil


def clean_columns(df):
    """
    YOLOv5 的 results.csv 有些列名可能带空格，需要清理
    """
    df.columns = [c.strip() for c in df.columns]
    return df


def plot_loss_curves(results_csv, save_dir):
    """
    绘制训练损失函数曲线和验证损失函数曲线
    """

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(results_csv)
    df = clean_columns(df)

    epochs = df["epoch"]

    # -------------------------
    # 1. 训练损失曲线
    # -------------------------
    plt.figure(figsize=(10, 6))

    if "train/box_loss" in df.columns:
        plt.plot(epochs, df["train/box_loss"], label="train box loss")

    if "train/obj_loss" in df.columns:
        plt.plot(epochs, df["train/obj_loss"], label="train obj loss")

    if "train/cls_loss" in df.columns:
        plt.plot(epochs, df["train/cls_loss"], label="train cls loss")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss Curves")
    plt.legend()
    plt.grid(True)
    plt.savefig(save_dir / "train_loss_curve.png", dpi=300)
    plt.close()

    # -------------------------
    # 2. 验证损失曲线
    # -------------------------
    plt.figure(figsize=(10, 6))

    if "val/box_loss" in df.columns:
        plt.plot(epochs, df["val/box_loss"], label="val box loss")

    if "val/obj_loss" in df.columns:
        plt.plot(epochs, df["val/obj_loss"], label="val obj loss")

    if "val/cls_loss" in df.columns:
        plt.plot(epochs, df["val/cls_loss"], label="val cls loss")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Validation Loss Curves")
    plt.legend()
    plt.grid(True)
    plt.savefig(save_dir / "val_loss_curve.png", dpi=300)
    plt.close()

    # -------------------------
    # 3. mAP 曲线
    # -------------------------
    plt.figure(figsize=(10, 6))

    if "metrics/mAP_0.5" in df.columns:
        plt.plot(epochs, df["metrics/mAP_0.5"], label="mAP@0.5")

    if "metrics/mAP_0.5:0.95" in df.columns:
        plt.plot(epochs, df["metrics/mAP_0.5:0.95"], label="mAP@0.5:0.95")

    plt.xlabel("Epoch")
    plt.ylabel("mAP")
    plt.title("mAP Curves")
    plt.legend()
    plt.grid(True)
    plt.savefig(save_dir / "map_curve.png", dpi=300)
    plt.close()

    # -------------------------
    # 4. Precision / Recall 曲线
    # -------------------------
    plt.figure(figsize=(10, 6))

    if "metrics/precision" in df.columns:
        plt.plot(epochs, df["metrics/precision"], label="Precision")

    if "metrics/recall" in df.columns:
        plt.plot(epochs, df["metrics/recall"], label="Recall")

    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.title("Precision and Recall Curves")
    plt.legend()
    plt.grid(True)
    plt.savefig(save_dir / "precision_recall_curve.png", dpi=300)
    plt.close()

    print("损失函数和评价指标曲线绘制完成")


def copy_confusion_matrix(train_dir, save_dir):
    """
    复制 YOLOv5 自动生成的混淆矩阵
    """

    train_dir = Path(train_dir)
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    src = train_dir / "confusion_matrix.png"
    dst = save_dir / "confusion_matrix.png"

    if src.exists():
        shutil.copy(src, dst)
        print(f"混淆矩阵已复制到：{dst}")
    else:
        print("未找到 confusion_matrix.png")
        print("可以先执行 YOLOv5 val.py 生成混淆矩阵")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train_dir",
        type=str,
        default="yolov5/runs/train/fire_smoke_yolov5n_320",
        help="YOLOv5 训练结果目录"
    )

    parser.add_argument(
        "--save_dir",
        type=str,
        default="analysis_result",
        help="分析结果保存目录"
    )

    args = parser.parse_args()

    train_dir = Path(args.train_dir)
    results_csv = train_dir / "results.csv"

    if not results_csv.exists():
        raise FileNotFoundError(f"未找到 results.csv：{results_csv}")

    plot_loss_curves(results_csv, args.save_dir)
    copy_confusion_matrix(train_dir, args.save_dir)

    print("\n分析完成！")
    print(f"结果保存在：{args.save_dir}")


if __name__ == "__main__":
    main()