import argparse
import json
from pathlib import Path

import cv2
import torch


CLASS_NAMES = {
    0: "smoke",
    1: "fire"
}


def calculate_risk(class_id, confidence, area_ratio):
    """
    根据类别、置信度和目标面积占比计算风险等级。

    risk = 0：无风险
    risk = 1：低风险
    risk = 2：中风险
    risk = 3：高风险
    """

    if confidence < 0.35:
        return 0

    # 火焰目标
    if class_id == 1:
        if confidence >= 0.75 or area_ratio >= 0.08:
            return 3
        elif confidence >= 0.55 or area_ratio >= 0.04:
            return 2
        else:
            return 1

    # 烟雾目标
    elif class_id == 0:
        if confidence >= 0.80 and area_ratio >= 0.10:
            return 3
        elif confidence >= 0.60 or area_ratio >= 0.06:
            return 2
        else:
            return 1

    return 0


def extract_params(model, image_path, img_size=320, conf_thres=0.35):
    """
    使用 YOLOv5 提取图片中的检测参数
    """

    image_path = str(image_path)

    img = cv2.imread(image_path)

    if img is None:
        raise FileNotFoundError(f"无法读取图片：{image_path}")

    img_h, img_w = img.shape[:2]

    results = model(img, size=img_size)

    detections = results.xyxy[0].cpu().numpy()

    targets = []

    for det in detections:
        x1, y1, x2, y2, conf, cls_id = det

        conf = float(conf)
        cls_id = int(cls_id)

        if conf < conf_thres:
            continue

        box_w = x2 - x1
        box_h = y2 - y1

        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0

        cx_norm = cx / img_w
        cy_norm = cy / img_h
        w_norm = box_w / img_w
        h_norm = box_h / img_h

        area_ratio = w_norm * h_norm

        risk = calculate_risk(cls_id, conf, area_ratio)

        target = {
            "class_id": cls_id,
            "class_name": CLASS_NAMES.get(cls_id, "unknown"),
            "confidence": round(conf, 4),

            "bbox_pixel": {
                "x1": int(x1),
                "y1": int(y1),
                "x2": int(x2),
                "y2": int(y2),
                "center_x": int(cx),
                "center_y": int(cy),
                "width": int(box_w),
                "height": int(box_h)
            },

            "bbox_normalized": {
                "center_x": round(cx_norm, 4),
                "center_y": round(cy_norm, 4),
                "width": round(w_norm, 4),
                "height": round(h_norm, 4),
                "area_ratio": round(area_ratio, 4)
            },

            "risk_level": risk
        }

        targets.append(target)

    targets.sort(key=lambda x: (x["risk_level"], x["confidence"]), reverse=True)

    result = {
        "image_path": image_path,
        "image_width": img_w,
        "image_height": img_h,
        "target_count": len(targets),
        "targets": targets
    }

    return result


def draw_result(image_path, result, save_path):
    """
    绘制检测框并保存图片
    """

    img = cv2.imread(str(image_path))

    for target in result["targets"]:
        box = target["bbox_pixel"]
        class_name = target["class_name"]
        conf = target["confidence"]
        risk = target["risk_level"]

        x1 = box["x1"]
        y1 = box["y1"]
        x2 = box["x2"]
        y2 = box["y2"]

        label = f"{class_name} {conf:.2f} risk:{risk}"

        if class_name == "fire":
            color = (0, 0, 255)
        elif class_name == "smoke":
            color = (255, 0, 0)
        else:
            color = (0, 255, 255)

        cv2.rectangle(
            img,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        cv2.putText(
            img,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

    cv2.imwrite(str(save_path), img)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--weights", type=str, required=True, help="训练好的 YOLOv5 权重，例如 best.pt")
    parser.add_argument("--source", type=str, required=True, help="输入图片路径")
    parser.add_argument("--yolov5_dir", type=str, default="yolov5", help="YOLOv5 本地目录")
    parser.add_argument("--imgsz", type=int, default=320, help="推理输入尺寸")
    parser.add_argument("--conf", type=float, default=0.35, help="置信度阈值")
    parser.add_argument("--save_json", type=str, default="detect_result.json", help="保存检测参数")
    parser.add_argument("--save_img", type=str, default="detect_result.jpg", help="保存检测图片")

    args = parser.parse_args()

    model = torch.hub.load(
        args.yolov5_dir,
        "custom",
        path=args.weights,
        source="local"
    )

    model.conf = args.conf

    result = extract_params(
        model=model,
        image_path=args.source,
        img_size=args.imgsz,
        conf_thres=args.conf
    )

    print(json.dumps(result, indent=4, ensure_ascii=False))

    with open(args.save_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=4, ensure_ascii=False)

    draw_result(
        image_path=args.source,
        result=result,
        save_path=args.save_img
    )

    print("\n参数提取完成！")
    print(f"检测参数保存到：{args.save_json}")
    print(f"检测结果图片保存到：{args.save_img}")


if __name__ == "__main__":
    main()