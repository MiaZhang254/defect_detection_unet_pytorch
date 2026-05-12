import os
import random
import cv2
import numpy as np
import torch

from train_unet import (
    ResNet34UNet,
    load_dataset,
    DEVICE,
    IMG_H,
    IMG_W,
)

# =========================
# 配置
# =========================
DEFECT_TYPE = "bubble"  # bubble / burr
WEIGHT_PATH = f"./results/{DEFECT_TYPE}/unet_resnet34_best.pth"
DATASET_DIR = r"../dataset"

THRESH = 0.5

# 图像级判定阈值
MIN_PRED_AREA = 20
MIN_OVERLAP_AREA = 1

OUT_DIR = f"./results/{DEFECT_TYPE}/val_pred"


def largest_component_area(bin_img):
    """返回最大连通域面积，避免几个散点被算成检出"""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        bin_img, connectivity=8
    )
    if num_labels <= 1:
        return 0
    areas = stats[1:, cv2.CC_STAT_AREA]
    return int(np.max(areas))


def classify_one_image(gt, pred_bin, min_pred_area=20, min_overlap_area=1):
    gt = (gt > 0).astype(np.uint8)
    pred_bin = (pred_bin > 0).astype(np.uint8)

    gt_area = int(gt.sum())
    pred_area = int(pred_bin.sum())
    overlap_area = int((gt & pred_bin).sum())
    pred_largest = largest_component_area(pred_bin)

    gt_has_defect = gt_area > 0
    pred_has_defect = pred_largest >= min_pred_area

    if gt_has_defect and pred_has_defect:
        if overlap_area >= min_overlap_area:
            status = "检出"
        else:
            status = "漏检"
    elif gt_has_defect and (not pred_has_defect):
        status = "漏检"
    elif (not gt_has_defect) and pred_has_defect:
        status = "误检"
    else:
        status = "正确拒识"

    info = {
        "gt_area": gt_area,
        "pred_area": pred_area,
        "overlap_area": overlap_area,
        "pred_largest_area": pred_largest,
    }
    return status, info


def save_predictions(x_val, y_true, y_prob, names, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    for i, name in enumerate(names):
        img_bgr = cv2.cvtColor((x_val[i] * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

        if y_true.ndim == 4:
            gt = (y_true[i, :, :, 0] * 255).astype(np.uint8)
        else:
            gt = (y_true[i] * 255).astype(np.uint8)

        if y_prob.ndim == 4:
            pred = (y_prob[i, :, :, 0] > THRESH).astype(np.uint8) * 255
        else:
            pred = (y_prob[i] > THRESH).astype(np.uint8) * 255

        cv2.imwrite(os.path.join(out_dir, f"{name}_img.png"), img_bgr)
        cv2.imwrite(os.path.join(out_dir, f"{name}_gt.png"), gt)
        cv2.imwrite(os.path.join(out_dir, f"{name}_pred.png"), pred)


def main():
    print(f"Using device: {DEVICE}")
    print(f"Defect type: {DEFECT_TYPE}")

    # 加载数据（使用与训练一致的加载函数）
    all_items = load_dataset(DATASET_DIR, DEFECT_TYPE, IMG_H, IMG_W)
    if len(all_items) == 0:
        print(f"错误：在 {DATASET_DIR} 下未找到 {DEFECT_TYPE} 数据")
        return

    # 所有数据作为验证集（不打乱，保持可复现）
    x_val = np.array([img for img, _, _ in all_items], dtype=np.float32)
    y_val_4d = np.array([mask for _, mask, _ in all_items], dtype=np.float32)
    names = [name for _, _, name in all_items]

    # image级评估需要 (H, W) 的 mask → squeeze 掉通道维
    y_val = y_val_4d[:, :, :, 0]  # (N, H, W)
    y_val_uint8 = (y_val > 0).astype(np.uint8)

    print("x_val:", x_val.shape)
    print("y_val:", y_val.shape)

    # 加载模型
    model = ResNet34UNet(n_classes=1, pretrained=False).to(DEVICE)
    model.load_state_dict(torch.load(WEIGHT_PATH, map_location=DEVICE))
    model.eval()

    # NHWC -> NCHW
    x_val_t = torch.from_numpy(x_val).permute(0, 3, 1, 2).float().to(DEVICE)

    with torch.no_grad():
        y_prob_t = model(x_val_t)  # (N, 1, H, W)

    y_prob = y_prob_t.cpu().numpy()[:, 0, :, :]  # (N, H, W)
    y_pred = (y_prob > THRESH).astype(np.uint8)

    detect_count = 0
    miss_count = 0
    false_alarm_count = 0
    correct_reject_count = 0

    print("\n逐张结果：")
    for i, name in enumerate(names):
        gt = y_val_uint8[i]
        pred = y_pred[i]

        status, info = classify_one_image(
            gt=gt,
            pred_bin=pred,
            min_pred_area=MIN_PRED_AREA,
            min_overlap_area=MIN_OVERLAP_AREA,
        )

        if status == "检出":
            detect_count += 1
        elif status == "漏检":
            miss_count += 1
        elif status == "误检":
            false_alarm_count += 1
        elif status == "正确拒识":
            correct_reject_count += 1

        print(
            f"{name}: {status} | "
            f"gt_area={info['gt_area']}, "
            f"pred_area={info['pred_area']}, "
            f"overlap={info['overlap_area']}, "
            f"pred_largest={info['pred_largest_area']}"
        )

    total = len(names)
    gt_positive = int(np.sum([1 for gt in y_val_uint8 if gt.sum() > 0]))
    gt_negative = total - gt_positive

    print("\n====== 图像级统计 ======")
    print(f"总图像数: {total}")
    print(f"真值有缺陷图像数: {gt_positive}")
    print(f"真值无缺陷图像数: {gt_negative}")
    print(f"检出: {detect_count}")
    print(f"漏检: {miss_count}")
    print(f"误检: {false_alarm_count}")
    print(f"正确拒识: {correct_reject_count}")

    img_recall = detect_count / gt_positive if gt_positive > 0 else 0.0
    img_false_alarm_rate = (
        false_alarm_count / gt_negative if gt_negative > 0 else 0.0
    )
    img_accuracy = (
        (detect_count + correct_reject_count) / total if total > 0 else 0.0
    )

    print("\n====== 图像级指标 ======")
    print(f"图像级检出率 Recall: {img_recall:.4f}")
    print(f"图像级误检率 FAR: {img_false_alarm_rate:.4f}")
    print(f"图像级准确率 Accuracy: {img_accuracy:.4f}")

    save_predictions(x_val, y_val, y_prob, names, OUT_DIR)
    print(f"\n预测结果已保存到 {OUT_DIR}/")


if __name__ == "__main__":
    main()
