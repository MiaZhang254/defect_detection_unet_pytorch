import os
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

OUT_DIR = f"./results/{DEFECT_TYPE}/val_pred"


def calc_metrics(y_true, y_pred_bin, eps=1e-7):
    y_true = y_true.astype(np.uint8)
    y_pred_bin = y_pred_bin.astype(np.uint8)

    tp = np.sum((y_true == 1) & (y_pred_bin == 1))
    fp = np.sum((y_true == 0) & (y_pred_bin == 1))
    fn = np.sum((y_true == 1) & (y_pred_bin == 0))
    tn = np.sum((y_true == 0) & (y_pred_bin == 0))

    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
    dice = (2 * tp + eps) / (2 * tp + fp + fn + eps)
    acc = (tp + tn + eps) / (tp + tn + fp + fn + eps)

    return {
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "Accuracy": float(acc),
        "Precision": float(precision),
        "Recall": float(recall),
        "IoU": float(iou),
        "Dice": float(dice),
    }


def save_predictions(x_val, y_true, y_prob, names, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    for i, name in enumerate(names):
        img_bgr = cv2.cvtColor((x_val[i] * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

        gt = (y_true[i, :, :, 0] * 255).astype(np.uint8)
        pred = (y_prob[i, :, :, 0] > THRESH).astype(np.uint8) * 255

        cv2.imwrite(os.path.join(out_dir, f"{name}_img.png"), img_bgr)
        cv2.imwrite(os.path.join(out_dir, f"{name}_gt.png"), gt)
        cv2.imwrite(os.path.join(out_dir, f"{name}_pred.png"), pred)


def main():
    print(f"Using device: {DEVICE}")
    print(f"Defect type: {DEFECT_TYPE}")

    # 加载数据
    all_items = load_dataset(DATASET_DIR, DEFECT_TYPE, IMG_H, IMG_W)
    if len(all_items) == 0:
        print(f"错误：在 {DATASET_DIR} 下未找到 {DEFECT_TYPE} 数据")
        return

    x_val = np.array([img for img, _, _ in all_items], dtype=np.float32)
    y_val = np.array([mask for _, mask, _ in all_items], dtype=np.float32)
    names = [name for _, _, name in all_items]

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

    # NCHW -> NHWC (与 Keras 评估逻辑兼容)
    y_prob = y_prob_t.cpu().numpy().transpose(0, 2, 3, 1)  # (N, H, W, 1)

    # 1) 近似 evaluate（仅 loss）
    from torch.nn import BCELoss
    y_val_t = torch.from_numpy(y_val).permute(0, 3, 1, 2).float().to(DEVICE)
    with torch.no_grad():
        loss_val = BCELoss()(y_prob_t, y_val_t).item()
    print("\n近似 evaluate 结果：")
    print("loss =", loss_val)

    # 2) 分割指标
    y_pred = (y_prob > THRESH).astype(np.uint8)
    y_true = (y_val > 0.5).astype(np.uint8)

    metrics = calc_metrics(y_true, y_pred)
    print("\n分割指标：")
    for k, v in metrics.items():
        print(f"{k}: {v}")

    # 3) 保存预测结果
    save_predictions(x_val, y_val, y_prob, names, OUT_DIR)
    print(f"\n预测结果已保存到 {OUT_DIR}/")


if __name__ == "__main__":
    main()
