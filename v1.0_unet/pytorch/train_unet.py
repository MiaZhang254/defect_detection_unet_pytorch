import os
import glob
import random
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import torchvision.models as models
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =========================
# 1) 路径配置
# =========================
# 实际数据集结构：dataset/0001/{bubble,b,7urr}_test.jpg + *_mask.png
DATASET_DIR = r"../dataset"   # 数据集根目录（相对于 pytorch/）
DEFECT_TYPE = "burr"        # 缺陷类型：bubble / burr
TRAIN_SPLIT = 0.8              # 训练集比例

IMG_H = 256
IMG_W = 256
BATCH_SIZE = 8
EPOCHS = 300
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================
# 2) 读取数据（适应 dataset/0001/{defect}_test.jpg + {defect}_mask.png 结构）
# =========================
def load_dataset(data_dir, defect_type="bubble", img_h=256, img_w=256):
    """从 numbered-folders 数据集加载指定缺陷类型的图片和 mask，返回 list of (img, mask, name)。"""
    items = []
    subdirs = sorted(glob.glob(os.path.join(data_dir, "*")))
    for subdir in subdirs:
        if not os.path.isdir(subdir):
            continue

        name = os.path.basename(subdir)
        img_path = os.path.join(subdir, f"{defect_type}_test.jpg")
        mask_path = os.path.join(subdir, f"{defect_type}_mask.png")

        if not os.path.exists(img_path) or not os.path.exists(mask_path):
            continue

        # 读原图
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (img_w, img_h), interpolation=cv2.INTER_AREA)
        img = img.astype(np.float32) / 255.0

        # 读 mask
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        mask = cv2.resize(mask, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
        mask = (mask > 127).astype(np.float32)
        mask = np.expand_dims(mask, axis=-1)  # (H, W) -> (H, W, 1)

        items.append((img, mask, name))

    return items


# =========================
# 3) U-Net with ResNet34 backbone
# =========================
class ResNet34UNet(nn.Module):
    """与 Keras segmentation_models Unet(backbone_name='resnet34') 结构一致

    Encoder: ResNet34 (ImageNet 预训练)
    Decoder: 5 个 upsampling block, 每个 block 内:
        UpSampling2D(bilinear) → Concat(skip) → Conv3x3+BN+ReLU → Conv3x3+BN+ReLU
    """

    def __init__(self, n_classes=1, pretrained=True):
        super().__init__()

        # ---- Encoder: ResNet34 ----
        resnet = models.resnet34(
            weights="IMAGENET1K_V1" if pretrained else None
        )

        self.enc_conv1 = resnet.conv1      # 7x7, 64, stride 2
        self.enc_bn1 = resnet.bn1
        self.enc_relu = resnet.relu
        self.enc_maxpool = resnet.maxpool  # stride 2

        self.enc_layer1 = resnet.layer1    # 3 BasicBlocks,  64ch,  H/4
        self.enc_layer2 = resnet.layer2    # 4 BasicBlocks, 128ch,  H/8
        self.enc_layer3 = resnet.layer3    # 6 BasicBlocks, 256ch, H/16
        self.enc_layer4 = resnet.layer4    # 3 BasicBlocks, 512ch, H/32

        # ---- Decoder ----
        # Block 0: 512(H/32) -> upsample -> concat skip3(256,H/16) -> 256
        self.up0 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv_up0_1 = nn.Conv2d(512 + 256, 256, 3, padding=1)
        self.bn_up0_1 = nn.BatchNorm2d(256)
        self.conv_up0_2 = nn.Conv2d(256, 256, 3, padding=1)
        self.bn_up0_2 = nn.BatchNorm2d(256)

        # Block 1: 256(H/16) -> upsample -> concat skip2(128,H/8) -> 128
        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv_up1_1 = nn.Conv2d(256 + 128, 128, 3, padding=1)
        self.bn_up1_1 = nn.BatchNorm2d(128)
        self.conv_up1_2 = nn.Conv2d(128, 128, 3, padding=1)
        self.bn_up1_2 = nn.BatchNorm2d(128)

        # Block 2: 128(H/8) -> upsample -> concat skip1(64,H/4) -> 64
        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv_up2_1 = nn.Conv2d(128 + 64, 64, 3, padding=1)
        self.bn_up2_1 = nn.BatchNorm2d(64)
        self.conv_up2_2 = nn.Conv2d(64, 64, 3, padding=1)
        self.bn_up2_2 = nn.BatchNorm2d(64)

        # Block 3: 64(H/4) -> upsample -> concat skip0(64,H/2) -> 32
        self.up3 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv_up3_1 = nn.Conv2d(64 + 64, 32, 3, padding=1)
        self.bn_up3_1 = nn.BatchNorm2d(32)
        self.conv_up3_2 = nn.Conv2d(32, 32, 3, padding=1)
        self.bn_up3_2 = nn.BatchNorm2d(32)

        # Block 4: 32(H/2) -> upsample -> (no skip) -> 16
        self.up4 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv_up4_1 = nn.Conv2d(32, 16, 3, padding=1)
        self.bn_up4_1 = nn.BatchNorm2d(16)
        self.conv_up4_2 = nn.Conv2d(16, 16, 3, padding=1)
        self.bn_up4_2 = nn.BatchNorm2d(16)

        # Final 1x1 conv to desired classes
        self.final_conv = nn.Conv2d(16, n_classes, 3, padding=1)

    def forward(self, x):
        # ---- Encoder ----
        x = self.enc_conv1(x)
        x = self.enc_bn1(x)
        x = self.enc_relu(x)
        skip0 = x  # 64ch, H/2
        x = self.enc_maxpool(x)  # H/4

        x = self.enc_layer1(x)
        skip1 = x  # 64ch, H/4
        x = self.enc_layer2(x)
        skip2 = x  # 128ch, H/8
        x = self.enc_layer3(x)
        skip3 = x  # 256ch, H/16
        x = self.enc_layer4(x)  # 512ch, H/32

        # ---- Decoder ----
        # Block 0 (skip: stage4)
        x = self.up0(x)
        if x.shape[2:] != skip3.shape[2:]:
            x = F.interpolate(x, size=skip3.shape[2:], mode="bilinear",
                              align_corners=False)
        x = torch.cat([x, skip3], dim=1)
        x = F.relu(self.bn_up0_1(self.conv_up0_1(x)))
        x = F.relu(self.bn_up0_2(self.conv_up0_2(x)))

        # Block 1 (skip: stage3)
        x = self.up1(x)
        if x.shape[2:] != skip2.shape[2:]:
            x = F.interpolate(x, size=skip2.shape[2:], mode="bilinear",
                              align_corners=False)
        x = torch.cat([x, skip2], dim=1)
        x = F.relu(self.bn_up1_1(self.conv_up1_1(x)))
        x = F.relu(self.bn_up1_2(self.conv_up1_2(x)))

        # Block 2 (skip: stage2)
        x = self.up2(x)
        if x.shape[2:] != skip1.shape[2:]:
            x = F.interpolate(x, size=skip1.shape[2:], mode="bilinear",
                              align_corners=False)
        x = torch.cat([x, skip1], dim=1)
        x = F.relu(self.bn_up2_1(self.conv_up2_1(x)))
        x = F.relu(self.bn_up2_2(self.conv_up2_2(x)))

        # Block 3 (skip: relu0)
        x = self.up3(x)
        if x.shape[2:] != skip0.shape[2:]:
            x = F.interpolate(x, size=skip0.shape[2:], mode="bilinear",
                              align_corners=False)
        x = torch.cat([x, skip0], dim=1)
        x = F.relu(self.bn_up3_1(self.conv_up3_1(x)))
        x = F.relu(self.bn_up3_2(self.conv_up3_2(x)))

        # Block 4 (no skip)
        x = self.up4(x)
        x = F.relu(self.bn_up4_1(self.conv_up4_1(x)))
        x = F.relu(self.bn_up4_2(self.conv_up4_2(x)))

        x = self.final_conv(x)
        x = torch.sigmoid(x)

        return x


# =========================
# 4) 评价指标函数
# =========================
THRESH = 0.5
MIN_PRED_AREA = 20
MIN_OVERLAP_AREA = 1


def calc_pixel_metrics(y_true, y_pred_bin, eps=1e-7):
    """像素级分割指标 (IoU, Dice, Precision, Recall, Accuracy)"""
    y_true = y_true.astype(np.uint8)
    y_pred_bin = y_pred_bin.astype(np.uint8)

    tp = np.sum((y_true == 1) & (y_pred_bin == 1))
    fp = np.sum((y_true == 0) & (y_pred_bin == 1))
    fn = np.sum((y_true == 1) & (y_pred_bin == 0))
    tn = np.sum((y_true == 0) & (y_pred_bin == 0))

    return {
        "IoU": (tp + eps) / (tp + fp + fn + eps),
        "Dice": (2 * tp + eps) / (2 * tp + fp + fn + eps),
        "Precision": (tp + eps) / (tp + fp + eps),
        "Recall": (tp + eps) / (tp + fn + eps),
        "Accuracy": (tp + tn + eps) / (tp + tn + fp + fn + eps),
    }


def largest_component_area(bin_img):
    """返回最大连通域面积"""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        bin_img, connectivity=8
    )
    if num_labels <= 1:
        return 0
    areas = stats[1:, cv2.CC_STAT_AREA]
    return int(np.max(areas))


def classify_one_image(gt, pred_bin, min_pred_area=20, min_overlap_area=1):
    """图像级判定：检出 / 漏检 / 误检 / 正确拒识"""
    gt = (gt > 0).astype(np.uint8)
    pred_bin = (pred_bin > 0).astype(np.uint8)

    gt_area = int(gt.sum())
    pred_largest = largest_component_area(pred_bin)

    gt_has_defect = gt_area > 0
    pred_has_defect = pred_largest >= min_pred_area

    if gt_has_defect and pred_has_defect:
        overlap = int((gt & pred_bin).sum())
        status = "检出" if overlap >= min_overlap_area else "漏检"
    elif gt_has_defect and (not pred_has_defect):
        status = "漏检"
    elif (not gt_has_defect) and pred_has_defect:
        status = "误检"
    else:
        status = "正确拒识"

    return status


def calc_image_metrics(y_val, y_pred_prob, val_names, thresh=0.5):
    """图像级指标 (检出率, 误检率, 准确率)"""
    n = len(val_names)
    detect = miss = false_alarm = correct_reject = 0

    for i in range(n):
        gt = (y_val[i, :, :, 0] > 0).astype(np.uint8)
        pred = (y_pred_prob[i] > thresh).astype(np.uint8)
        status = classify_one_image(gt, pred, MIN_PRED_AREA, MIN_OVERLAP_AREA)

        if status == "检出":
            detect += 1
        elif status == "漏检":
            miss += 1
        elif status == "误检":
            false_alarm += 1
        else:
            correct_reject += 1

    gt_pos = int(np.sum([1 for i in range(n) if y_val[i, :, :, 0].sum() > 0]))
    gt_neg = n - gt_pos

    return {
        "Recall": detect / gt_pos if gt_pos > 0 else 0.0,
        "FAR": false_alarm / gt_neg if gt_neg > 0 else 0.0,
        "Accuracy": (detect + correct_reject) / n if n > 0 else 0.0,
    }


def save_training_curves(history, out_dir):
    """保存四张训练过程曲线图到 out_dir。"""
    epochs = range(1, len(history["train_loss"]) + 1)

    # 1) train_loss
    plt.figure()
    plt.plot(epochs, history["train_loss"], "b-", label="train_loss")
    plt.plot(epochs, history["val_loss"], "r-", label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(out_dir, "loss_curve.png"), dpi=150)
    plt.close()

    # 2) 像素级指标
    plt.figure()
    plt.plot(epochs, history["iou"], label="IoU")
    plt.plot(epochs, history["dice"], label="Dice")
    plt.plot(epochs, history["precision"], label="Precision")
    plt.plot(epochs, history["recall"], label="Recall")
    plt.xlabel("Epoch")
    plt.ylabel("Metric")
    plt.title("Pixel-level Metrics")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(out_dir, "pixel_metrics_curve.png"), dpi=150)
    plt.close()

    # 3) 图像级指标
    plt.figure()
    plt.plot(epochs, history["img_recall"], label="imgRecall")
    plt.plot(epochs, history["img_far"], label="imgFAR")
    plt.plot(epochs, history["img_acc"], label="imgAcc")
    plt.xlabel("Epoch")
    plt.ylabel("Metric")
    plt.title("Image-level Metrics")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(out_dir, "image_metrics_curve.png"), dpi=150)
    plt.close()

    print(f"训练曲线已保存到 {out_dir}")


def save_val_predictions(x_val, y_val, val_names, model, out_dir):
    """保存验证集预测结果图片 (img/gt/pred)，与 Keras results/unet30/val_pred 一致。"""
    os.makedirs(out_dir, exist_ok=True)

    model.eval()
    x_t = torch.from_numpy(x_val).permute(0, 3, 1, 2).float().to(DEVICE)
    with torch.no_grad():
        y_prob_t = model(x_t)  # (N, 1, H, W)

    # NCHW -> NHW (squeeze channel)
    y_prob = y_prob_t.cpu().numpy()[:, 0, :, :]  # (N, H, W)

    for i, name in enumerate(val_names):
        img_bgr = cv2.cvtColor((x_val[i] * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        gt = (y_val[i, :, :, 0] * 255).astype(np.uint8)
        pred = (y_prob[i] > THRESH).astype(np.uint8) * 255

        cv2.imwrite(os.path.join(out_dir, f"{name}_img.png"), img_bgr)
        cv2.imwrite(os.path.join(out_dir, f"{name}_gt.png"), gt)
        cv2.imwrite(os.path.join(out_dir, f"{name}_pred.png"), pred)

    print(f"验证集预测图已保存到 {out_dir}")


def main():
    print(f"Using device: {DEVICE}")

    # 加载数据
    all_items = load_dataset(DATASET_DIR, DEFECT_TYPE, IMG_H, IMG_W)
    print(f"Loaded {len(all_items)} samples for defect='{DEFECT_TYPE}'")

    if len(all_items) == 0:
        print(f"错误：在 {DATASET_DIR} 下未找到 {DEFECT_TYPE} 数据")
        return

    # 随机打乱并分割
    random.shuffle(all_items)
    split_idx = int(len(all_items) * TRAIN_SPLIT)
    train_items = all_items[:split_idx]
    val_items = all_items[split_idx:]

    x_train = np.array([img for img, _, _ in train_items], dtype=np.float32)
    y_train = np.array([mask for _, mask, _ in train_items], dtype=np.float32)
    x_val = np.array([img for img, _, _ in val_items], dtype=np.float32)
    y_val = np.array([mask for _, mask, _ in val_items], dtype=np.float32)
    val_names = [name for _, _, name in val_items]

    print("x_train:", x_train.shape)
    print("y_train:", y_train.shape)
    print("x_val:", x_val.shape)
    print("y_val:", y_val.shape)

    # NHWC -> NCHW
    x_train_t = torch.from_numpy(x_train).permute(0, 3, 1, 2).float()
    y_train_t = torch.from_numpy(y_train).permute(0, 3, 1, 2).float()
    x_val_t = torch.from_numpy(x_val).permute(0, 3, 1, 2).float()
    y_val_t = torch.from_numpy(y_val).permute(0, 3, 1, 2).float()

    train_ds = TensorDataset(x_train_t, y_train_t)
    val_ds = TensorDataset(x_val_t, y_val_t)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    # 模型
    model = ResNet34UNet(n_classes=1, pretrained=True).to(DEVICE)

    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    # 输出目录：按缺陷类型组织
    ckpt_dir = f"./results/{DEFECT_TYPE}"
    val_pred_dir = f"./results/{DEFECT_TYPE}/val_pred"
    os.makedirs(ckpt_dir, exist_ok=True)

    best_val_loss = float("inf")
    patience_counter = 0
    PATIENCE = 8

    # 记录每轮的指标用于绘图
    history = {
        "train_loss": [], "val_loss": [],
        "iou": [], "dice": [], "precision": [], "recall": [],
        "img_recall": [], "img_far": [], "img_acc": [],
    }

    for epoch in range(1, EPOCHS + 1):
        # ---- Train ----
        model.train()
        train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(DEVICE)
            batch_y = batch_y.to(DEVICE)

            optimizer.zero_grad()
            pred = model(batch_x)
            loss = criterion(pred, batch_y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * batch_x.size(0)
        train_loss /= len(train_ds)

        # ---- Val ----
        model.eval()
        val_loss = 0.0
        all_preds = []
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(DEVICE)
                batch_y = batch_y.to(DEVICE)
                pred = model(batch_x)
                loss = criterion(pred, batch_y)
                val_loss += loss.item() * batch_x.size(0)
                all_preds.append(pred.cpu())
        val_loss /= len(val_ds)

        # 收集完整验证集预测，计算各项指标
        val_preds_t = torch.cat(all_preds, dim=0)  # (N, 1, H, W)

        # 像素级指标
        y_pred_np = (val_preds_t.numpy().transpose(0, 2, 3, 1) > THRESH).astype(np.uint8)
        p_metrics = calc_pixel_metrics(y_val, y_pred_np)

        # 图像级指标
        y_pred_prob_nhw = val_preds_t.numpy()[:, 0, :, :]  # (N, H, W)
        i_metrics = calc_image_metrics(y_val, y_pred_prob_nhw, val_names)

        print(f"Epoch {epoch}/{EPOCHS} - "
              f"train_loss: {train_loss:.4f} val_loss: {val_loss:.4f} | "
              f"IoU: {p_metrics['IoU']:.4f} Dice: {p_metrics['Dice']:.4f} "
              f"Prec: {p_metrics['Precision']:.4f} Rec: {p_metrics['Recall']:.4f} | "
              f"imgRec: {i_metrics['Recall']:.4f} imgFAR: {i_metrics['FAR']:.4f} "
              f"imgAcc: {i_metrics['Accuracy']:.4f}")

        # 记录历史
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["iou"].append(p_metrics["IoU"])
        history["dice"].append(p_metrics["Dice"])
        history["precision"].append(p_metrics["Precision"])
        history["recall"].append(p_metrics["Recall"])
        history["img_recall"].append(i_metrics["Recall"])
        history["img_far"].append(i_metrics["FAR"])
        history["img_acc"].append(i_metrics["Accuracy"])

        # ---- Checkpoint ----
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(),
                       os.path.join(ckpt_dir, "unet_resnet34_best.pth"))
            print(f"  -> Best model saved (val_loss: {val_loss:.6f})")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"Early stopping at epoch {epoch}")
                break

    # 保存最终模型
    torch.save(model.state_dict(),
               os.path.join(ckpt_dir, "unet_resnet34_last.pth"))
    print("训练完成，模型已保存。")

    # 保存训练过程曲线图
    save_training_curves(history, ckpt_dir)

    # 保存验证集预测结果图
    save_val_predictions(x_val, y_val, val_names, model, val_pred_dir)


if __name__ == "__main__":
    main()
