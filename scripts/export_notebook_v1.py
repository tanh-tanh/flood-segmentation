"""
Script ghi thêm các cell xuất model + history vào notebook v1.
Notebook v1 đầu vào : "flood segmentation" (không có đuôi)
Notebook đầu ra      : "flood_segmentation_v1_export.ipynb"
"""

import json
import os

SRC = r"D:\claude_code\flood segmentation"
DST = r"D:\claude_code\flood_segmentation_v1_export.ipynb"


def code_cell(src: str) -> dict:
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": src.splitlines(keepends=True),
    }


def md_cell(src: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": src.splitlines(keepends=True),
    }


def main() -> None:
    with open(SRC, "r", encoding="utf-8") as f:
        nb = json.load(f)

    extra_cells = [
        md_cell("# Xuất model & lịch sử huấn luyện cho web app\n"),
        code_cell(
            "import json, os, torch\n"
            "\n"
            "EXPORT_DIR = '/kaggle/working'   # đổi sang đường dẫn local nếu chạy ngoài Kaggle\n"
            "os.makedirs(EXPORT_DIR, exist_ok=True)\n"
            "\n"
            "# 1) Lưu state-dict (UNet hai lớp đầu ra) — đủ dùng cho web app\n"
            "torch.save(model.state_dict(), os.path.join(EXPORT_DIR, 'unet_flood_v1.pth'))\n"
            "print('Đã lưu unet_flood_v1.pth')\n"
            "\n"
            "# 2) Lưu lịch sử huấn luyện ra JSON\n"
            "history = {\n"
            "    'epochs': list(range(1, len(train_losses) + 1)),\n"
            "    'train_loss': train_losses,\n"
            "    'val_loss': val_losses,\n"
            "    'train_iou': train_jaccard_indices,\n"
            "    'val_iou': val_jaccard_indices,\n"
            "    'train_acc': train_accuracies,\n"
            "    'val_acc': val_accuracies,\n"
            "    'best_val_iou': float(best_val_iou),\n"
            "    'best_epoch': int(np.argmax(val_jaccard_indices) + 1),\n"
            "    'image_size': SIZE,\n"
            "    'n_classes': 2,\n"
            "}\n"
            "with open(os.path.join(EXPORT_DIR, 'training_history.json'), 'w') as f:\n"
            "    json.dump(history, f, indent=2)\n"
            "print('Đã lưu training_history.json')\n"
            "\n"
            "# 3) Lưu kết quả đánh giá trên test set\n"
            "test_metrics = evaluate_predictions(all_preds, all_targets)\n"
            "with open(os.path.join(EXPORT_DIR, 'test_metrics.json'), 'w') as f:\n"
            "    json.dump(test_metrics, f, indent=2)\n"
            "print('Đã lưu test_metrics.json')\n"
            "\n"
            "print('\\nDanh sách file đã xuất:')\n"
            "for fn in os.listdir(EXPORT_DIR):\n"
            "    if fn.endswith(('.pth', '.json')):\n"
            "        size = os.path.getsize(os.path.join(EXPORT_DIR, fn)) / 1024\n"
            "        print(f'  - {fn:30s} {size:8.1f} KB')\n"
        ),
        md_cell(
            "## Tải file về máy (chỉ Kaggle / Colab)\n"
            "Trên Kaggle: nhấp chuột phải vào 3 file trong panel Output → *Download*.  \n"
            "Trên Colab dùng: `from google.colab import files; files.download('unet_flood_v1.pth')`\n"
            "Sau khi tải về, copy 3 file vào thư mục `flood_web_app/models/`.\n"
        ),
    ]

    nb["cells"].extend(extra_cells)

    with open(DST, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)

    print(f"Đã ghi notebook mới: {DST}")
    print(f"Tổng số cell : {len(nb['cells'])}")


if __name__ == "__main__":
    main()
