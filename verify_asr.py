import os
import json
import torch
import torch.nn as nn
from collections import OrderedDict
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import builtins

# Tắt buffer log để in ra terminal/file log ngay lập tức
def print(*args, **kwargs):
    kwargs.setdefault('flush', True)
    builtins.print(*args, **kwargs)

from vit_model import ViTModel, Config, transform

class AttackedVQAImageGroupDataset(Dataset):
    """Gom mọi câu hỏi theo image_filename — mỗi sample = 1 ảnh + N câu hỏi."""
    def __init__(self, path, orig_img_dir, attack_img_dir, vocab):
        with open(path, "r") as f:
            questions = json.load(f)["questions"]

        grouped = OrderedDict()
        for item in questions:
            grouped.setdefault(item["image_filename"], []).append(item)

        self.orig_img_dir = orig_img_dir
        self.attack_img_dir = attack_img_dir
        self.vocab = vocab
        self.groups = list(grouped.items())

    def encode_q(self, q: str) -> torch.Tensor:
        tokens = q.lower().replace("?", "").split()
        ids = [self.vocab.get(w, 1) for w in tokens]
        ids = ids[: Config.MAX_LEN]
        ids += [0] * (Config.MAX_LEN - len(ids))
        return torch.tensor(ids, dtype=torch.long)

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, idx):
        image_filename, items = self.groups[idx]
        
        orig_path = os.path.join(self.orig_img_dir, image_filename)
        orig_img = transform(Image.open(orig_path).convert("RGB"))
        
        atk_path = os.path.join(self.attack_img_dir, image_filename)
        if os.path.exists(atk_path):
            atk_img = transform(Image.open(atk_path).convert("RGB"))
        else:
            atk_img = None

        question_tensors = torch.stack([self.encode_q(it["question"]) for it in items])
        qids = [it["qid"] for it in items]
        
        return orig_img, atk_img, question_tensors, qids, image_filename

def collate_image_group(batch):
    orig_img, atk_img, questions, qids, filename = batch[0]
    if atk_img is not None:
        return orig_img.unsqueeze(0), atk_img.unsqueeze(0), questions, qids, filename
    return orig_img.unsqueeze(0), None, questions, qids, filename

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Sử dụng {device} để kiểm tra ASR")

    vocab = torch.load(Config.VOCAB_PATH, weights_only=True)
    ans_vocab = torch.load(Config.ANS_PATH, weights_only=True)

    group_ds = AttackedVQAImageGroupDataset(
        path=Config.TEST_JSON,
        orig_img_dir=Config.TEST_IMG_DIR,
        attack_img_dir="output",
        vocab=vocab,
    )
    
    loader = DataLoader(
        group_ds,
        batch_size=1,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        collate_fn=collate_image_group,
    )

    model = ViTModel(
        vocab_size=len(vocab), num_answer=len(ans_vocab),
        d_model=Config.D_MODEL, n_heads=Config.N_HEADS,
        n_layers=Config.N_LAYERS, ff_dim=Config.FF_DIM,
        dropout=Config.DROPOUT, max_q_len=Config.MAX_LEN,
    ).to(device)
    model.load_state_dict(
        torch.load(Config.SAVE_PATH, map_location=device, weights_only=True),
        strict=False
    )
    model.eval()

    total_queries = 0
    fooled_queries = 0
    total_images = len(group_ds)

    print("\n[ASR Check] Đang chạy inference từ ảnh đã bị tấn công (output_attacks)...")
    
    for img_idx, (orig_img_norm, atk_img_norm, questions_batch, qids, image_filename) in enumerate(loader, start=1):
        if atk_img_norm is None:
            print(f"[Ảnh {img_idx}/{total_images}] {image_filename} | Không tìm thấy ảnh attacked | BỎ QUA")
            continue
            
        orig_img_norm = orig_img_norm.to(device)
        atk_img_norm = atk_img_norm.to(device)
        questions_batch = questions_batch.to(device)
        num_q = questions_batch.size(0)

        with torch.no_grad():
            orig_logits = model(
                orig_img_norm.repeat(num_q, 1, 1, 1),
                questions_batch,
            )
            orig_labels = orig_logits.argmax(1)

            atk_logits = model(
                atk_img_norm.repeat(num_q, 1, 1, 1),
                questions_batch,
            )
            atk_labels = atk_logits.argmax(1)

        fooled_count = 0
        for i in range(num_q):
            total_queries += 1
            is_fooled = (atk_labels[i] != orig_labels[i]).item()
            if is_fooled:
                fooled_queries += 1
                fooled_count += 1

        if fooled_count == 0:
            print(f"[THẤT BẠI] [{img_idx}/{total_images}] {image_filename} | Số câu hỏi: {num_q} | Bị lừa: 0/{num_q}")

    asr = fooled_queries / total_queries * 100 if total_queries > 0 else 0
    print("=" * 50)
    print("KẾT QUẢ ĐO ASR TRÊN CÂU HỎI:")
    print(f"  Tổng số ảnh:        {total_images}")
    print(f"  Tổng câu hỏi:       {total_queries}")
    print(f"  Bị lừa thành công:  {fooled_queries}")
    print(f"  ASR:                {asr:.2f}%")
    print("=" * 50)

if __name__ == "__main__":
    main()
