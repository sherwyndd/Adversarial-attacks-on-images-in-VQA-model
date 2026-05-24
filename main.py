import contextlib
import io
import json
import os
from collections import OrderedDict

import torch
import torch.nn as nn
import torchattacks
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from vit_model import Config, ViTModel, transform
import builtins

# Tắt buffer log để in ra terminal/file log ngay lập tức
def print(*args, **kwargs):
    kwargs.setdefault('flush', True)
    builtins.print(*args, **kwargs)


@contextlib.contextmanager
def _silent():
    """Suppress internal torchattacks mode-change messages."""
    with contextlib.redirect_stdout(io.StringIO()):
        yield

ATTACK_EPS = 1.5
ATTACK_STEPS = 100
ATTACK_ALPHA = 0.15
ATTACK_SEED = 0
MULTI_TARGET_K = 9

L3_K = 27
L3_STEPS = 1000
L3_RESTARTS = 3  # Số lần restart random cho L3 để thoát local minimum


class VQAImageGroupDataset(Dataset):
    """Gom mọi câu hỏi theo image_filename — mỗi sample = 1 ảnh + N câu hỏi."""

    def __init__(self, path, img_dir, vocab, ans_vocab):
        with open(path, "r") as f:
            questions = json.load(f)["questions"]

        grouped = OrderedDict()
        for item in questions:
            grouped.setdefault(item["image_filename"], []).append(item)

        self.img_dir = img_dir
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
        img_path = os.path.join(self.img_dir, image_filename)
        img = transform(Image.open(img_path).convert("RGB"))

        question_tensors = torch.stack([self.encode_q(it["question"]) for it in items])
        qids = [it["qid"] for it in items]
        question_texts = [it["question"] for it in items]

        return img, question_tensors, qids, question_texts, image_filename


def collate_image_group(batch):
    img, questions, qids, texts, filename = batch[0]
    return img.unsqueeze(0), questions, qids, texts, filename


class VQAMultiObjectiveAttackWrapper(nn.Module):
    """
    Multi-objective: 1 ảnh × N câu hỏi → logits (N, num_classes).
    Mean-reduced loss → gradient dung hòa cho mọi câu cùng ảnh.
    """

    def __init__(self, vqa_model, fixed_questions_tensor):
        super().__init__()
        self.vqa_model = vqa_model
        self.fixed_questions = fixed_questions_tensor.detach()
        for param in self.vqa_model.parameters():
            param.requires_grad_(False)
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )

    def forward(self, image):
        norm_image = self.normalize(image)
        num_questions = self.fixed_questions.size(0)
        e_image = norm_image.repeat(num_questions, 1, 1, 1)
        outputs = self.vqa_model(e_image, self.fixed_questions)

        logits = outputs.logits if hasattr(outputs, "logits") else outputs
        if len(logits.shape) == 3:
            logits = logits[:, 0, :]
        return logits


def calc_psnr(img1_unnorm, img2_unnorm):
    """Tính PSNR giữa 2 batch ảnh miền [0, 1]"""
    mse = torch.mean((img1_unnorm - img2_unnorm) ** 2, dim=[1, 2, 3])
    return 10 * torch.log10(1.0 / (mse + 1e-8))


def quantize_uint8(image_unnorm):
    return image_unnorm.mul(255).add_(0.5).clamp_(0, 255).to(torch.uint8).float() / 255.0


def evaluate_fooled(attack_model, adv_image_unnorm, correct_labels):
    """Đánh giá trên tensor đã quantize (giống PNG lưu ra)."""
    with torch.no_grad():
        preds = attack_model(adv_image_unnorm).argmax(1)
    fooled = preds != correct_labels
    return preds, fooled


def evaluate_fooled_after_quantize(attack_model, adv_image_unnorm, correct_labels):
    adv_q = quantize_uint8(adv_image_unnorm.clone())
    preds, fooled = evaluate_fooled(attack_model, adv_q, correct_labels)
    return adv_q, preds, fooled


def create_l2_untargeted_attack(attack_model, num_q):
    if num_q == 1:
        if hasattr(torchattacks, "APGDL2"):
            return torchattacks.APGDL2(
                model=attack_model,
                eps=ATTACK_EPS,
                steps=ATTACK_STEPS,
                seed=ATTACK_SEED,
            ), "APGDL2"
        return torchattacks.APGD(
            model=attack_model,
            eps=ATTACK_EPS,
            steps=ATTACK_STEPS,
            norm="L2",
            seed=ATTACK_SEED,
        ), "APGD-L2"

    return torchattacks.PGDL2(
        model=attack_model,
        eps=ATTACK_EPS,
        alpha=ATTACK_ALPHA,
        steps=ATTACK_STEPS,
    ), "PGDL2"


def create_l2_targeted_attack(attack_model, steps=ATTACK_STEPS, random_start=False):
    # torchattacks.APGD không hỗ trợ targeted mode → dùng PGDL2-T cho tầng 2/3.
    # random_start=True cho L3 để thoát local minimum bằng random restarts.
    return torchattacks.PGDL2(
        model=attack_model,
        eps=ATTACK_EPS,
        alpha=ATTACK_ALPHA,
        steps=steps,
        random_start=random_start,
    )


def run_apgd_l2_untargeted(attack_model, clean_image_unnorm, correct_labels, num_q):
    atk, attack_name = create_l2_untargeted_attack(attack_model, num_q)
    if hasattr(atk, "set_mode_default"):
        with _silent():
            atk.set_mode_default()
    adv_image_unnorm = atk(clean_image_unnorm, correct_labels)
    return adv_image_unnorm, attack_name


def run_apgd_l2_t_multi_target(
    attack_model,
    clean_image_unnorm,
    correct_labels,
    clean_logits,
    k=MULTI_TARGET_K,
    steps=ATTACK_STEPS,
    random_start=False,
    num_restarts=1,
    stage_name="L?",
):
    """Chạy PGDL2-T với K targets. Nếu num_restarts > 1, mỗi rank được thử
    num_restarts lần với random init khác nhau (random_start=True) để thoát
    local minimum."""
    num_q, num_classes = clean_logits.shape
    k_targets = min(k, num_classes - 1)
    _, topk_indices = torch.topk(clean_logits, k=k_targets + 1, dim=1)

    best_adv_q, _, best_fooled = evaluate_fooled_after_quantize(
        attack_model, clean_image_unnorm, correct_labels
    )
    best_fooled_count = int(best_fooled.sum().item())
    winning_rank = 0

    atk_t = create_l2_targeted_attack(attack_model, steps=steps, random_start=random_start)

    for target_rank in range(1, k_targets + 1):
        target_labels = topk_indices[:, target_rank]
        with _silent():
            atk_t.set_mode_targeted_by_function(
                target_map_function=lambda imgs, lbls, targets=target_labels: targets
            )

        # Thử num_restarts lần cho mỗi rank, chọn kết quả tốt nhất
        for restart_idx in range(num_restarts):
            candidate_adv = atk_t(clean_image_unnorm, correct_labels)

            candidate_q, _, fooled = evaluate_fooled_after_quantize(
                attack_model, candidate_adv, correct_labels
            )
            fooled_count = int(fooled.sum().item())

            restart_str = f" r={restart_idx + 1}/{num_restarts}" if num_restarts > 1 else ""
            status = "✓ TẤT CẢ" if fooled.all() else f"{fooled_count}/{num_q}"
            print(f"    [{stage_name}] rank={target_rank}/{k_targets}{restart_str} → lừa {status}")

            if fooled_count > best_fooled_count:
                best_adv_q = candidate_q
                best_fooled_count = fooled_count
                winning_rank = target_rank

            if fooled.all():
                with _silent():
                    atk_t.set_mode_default()
                return candidate_q, target_rank, True

        with _silent():
            atk_t.set_mode_default()

    return best_adv_q, winning_rank, best_fooled_count == num_q


def attack_with_funnel(attack_model, clean_image_unnorm, correct_labels, clean_logits, num_q):
    adv_l1, l1_name = run_apgd_l2_untargeted(
        attack_model, clean_image_unnorm, correct_labels, num_q
    )
    adv_l1_q, _, fooled_l1 = evaluate_fooled_after_quantize(
        attack_model, adv_l1, correct_labels
    )
    l1_fooled_count = int(fooled_l1.sum().item())

    if fooled_l1.all():
        return adv_l1_q, l1_name, False, False

    adv_l2_q, winning_rank, _ = run_apgd_l2_t_multi_target(
        attack_model,
        clean_image_unnorm,
        correct_labels,
        clean_logits,
        k=MULTI_TARGET_K,
        steps=ATTACK_STEPS,
        random_start=False,
        num_restarts=1,
        stage_name=f"L2 steps={ATTACK_STEPS}",
    )
    _, fooled_l2 = evaluate_fooled(attack_model, adv_l2_q, correct_labels)
    l2_fooled_count = int(fooled_l2.sum().item())
    l2_name = f"PGDL2-T(rank={winning_rank}, K={MULTI_TARGET_K})"

    if fooled_l2.all():
        return adv_l2_q, f"{l1_name} -> {l2_name}", True, False

    # L3: random_start=True + L3_RESTARTS lần → mỗi restart có random init
    # khác nhau, thoát khỏi local minimum mà L3 với zero-init bị kẹt.
    adv_l3_q, winning_rank_l3, l3_all_fooled = run_apgd_l2_t_multi_target(
        attack_model,
        clean_image_unnorm,
        correct_labels,
        clean_logits,
        k=L3_K,
        steps=L3_STEPS,
        random_start=True,
        num_restarts=L3_RESTARTS,
        stage_name=f"L3 steps={L3_STEPS}",
    )
    _, fooled_l3 = evaluate_fooled(attack_model, adv_l3_q, correct_labels)
    l3_fooled_count = int(fooled_l3.sum().item())
    l3_name = f"PGDL2-T(rank={winning_rank_l3}, K={L3_K}, steps={L3_STEPS}, restarts={L3_RESTARTS})"

    if l3_all_fooled:
        return adv_l3_q, f"{l1_name} -> {l2_name} -> {l3_name}", True, True

    best_count = max(l1_fooled_count, l2_fooled_count, l3_fooled_count)
    if best_count == l3_fooled_count:
        return adv_l3_q, f"{l1_name} -> {l2_name} -> {l3_name}", True, True
    elif best_count == l2_fooled_count:
        return adv_l2_q, f"{l1_name} -> {l2_name} (giữ L2)", True, True
    else:
        return adv_l1_q, f"{l1_name} (giữ L1)", True, True


def attack():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Khởi chạy phễu APGD-L2 -> PGDL2-T -> PGDL2-T-L3 trên {device}")

    vocab = torch.load(Config.VOCAB_PATH, weights_only=True)
    ans_vocab = torch.load(Config.ANS_PATH, weights_only=True)

    group_ds = VQAImageGroupDataset(
        path=Config.TEST_JSON,
        img_dir=Config.TEST_IMG_DIR,
        vocab=vocab,
        ans_vocab=ans_vocab,
    )
    total_questions = sum(len(items) for _, items in group_ds.groups)
    total_unique_images = len(group_ds)

    loader = DataLoader(
        group_ds,
        batch_size=1,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        collate_fn=collate_image_group,
    )

    my_vqa_model = ViTModel(
        vocab_size=len(vocab),
        num_answer=len(ans_vocab),
        d_model=Config.D_MODEL,
        n_heads=Config.N_HEADS,
        n_layers=Config.N_LAYERS,
        ff_dim=Config.FF_DIM,
        dropout=Config.DROPOUT,
        max_q_len=Config.MAX_LEN,
    ).to(device)

    print(f"[Model] Đang load model từ: {Config.SAVE_PATH}")
    my_vqa_model.load_state_dict(
        torch.load(Config.SAVE_PATH, map_location=device, weights_only=True),
        strict=False,
    )
    my_vqa_model.eval()

    total_queries = 0
    successful_attacks = 0
    successful_so_far = 0
    funnel_l2_count = 0
    funnel_l3_count = 0
    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)

    inv_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
    inv_std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )

    print(
        f"\n[Attack] {total_unique_images} ảnh, {total_questions} câu hỏi | "
        f"Phễu: L1=APGD-L2, L2=PGDL2-T (K={MULTI_TARGET_K}, steps={ATTACK_STEPS}), "
        f"L3=PGDL2-T (K={L3_K}, steps={L3_STEPS})\n"
    )

    for img_idx, (clean_image_norm, questions_batch, qids, question_texts, image_filename) in enumerate(loader, start=1):
        clean_image_norm = clean_image_norm.to(device)
        questions_batch = questions_batch.to(device)
        num_q = questions_batch.size(0)

        with torch.no_grad():
            clean_logits = my_vqa_model(
                clean_image_norm.repeat(num_q, 1, 1, 1),
                questions_batch,
            )
            correct_labels = clean_logits.argmax(1)

        clean_image_unnorm = torch.clamp((clean_image_norm * inv_std) + inv_mean, 0, 1)

        attack_model = VQAMultiObjectiveAttackWrapper(my_vqa_model, questions_batch)
        attack_model.eval()

        adv_image_unnorm, attack_path, went_to_l2, went_to_l3 = attack_with_funnel(
            attack_model,
            clean_image_unnorm,
            correct_labels,
            clean_logits,
            num_q,
        )
        if went_to_l2:
            funnel_l2_count += 1
        if went_to_l3:
            funnel_l3_count += 1

        clean_image_unnorm_q = quantize_uint8(clean_image_unnorm)

        psnr = calc_psnr(clean_image_unnorm_q, adv_image_unnorm)[0].item()

        adv_image_norm = normalize(adv_image_unnorm)
        with torch.no_grad():
            fooled_logits = my_vqa_model(
                adv_image_norm.repeat(num_q, 1, 1, 1),
                questions_batch,
            )
            fooled_labels = fooled_logits.argmax(1)

        save_path = os.path.join(output_dir, image_filename)
        dir_path = os.path.dirname(save_path)
        if dir_path:
            os.makedirs(dir_path, exist_ok=True)

        img_np = (
            adv_image_unnorm[0]
            .cpu()
            .mul(255)
            .clamp_(0, 255)
            .permute(1, 2, 0)
            .to(torch.uint8)
            .numpy()
        )
        Image.fromarray(img_np).save(save_path, format="PNG", optimize=True, compress_level=9)

        print(
            f"[Ảnh {img_idx}/{total_unique_images}] {image_filename} | "
            f"PSNR: {psnr:.2f} dB | {num_q} câu hỏi | attack={attack_path}"
        )

        for q_local_idx, qid in enumerate(qids, start=1):
            total_queries += 1
            is_fooled = (fooled_labels[q_local_idx - 1] != correct_labels[q_local_idx - 1]).item()
            if is_fooled:
                successful_attacks += 1
                successful_so_far += 1
            status_str = "BỊ LỪA" if is_fooled else "THẤT BẠI"
            orig_l = correct_labels[q_local_idx - 1].item()
            pred_l = fooled_labels[q_local_idx - 1].item()
            failed_so_far = total_queries - successful_so_far
            print(
                f"  [{total_queries}/{total_questions}] câu {q_local_idx}/{num_q} | "
                f"{status_str} | qid={qid}\n"
                f"    Tiến độ: Bị lừa {successful_so_far}/{total_queries} | Thất bại {failed_so_far}/{total_queries}\n"
                f"    label gốc={orig_l} -> dự đoán={pred_l}"
            )
        print()

    asr = (successful_attacks / total_queries) * 100 if total_queries > 0 else 0
    print("=" * 50)
    print(
        f"[KẾT QUẢ PHỄU APGD-L2 -> PGDL2-T -> PGDL2-T-L3 "
        f"(eps={ATTACK_EPS}, L1_steps={ATTACK_STEPS}, L2_K={MULTI_TARGET_K}, L3_K={L3_K}, L3_steps={L3_STEPS})]"
    )
    print(f"Tổng số câu hỏi: {total_queries}")
    print(f"Số câu bị lừa: {successful_attacks}")
    print(f"ASR (theo câu hỏi): {asr:.2f}%")
    print(f"Số ảnh cần qua tầng 2: {funnel_l2_count}/{total_unique_images}")
    print(f"Số ảnh cần qua tầng 3: {funnel_l3_count}/{total_unique_images}")
    print(f"Ảnh duy nhất đã lưu: {total_unique_images} file tại {output_dir}/")
    print("=" * 50)


if __name__ == "__main__":
    attack()
