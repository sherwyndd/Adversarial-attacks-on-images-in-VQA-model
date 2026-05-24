import os
import json
import csv
import zipfile
import math
import collections

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

# =============================================================================
# ⚙️ 1. CONFIG & TRANSFORM
# =============================================================================

class Config:
    # --- Cấu hình cho tập tấn công / Infer 1K (Sửa đường dẫn phù hợp với bạn) ---
    TEST_JSON    = "./questions/test.json"
    TEST_IMG_DIR = "./images"
    
    # --- File Vocab & Model ---
    VOCAB_PATH      = "vocab.pth"
    ANS_PATH        = "ans_vocab.pth"
    SAVE_PATH       = "model.pth"
    SUBMISSION_PATH = "./submission_infer.csv"

    # --- Hyperparameters ---
    BATCH_SIZE = 512 # Có thể giảm nếu hết VRAM
    MAX_LEN    = 35
    DROPOUT    = 0.15
    D_MODEL    = 768
    N_HEADS    = 12
    N_LAYERS   = 1
    FF_DIM     = 3072

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# =============================================================================
# 📦 2. DATASET (ĐÃ BỎ CACHE, CHỈ ĐỌC ẢNH GỐC)
# =============================================================================

class VQADataset(Dataset):
    def __init__(self, path, img_dir, vocab, ans_vocab):
        with open(path, "r") as f:
            self.data = json.load(f)["questions"]

        self.img_dir   = img_dir
        self.vocab     = vocab
        self.ans_vocab = ans_vocab

    def encode_q(self, q: str) -> torch.Tensor:
        tokens = q.lower().replace("?", "").split()
        ids    = [self.vocab.get(w, 1) for w in tokens]
        ids    = ids[:Config.MAX_LEN]
        ids   += [0] * (Config.MAX_LEN - len(ids))
        return torch.tensor(ids, dtype=torch.long)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item     = self.data[idx]
        q_tokens = self.encode_q(item["question"])

        # Luôn luôn đọc ảnh thật để có thể Attack Pixels
        img_path = os.path.join(self.img_dir, item["image_filename"])
        img      = transform(Image.open(img_path).convert("RGB"))

        return img, q_tokens, item["qid"], item["image_filename"]

# =============================================================================
# 🧩 3. MODEL COMPONENTS
# =============================================================================

class SWIGLUFFN(nn.Module):
    def __init__(self, d_model, ff_dim, dropout):
        super().__init__()
        self.w_gate = nn.Linear(d_model, ff_dim, bias=False)
        self.v_gate = nn.Linear(d_model, ff_dim, bias=False)
        self.w2_gate = nn.Linear(ff_dim, d_model, bias=False)
        self.drop = nn.Dropout(dropout)
    def forward(self, x):
        gate = F.silu(self.w_gate(x))
        val = self.v_gate(x)
        return self.w2_gate(self.drop(gate * val))

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))
    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1), :])

class ViTSpatialExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        vit = tvm.vit_b_16(weights=tvm.ViT_B_16_Weights.DEFAULT)
        self.patch_embed = vit.conv_proj
        self.class_token = vit.class_token
        self.encoder     = vit.encoder
    def forward(self, x):
        x = self.patch_embed(x)
        x = x.flatten(2).transpose(1, 2)
        cls = self.class_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = self.encoder(x)
        return x[:, 1:, :] 

class QuestionTransformerEncoderGLU(nn.Module):
    def __init__(self, vocab_size, d_model, nhead, num_layers, ff_dim, dropout, max_len):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_encoder = PositionalEncoding(d_model, max_len + 1, dropout)
        self.attns = nn.ModuleList([nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True) for _ in range(num_layers)])
        self.norm1s = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])
        self.norm2s = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])
        self.ffs = nn.ModuleList([SWIGLUFFN(d_model, ff_dim, dropout) for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(d_model)
    def forward(self, q, padding_mask=None):
        x = self.pos_encoder(self.embedding(q))
        for attn, norm1, norm2, ff in zip(self.attns, self.norm1s, self.norm2s, self.ffs):
            x_norm = norm1(x)
            mul_attn, _ = attn(x_norm, x_norm, x_norm, key_padding_mask=padding_mask)
            x = x + mul_attn
            x = x + ff(norm2(x))
        return self.final_norm(x)

class QueryGuidedAttention(nn.Module):
    def __init__(self, d_model, nhead, dropout, ff_dim=None):
        super().__init__()
        ff_dim = ff_dim or d_model * 4
        self.norm_img = nn.LayerNorm(d_model)
        self.norm_q   = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model), nn.Dropout(dropout),
        )
    def forward(self, img_feat, q_feat, q_pad_mask=None):
        attn_out, _ = self.cross_attn(self.norm_img(img_feat), self.norm_q(q_feat), self.norm_q(q_feat), key_padding_mask=q_pad_mask)
        img_feat = img_feat + attn_out
        return img_feat + self.ff(self.norm_ff(img_feat))

class QueryAttention(nn.Module):
    def __init__(self, d_model, nhead, dropout, ff_dim=None, layer=2):
        super().__init__()
        self.attns = nn.ModuleList([QueryGuidedAttention(d_model, nhead, dropout, ff_dim) for _ in range(layer)])
    def forward(self, img_feat, q_feat, q_pad_mask=None):
        for attn in self.attns:
            img_feat = attn(img_feat, q_feat, q_pad_mask)
        return img_feat

class CrossAttentionFusionGLU(nn.Module):
    def __init__(self, d_model, nhead, dropout):
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_ctx = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm_ff = nn.LayerNorm(d_model)
        self.ff = SWIGLUFFN(d_model, d_model * 4, dropout)
    def forward(self, query, context, key_padding_mask=None):
        attn_out, _ = self.cross_attn(self.norm_q(query), self.norm_ctx(context), self.norm_ctx(context), key_padding_mask=key_padding_mask)
        query = query + attn_out
        return query + self.ff(self.norm_ff(query))

class CoAttentionGLU(nn.Module):
    def __init__(self, d_model, nhead, dropout, n_steps=2):
        super().__init__()
        self.img_reads_q = nn.ModuleList([CrossAttentionFusionGLU(d_model, nhead, dropout) for _ in range(n_steps)])
        self.q_reads_img = nn.ModuleList([CrossAttentionFusionGLU(d_model, nhead, dropout) for _ in range(n_steps)])
        self.norm_img = nn.LayerNorm(d_model)
        self.norm_q   = nn.LayerNorm(d_model)
    def forward(self, img_feat, q_feat, q_pad_mask=None):
        for img_attn, q_attn in zip(self.img_reads_q, self.q_reads_img):
            cls_updated = img_attn(img_feat[:, :1, :], q_feat, key_padding_mask=q_pad_mask)
            img_feat = torch.cat([cls_updated, img_feat[:, 1:, :]], dim=1)
            q_feat = q_attn(q_feat, img_feat)
        
        img_vec = self.norm_img(img_feat[:, 0, :])
        q_vec   = self.norm_q(q_feat.max(dim=1).values)
        return torch.cat([img_vec, q_vec], dim=1)


# =============================================================================
# 🧠 4. MAIN MODEL
# =============================================================================

class ViTModel(nn.Module):
    def __init__(self, vocab_size: int, num_answer: int,
                 d_model: int = 512, n_heads: int = 8, n_layers: int = 3,
                 ff_dim: int = 2048, dropout: float = 0.15,
                 max_q_len: int = 25):
        super().__init__()

        # --- BẬT LẠI EXTRACTOR ĐỂ NHẬN RAW IMAGE ---
        self.img_encoder = ViTSpatialExtractor()

        # --- SỬA LẠI ĐÚNG ARCHITECTURE FILE .PTH ---
        self.img_proj = nn.Sequential(
            nn.Linear(768, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )

        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.img_pos_enc = PositionalEncoding(d_model, max_len=197, dropout=dropout)

        self.queryAttention = QueryAttention(d_model, n_heads, dropout, ff_dim, layer=2)

        self.q_encoder = QuestionTransformerEncoderGLU(
            vocab_size, d_model, n_heads, num_layers=2,
            ff_dim=ff_dim, dropout=dropout, max_len=max_q_len
        )

        self.fusion = CoAttentionGLU(d_model, n_heads, dropout, n_steps=4)

        self.head = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout / 2),
            nn.Linear(d_model, num_answer),
        )

    def forward(self, img: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        B = img.size(0)

        # 1. Image branch (ĐI TỪ PIXELS LÊN FEATURES)
        img_feat = self.img_encoder(img)              # [B, 196, 768]
        img_feat = self.img_proj(img_feat)            # [B, 196, d_model]

        cls = self.cls_token.expand(B, -1, -1)
        img_feat = torch.cat([cls, img_feat], dim=1)
        img_feat = self.img_pos_enc(img_feat)

        # 2. Question branch
        pad_mask = (q == 0)
        q_feat = self.q_encoder(q, pad_mask)

        # 3. Fusion & Classify
        img_feat = self.queryAttention(img_feat, q_feat, q_pad_mask=pad_mask)
        fused = self.fusion(img_feat, q_feat, q_pad_mask=pad_mask)
        
        return self.head(fused)

# =============================================================================
# 🔮 5. INFERENCE (DỰ ĐOÁN)
# =============================================================================

def inference():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Khởi chạy trên {device}")

    # 1. Load Vocabularies
    vocab     = torch.load(Config.VOCAB_PATH, weights_only=True)
    ans_vocab = torch.load(Config.ANS_PATH, weights_only=True)
    idx2ans   = {v: k for k, v in ans_vocab.items()}

    # 2. Khởi tạo Dataset (Nhận raw image)
    test_ds = VQADataset(
        path=Config.TEST_JSON, 
        img_dir=Config.TEST_IMG_DIR,
        vocab=vocab, 
        ans_vocab=ans_vocab
    )
    
    loader = DataLoader(
        test_ds, batch_size=Config.BATCH_SIZE,
        shuffle=False, num_workers=4, pin_memory=True
    )

    # 3. Khởi tạo Model
    model = ViTModel(
        vocab_size=len(vocab),    num_answer=len(ans_vocab),
        d_model=Config.D_MODEL,   n_heads=Config.N_HEADS,
        n_layers=Config.N_LAYERS, ff_dim=Config.FF_DIM,
        dropout=Config.DROPOUT,   max_q_len=Config.MAX_LEN,
    ).to(device)
    
    # 4. Load weights
    print(f"[Model] Đang load model từ: {Config.SAVE_PATH}")
    model.load_state_dict(torch.load(Config.SAVE_PATH, map_location=device, weights_only=True), strict=False)
    model.eval()

    # 5. Tiến hành Inference
    results = []
    print("[Inference] Bắt đầu chạy dự đoán...")
    with torch.no_grad():
        for img, q, qid, _ in tqdm(loader):
            img = img.to(device, non_blocking=True)
            q   = q.to(device, non_blocking=True)

            with torch.amp.autocast("cuda"):
                logits = model(img, q)

            preds = logits.argmax(1).cpu().tolist()
            for i, qid_i in enumerate(qid):
                results.append([qid_i, idx2ans[preds[i]]])

    # 6. Lưu file CSV
    os.makedirs(os.path.dirname(Config.SUBMISSION_PATH), exist_ok=True)
    with open(Config.SUBMISSION_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["qid", "prediction"])
        writer.writerows(results)
    print(f"\n[Hoàn tất] {len(results)} kết quả đã lưu vào -> {Config.SUBMISSION_PATH}")
if __name__ == "__main__":
    inference()