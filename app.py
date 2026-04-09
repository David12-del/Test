import gzip
import json
import math
import os
import queue
import random
import re
import threading
import time
import tkinter as tk
from dataclasses import dataclass
from tkinter import filedialog, messagebox, ttk

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset


# ------------------------------
# Data processing
# ------------------------------
class DataProcessor:
    """Streaming loader for .json.gz text datasets."""

    def __init__(self):
        self.file_path = None
        self.max_file_size_mb = 200

    def set_file(self, file_path: str):
        if not file_path.endswith(".json.gz"):
            raise ValueError("Требуется файл формата .json.gz")
        size_mb = os.path.getsize(file_path) / (1024 * 1024)
        if size_mb > self.max_file_size_mb:
            raise ValueError(f"Файл слишком большой: {size_mb:.2f} МБ (лимит {self.max_file_size_mb} МБ)")
        self.file_path = file_path

    @staticmethod
    def clean_text(text: str) -> str:
        text = str(text)
        text = text.replace("\u00a0", " ")
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
        return text.strip()

    def extract_texts(self, obj):
        """Recursively extracts string values from dict/list/scalar."""
        if isinstance(obj, str):
            cleaned = self.clean_text(obj)
            if cleaned:
                yield cleaned
        elif isinstance(obj, dict):
            for v in obj.values():
                yield from self.extract_texts(v)
        elif isinstance(obj, list):
            for item in obj:
                yield from self.extract_texts(item)

    def _iter_json_lines(self):
        with gzip.open(self.file_path, "rt", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                yield from self.extract_texts(item)

    def _iter_full_json(self):
        # Fallback mode for non-JSONL files.
        with gzip.open(self.file_path, "rt", encoding="utf-8", errors="ignore") as f:
            data = json.load(f)
        yield from self.extract_texts(data)

    def stream_texts(self):
        if not self.file_path:
            raise ValueError("Файл не выбран")

        # First try line-by-line JSON parsing (best for low RAM).
        has_output = False
        try:
            for text in self._iter_json_lines():
                has_output = True
                yield text
            if has_output:
                return
        except Exception:
            pass

        # Fallback to regular JSON parsing.
        for text in self._iter_full_json():
            yield text

    def estimate_samples(self, limit=5000):
        count = 0
        for _ in self.stream_texts():
            count += 1
            if count >= limit:
                break
        return count


# ------------------------------
# Tokenizer
# ------------------------------
class Tokenizer:
    PAD = "<pad>"
    UNK = "<unk>"
    BOS = "<bos>"
    EOS = "<eos>"

    def __init__(self):
        self.word2idx = {
            self.PAD: 0,
            self.UNK: 1,
            self.BOS: 2,
            self.EOS: 3,
        }
        self.idx2word = {v: k for k, v in self.word2idx.items()}
        self.fitted = False

    @staticmethod
    def basic_tokenize(text: str):
        return re.findall(r"\w+|[^\w\s]", text.lower(), flags=re.UNICODE)

    def fit(self, text_stream, vocab_size=8000, max_texts=100000):
        freq = {}
        processed = 0
        for text in text_stream:
            for tok in self.basic_tokenize(text):
                freq[tok] = freq.get(tok, 0) + 1
            processed += 1
            if processed >= max_texts:
                break

        sorted_tokens = sorted(freq.items(), key=lambda x: x[1], reverse=True)
        keep = max(0, vocab_size - len(self.word2idx))
        for tok, _ in sorted_tokens[:keep]:
            if tok not in self.word2idx:
                idx = len(self.word2idx)
                self.word2idx[tok] = idx
                self.idx2word[idx] = tok

        self.fitted = True

    def encode(self, text: str, add_bos=True, add_eos=True):
        tokens = self.basic_tokenize(text)
        ids = []
        if add_bos:
            ids.append(self.word2idx[self.BOS])
        for t in tokens:
            ids.append(self.word2idx.get(t, self.word2idx[self.UNK]))
        if add_eos:
            ids.append(self.word2idx[self.EOS])
        return ids

    def decode(self, ids):
        toks = []
        skip = {self.PAD, self.BOS}
        stop = {self.EOS}
        for i in ids:
            tok = self.idx2word.get(int(i), self.UNK)
            if tok in stop:
                break
            if tok in skip:
                continue
            toks.append(tok)

        text = " ".join(toks)
        text = re.sub(r"\s+([.,!?;:])", r"\1", text)
        return text.strip()

    @property
    def vocab_size(self):
        return len(self.word2idx)

    def state_dict(self):
        return {
            "word2idx": self.word2idx,
            "idx2word": self.idx2word,
            "fitted": self.fitted,
        }

    def load_state_dict(self, state):
        self.word2idx = state["word2idx"]
        self.idx2word = {int(k): v for k, v in state["idx2word"].items()} if isinstance(next(iter(state["idx2word"].keys())), str) else state["idx2word"]
        self.fitted = state["fitted"]


class StreamingTextDataset(IterableDataset):
    """Builds autoregressive training pairs from streamed texts."""

    def __init__(self, data_processor: DataProcessor, tokenizer: Tokenizer, seq_len: int):
        super().__init__()
        self.data_processor = data_processor
        self.tokenizer = tokenizer
        self.seq_len = seq_len

    def __iter__(self):
        buffer = []
        for text in self.data_processor.stream_texts():
            ids = self.tokenizer.encode(text, add_bos=True, add_eos=True)
            buffer.extend(ids)
            while len(buffer) > self.seq_len:
                chunk = buffer[: self.seq_len + 1]
                x = torch.tensor(chunk[:-1], dtype=torch.long)
                y = torch.tensor(chunk[1:], dtype=torch.long)
                yield x, y
                # Sliding window with moderate overlap improves data efficiency
                del buffer[: self.seq_len // 2 or 1]


# ------------------------------
# Transformer model (Mini-GPT)
# ------------------------------
class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model должен делиться на num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, attn_mask=None):
        bsz, seqlen, _ = x.size()
        qkv = self.qkv_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(bsz, seqlen, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seqlen, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seqlen, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask == 0, float("-inf"))

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        context = torch.matmul(attn, v)
        context = context.transpose(1, 2).contiguous().view(bsz, seqlen, self.d_model)

        return self.out_proj(context)


class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, ff_dim, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, num_heads, dropout)
        self.drop1 = nn.Dropout(dropout)

        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model),
        )
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x, attn_mask=None):
        x = x + self.drop1(self.attn(self.ln1(x), attn_mask=attn_mask))
        x = x + self.drop2(self.ff(self.ln2(x)))
        return x


class TransformerModel(nn.Module):
    def __init__(self, vocab_size, d_model=256, num_layers=4, num_heads=4, seq_len=128, dropout=0.1, ff_dim=512):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.seq_len = seq_len

        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, ff_dim=ff_dim, dropout=dropout) for _ in range(num_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def causal_mask(self, seqlen, device):
        # Shape: [1, 1, T, T]
        mask = torch.tril(torch.ones(seqlen, seqlen, device=device, dtype=torch.uint8))
        return mask.unsqueeze(0).unsqueeze(0)

    def forward(self, idx):
        bsz, seqlen = idx.shape
        if seqlen > self.seq_len:
            raise ValueError(f"Длина последовательности {seqlen} больше max seq_len={self.seq_len}")

        pos = torch.arange(0, seqlen, device=idx.device).unsqueeze(0)
        x = self.token_emb(idx) + self.pos_emb(pos)
        x = self.drop(x)

        mask = self.causal_mask(seqlen, idx.device)
        for block in self.blocks:
            x = block(x, attn_mask=mask)

        x = self.ln_f(x)
        logits = self.head(x)
        return logits


# ------------------------------
# Trainer
# ------------------------------
@dataclass
class TrainConfig:
    epochs: int = 1
    batch_size: int = 8
    lr: float = 3e-4


class Trainer:
    def __init__(self, model, tokenizer, data_processor, device, log_fn=print):
        self.model = model
        self.tokenizer = tokenizer
        self.data_processor = data_processor
        self.device = device
        self.log = log_fn

        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=3e-4)
        self.criterion = nn.CrossEntropyLoss(ignore_index=self.tokenizer.word2idx[Tokenizer.PAD])

        self.stop_event = threading.Event()
        self.current_epoch = 0

    def set_lr(self, lr):
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def request_stop(self):
        self.stop_event.set()

    def clear_stop(self):
        self.stop_event.clear()

    def make_loader(self, seq_len, batch_size):
        ds = StreamingTextDataset(self.data_processor, self.tokenizer, seq_len=seq_len)
        return DataLoader(ds, batch_size=batch_size, num_workers=0, pin_memory=(self.device.type == "cuda"))

    def train(self, seq_len, config: TrainConfig):
        self.model.train()
        self.set_lr(config.lr)
        batch_size = config.batch_size

        for _ in range(config.epochs):
            if self.stop_event.is_set():
                self.log("Остановлено пользователем.")
                break

            self.current_epoch += 1
            self.log(f"Эпоха {self.current_epoch} началась. batch_size={batch_size}")

            epoch_start = time.time()
            tokens_processed = 0
            steps = 0
            avg_loss = 0.0

            while True:
                oom_happened = False
                loader = self.make_loader(seq_len, batch_size)
                try:
                    for x, y in loader:
                        if self.stop_event.is_set():
                            self.log("Остановлено пользователем.")
                            return

                        x = x.to(self.device, non_blocking=True)
                        y = y.to(self.device, non_blocking=True)

                        self.optimizer.zero_grad(set_to_none=True)
                        logits = self.model(x)
                        loss = self.criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                        self.optimizer.step()

                        steps += 1
                        avg_loss += (loss.item() - avg_loss) / steps
                        tokens_processed += x.numel()

                        if steps % 10 == 0:
                            elapsed = max(1e-6, time.time() - epoch_start)
                            tps = tokens_processed / elapsed
                            self.log(
                                f"Эпоха {self.current_epoch} | step {steps} | loss={avg_loss:.4f} | speed={tps:.1f} tok/s"
                            )

                        # safety cap for infinite IterableDataset epoch
                        if steps >= 2000:
                            break
                    break
                except RuntimeError as e:
                    if "out of memory" in str(e).lower() and batch_size > 1:
                        oom_happened = True
                        batch_size = max(1, batch_size // 2)
                        if self.device.type == "cuda":
                            torch.cuda.empty_cache()
                        self.log(f"OOM: уменьшаем batch_size до {batch_size} и пробуем снова.")
                    else:
                        raise
                finally:
                    del loader

                if not oom_happened:
                    break

            elapsed = max(1e-6, time.time() - epoch_start)
            tps = tokens_processed / elapsed
            self.log(f"Эпоха {self.current_epoch} завершена | loss={avg_loss:.4f} | speed={tps:.1f} tok/s")

    def save_checkpoint(self, path, model_config):
        ckpt = {
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "tokenizer": self.tokenizer.state_dict(),
            "model_config": model_config,
            "epoch": self.current_epoch,
        }
        torch.save(ckpt, path)

    @staticmethod
    def load_checkpoint(path, device):
        return torch.load(path, map_location=device)


# ------------------------------
# GUI
# ------------------------------
class AppGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Local Mini-GPT Trainer (Offline)")
        self.root.geometry("1100x800")

        self.data_processor = DataProcessor()
        self.tokenizer = Tokenizer()

        self.model = None
        self.trainer = None
        self.train_thread = None

        self.log_queue = queue.Queue()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self._build_ui()
        self._poll_logs()

        self.log(f"Устройство: {self.device}")
        if self.device.type == "cuda":
            self.log(f"GPU: {torch.cuda.get_device_name(0)}")

    def _build_ui(self):
        top_frame = ttk.Frame(self.root)
        top_frame.pack(fill=tk.X, padx=8, pady=8)

        ttk.Button(top_frame, text="Загрузить .json.gz", command=self.load_data_file).pack(side=tk.LEFT, padx=4)
        ttk.Button(top_frame, text="Начать обучение", command=self.start_training).pack(side=tk.LEFT, padx=4)
        ttk.Button(top_frame, text="Стоп", command=self.stop_training).pack(side=tk.LEFT, padx=4)
        ttk.Button(top_frame, text="Сохранить модель", command=self.save_model).pack(side=tk.LEFT, padx=4)
        ttk.Button(top_frame, text="Загрузить модель", command=self.load_model).pack(side=tk.LEFT, padx=4)

        params = ttk.LabelFrame(self.root, text="Параметры")
        params.pack(fill=tk.X, padx=8, pady=4)

        self.vars = {
            "vocab_size": tk.StringVar(value="8000"),
            "d_model": tk.StringVar(value="256"),
            "num_layers": tk.StringVar(value="4"),
            "num_heads": tk.StringVar(value="4"),
            "seq_len": tk.StringVar(value="128"),
            "ff_dim": tk.StringVar(value="512"),
            "dropout": tk.StringVar(value="0.1"),
            "batch_size": tk.StringVar(value="8"),
            "epochs": tk.StringVar(value="1"),
            "lr": tk.StringVar(value="0.0003"),
            "fit_texts": tk.StringVar(value="50000"),
            "temperature": tk.StringVar(value="1.0"),
            "max_gen_len": tk.StringVar(value="80"),
            "top_k": tk.StringVar(value="30"),
            "top_p": tk.StringVar(value="0.9"),
        }

        row1 = ttk.Frame(params)
        row1.pack(fill=tk.X, pady=3)
        row2 = ttk.Frame(params)
        row2.pack(fill=tk.X, pady=3)

        self._add_labeled_entry(row1, "vocab", "vocab_size")
        self._add_labeled_entry(row1, "d_model", "d_model")
        self._add_labeled_entry(row1, "layers", "num_layers")
        self._add_labeled_entry(row1, "heads", "num_heads")
        self._add_labeled_entry(row1, "seq_len", "seq_len")
        self._add_labeled_entry(row1, "ff_dim", "ff_dim")
        self._add_labeled_entry(row1, "dropout", "dropout")

        self._add_labeled_entry(row2, "batch", "batch_size")
        self._add_labeled_entry(row2, "epochs", "epochs")
        self._add_labeled_entry(row2, "lr", "lr")
        self._add_labeled_entry(row2, "fit_texts", "fit_texts")
        self._add_labeled_entry(row2, "temp", "temperature")
        self._add_labeled_entry(row2, "max_len", "max_gen_len")
        self._add_labeled_entry(row2, "top_k", "top_k")
        self._add_labeled_entry(row2, "top_p", "top_p")

        logs_frame = ttk.LabelFrame(self.root, text="Логи")
        logs_frame.pack(fill=tk.BOTH, expand=True, padx=8, pady=4)
        self.log_text = tk.Text(logs_frame, height=18, wrap=tk.WORD)
        self.log_text.pack(fill=tk.BOTH, expand=True)

        gen_frame = ttk.LabelFrame(self.root, text="Генерация")
        gen_frame.pack(fill=tk.BOTH, expand=False, padx=8, pady=4)

        ttk.Label(gen_frame, text="Промпт:").pack(anchor=tk.W)
        self.prompt_text = tk.Text(gen_frame, height=5, wrap=tk.WORD)
        self.prompt_text.pack(fill=tk.X, padx=4, pady=4)

        ttk.Button(gen_frame, text="Сгенерировать", command=self.generate_text).pack(anchor=tk.W, padx=4, pady=4)

        ttk.Label(gen_frame, text="Ответ:").pack(anchor=tk.W)
        self.output_text = tk.Text(gen_frame, height=8, wrap=tk.WORD)
        self.output_text.pack(fill=tk.X, padx=4, pady=4)

    def _add_labeled_entry(self, parent, label, var_key):
        frm = ttk.Frame(parent)
        frm.pack(side=tk.LEFT, padx=5)
        ttk.Label(frm, text=label).pack(anchor=tk.W)
        ttk.Entry(frm, textvariable=self.vars[var_key], width=10).pack(anchor=tk.W)

    def log(self, msg):
        timestamp = time.strftime("%H:%M:%S")
        self.log_queue.put(f"[{timestamp}] {msg}")

    def _poll_logs(self):
        while not self.log_queue.empty():
            line = self.log_queue.get_nowait()
            self.log_text.insert(tk.END, line + "\n")
            self.log_text.see(tk.END)
        self.root.after(100, self._poll_logs)

    def _read_int(self, key):
        return int(self.vars[key].get())

    def _read_float(self, key):
        return float(self.vars[key].get())

    def load_data_file(self):
        path = filedialog.askopenfilename(filetypes=[("JSON GZ", "*.json.gz")])
        if not path:
            return
        try:
            self.data_processor.set_file(path)
            sample_count = self.data_processor.estimate_samples(limit=2000)
            self.log(f"Загружен файл: {path}")
            self.log(f"Найдено минимум {sample_count} текстовых элементов в первых 2000 записях.")
        except Exception as e:
            messagebox.showerror("Ошибка загрузки", str(e))

    def build_model_and_trainer(self):
        if not self.data_processor.file_path:
            raise ValueError("Сначала загрузите .json.gz файл")

        vocab_size = self._read_int("vocab_size")
        fit_texts = self._read_int("fit_texts")

        if not self.tokenizer.fitted:
            self.log("Строим словарь токенов...")
            self.tokenizer.fit(self.data_processor.stream_texts(), vocab_size=vocab_size, max_texts=fit_texts)
            self.log(f"Tokenizer готов. Реальный vocab_size={self.tokenizer.vocab_size}")

        cfg = {
            "vocab_size": self.tokenizer.vocab_size,
            "d_model": self._read_int("d_model"),
            "num_layers": self._read_int("num_layers"),
            "num_heads": self._read_int("num_heads"),
            "seq_len": self._read_int("seq_len"),
            "dropout": self._read_float("dropout"),
            "ff_dim": self._read_int("ff_dim"),
        }

        self.model = TransformerModel(**cfg).to(self.device)
        self.trainer = Trainer(self.model, self.tokenizer, self.data_processor, self.device, log_fn=self.log)
        return cfg

    def start_training(self):
        if self.train_thread and self.train_thread.is_alive():
            self.log("Обучение уже запущено")
            return

        try:
            if self.model is None or self.trainer is None:
                model_cfg = self.build_model_and_trainer()
                self.log(f"Модель создана: {model_cfg}")

            self.trainer.clear_stop()

            train_cfg = TrainConfig(
                epochs=self._read_int("epochs"),
                batch_size=self._read_int("batch_size"),
                lr=self._read_float("lr"),
            )
            seq_len = self._read_int("seq_len")

            def worker():
                try:
                    self.trainer.train(seq_len=seq_len, config=train_cfg)
                    self.log("Поток обучения завершён")
                except Exception as e:
                    self.log(f"Ошибка обучения: {e}")

            self.train_thread = threading.Thread(target=worker, daemon=True)
            self.train_thread.start()
        except Exception as e:
            messagebox.showerror("Ошибка обучения", str(e))

    def stop_training(self):
        if self.trainer:
            self.trainer.request_stop()
            self.log("Запрошена остановка обучения")

    def save_model(self):
        if self.model is None or self.trainer is None:
            messagebox.showwarning("Внимание", "Нет модели для сохранения")
            return

        path = filedialog.asksaveasfilename(defaultextension=".pt", filetypes=[("PyTorch", "*.pt")])
        if not path:
            return

        model_cfg = {
            "vocab_size": self.tokenizer.vocab_size,
            "d_model": self._read_int("d_model"),
            "num_layers": self._read_int("num_layers"),
            "num_heads": self._read_int("num_heads"),
            "seq_len": self._read_int("seq_len"),
            "dropout": self._read_float("dropout"),
            "ff_dim": self._read_int("ff_dim"),
        }

        self.trainer.save_checkpoint(path, model_cfg)
        self.log(f"Модель сохранена: {path}")

    def load_model(self):
        path = filedialog.askopenfilename(filetypes=[("PyTorch", "*.pt")])
        if not path:
            return

        try:
            ckpt = Trainer.load_checkpoint(path, self.device)
            model_cfg = ckpt["model_config"]

            self.tokenizer = Tokenizer()
            self.tokenizer.load_state_dict(ckpt["tokenizer"])

            self.model = TransformerModel(**model_cfg).to(self.device)
            self.model.load_state_dict(ckpt["model_state"])

            self.trainer = Trainer(self.model, self.tokenizer, self.data_processor, self.device, log_fn=self.log)
            self.trainer.optimizer.load_state_dict(ckpt["optimizer_state"])
            self.trainer.current_epoch = ckpt.get("epoch", 0)

            self.vars["d_model"].set(str(model_cfg["d_model"]))
            self.vars["num_layers"].set(str(model_cfg["num_layers"]))
            self.vars["num_heads"].set(str(model_cfg["num_heads"]))
            self.vars["seq_len"].set(str(model_cfg["seq_len"]))
            self.vars["dropout"].set(str(model_cfg["dropout"]))
            self.vars["ff_dim"].set(str(model_cfg["ff_dim"]))
            self.vars["vocab_size"].set(str(model_cfg["vocab_size"]))

            self.log(f"Модель загружена: {path}")
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось загрузить модель: {e}")

    @torch.no_grad()
    def generate_text(self):
        if self.model is None:
            messagebox.showwarning("Внимание", "Сначала создайте/загрузите модель")
            return

        prompt = self.prompt_text.get("1.0", tk.END).strip()
        if not prompt:
            return

        self.model.eval()

        temperature = max(1e-5, self._read_float("temperature"))
        max_len = self._read_int("max_gen_len")
        top_k = self._read_int("top_k")
        top_p = self._read_float("top_p")
        seq_len = self._read_int("seq_len")

        ids = self.tokenizer.encode(prompt, add_bos=True, add_eos=False)
        x = torch.tensor(ids, dtype=torch.long, device=self.device).unsqueeze(0)

        for _ in range(max_len):
            x_cond = x[:, -seq_len:]
            logits = self.model(x_cond)[:, -1, :] / temperature
            probs = F.softmax(logits, dim=-1)

            if top_k > 0:
                values, indices = torch.topk(probs, min(top_k, probs.size(-1)))
                probs_filtered = torch.zeros_like(probs).scatter_(1, indices, values)
                probs = probs_filtered / probs_filtered.sum(dim=-1, keepdim=True)

            if 0 < top_p < 1.0:
                sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                cumulative = torch.cumsum(sorted_probs, dim=-1)
                mask = cumulative > top_p
                mask[..., 1:] = mask[..., :-1].clone()
                mask[..., 0] = False
                sorted_probs[mask] = 0.0
                probs = torch.zeros_like(probs).scatter_(1, sorted_idx, sorted_probs)
                probs = probs / probs.sum(dim=-1, keepdim=True)

            next_id = torch.multinomial(probs, num_samples=1)
            x = torch.cat([x, next_id], dim=1)

            if next_id.item() == self.tokenizer.word2idx[Tokenizer.EOS]:
                break

        text = self.tokenizer.decode(x[0].tolist())
        self.output_text.delete("1.0", tk.END)
        self.output_text.insert(tk.END, text)


def main():
    root = tk.Tk()
    app = AppGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
