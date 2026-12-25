"""Paired inference. Adapted from Binoculars and Fast-DetectGPT. See licenses/."""

from pathlib import Path

BASE = "Qwen/Qwen2.5-7B"
INSTRUCT = "Qwen/Qwen2.5-7B-Instruct"
BERT = "yuchuantian/AIGC_detector_zhv3"


def bert_tokenizer(offline):
    from transformers import BertTokenizer

    return BertTokenizer.from_pretrained(BERT, local_files_only=offline)


def download(model, revision, offline):
    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo_id=model,
        revision=revision,
        local_files_only=offline,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken"],
    )


def score_logits(observer, performer, ids, method="both"):
    """Unpadded single sequence, matching the Binoculars last-position convention."""
    import torch

    if observer.shape != performer.shape or observer.shape[0] != len(ids) or len(ids) < 2:
        raise ValueError("Expected equal [tokens, vocabulary] logits and at least two tokens")
    # Keep reductions in FP32 and bound temporary allocations for the large Qwen vocabulary.
    totals = torch.zeros(4, dtype=torch.float64, device=observer.device)
    for pos in range(0, len(ids), 32):
        stop = min(pos + 32, len(ids))
        p = observer[pos:stop].float().softmax(dim=-1)
        log_q = performer[pos:stop].float().log_softmax(dim=-1)
        mean = (p * log_q).sum(dim=-1)
        target = ids[pos + 1 : stop + 1]
        actual = log_q[: len(target)].gather(1, target[:, None]).flatten()
        err = log_q - mean[:, None]
        variance = (p * err.square()).sum(dim=-1)
        totals[0] += actual.sum(dtype=torch.float64)
        totals[1] += mean.sum(dtype=torch.float64)
        totals[2] += mean[: len(target)].sum(dtype=torch.float64)
        totals[3] += variance[: len(target)].sum(dtype=torch.float64)
    actual, all_mean, expected, variance = totals.tolist()
    scores = {}
    if method in ("both", "binoculars"):
        scores["bino_score"] = (actual / (len(ids) - 1)) / (all_mean / len(ids))
    if method in ("both", "fast-detect-gpt"):
        if variance <= 0:
            raise ValueError("Zero reference variance")
        scores["crit"] = (actual - expected) / variance**0.5
    return scores


class Pair:
    """Two models, two forward passes per unit for both raw statistics."""

    def __init__(self, args):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as hf_version

        device = args.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA unavailable. Use --device cpu or install a CUDA PyTorch build.")
        self.device = device
        self.staged = device == "cuda" and args.placement == "staged"
        self.method = args.method
        self.max_tokens = args.max_tokens
        self.models = []
        self.metadata = {
            "device": device,
            "torch": str(torch.__version__),
            "transformers": hf_version,
            "revisions": [],
        }
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.tokenizer = None
        for model, revision in [
            (args.observer, args.observer_revision),
            (args.performer, args.performer_revision),
        ]:
            opts = {"local_files_only": args.offline, "trust_remote_code": False}
            if not Path(model).is_dir():
                opts["revision"] = revision
            tok = AutoTokenizer.from_pretrained(model, **opts)
            if self.tokenizer is None:
                self.tokenizer = tok
            elif tok.get_vocab() != self.tokenizer.get_vocab():
                raise ValueError("Observer and performer must have identical vocabularies")
            model_obj = AutoModelForCausalLM.from_pretrained(
                model, dtype=dtype, use_safetensors=True, **opts
            ).eval()
            if not self.staged:
                model_obj.to(device)
            self.models.append(model_obj)
            revision_id = getattr(model_obj.config, "_commit_hash", None)
            if Path(model).is_dir():
                # Track local file changes without reading multi-GB shards twice.
                from .storage import digest

                revision_id = digest(
                    [
                        (p.name, p.stat().st_size, p.stat().st_mtime_ns)
                        for p in sorted(Path(model).iterdir())
                        if p.is_file()
                    ]
                )
            self.metadata["revisions"].append(revision_id)

    def __call__(self, text):
        import torch

        ids = self.tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids
        original = ids.shape[1]
        if original < 2:
            raise ValueError("Fewer than two tokens")
        ids = ids[:, : self.max_tokens].to(self.device)
        logits = []
        with torch.inference_mode():
            for model in self.models:
                try:
                    if self.staged:
                        model.to(self.device)
                    logits.append(model(input_ids=ids, use_cache=False).logits[0])
                finally:
                    if self.staged:
                        model.to("cpu")
            result = score_logits(*logits, ids[0], self.method)
        return dict(
            result, tokens=ids.shape[1], original_tokens=original, truncated=original > ids.shape[1]
        )
