"""CPU stand-in for `unsloth` (tests only; tests/test_unsloth_impl.py puts this directory on
sys.path / PYTHONPATH). It reproduces what train_prism's unsloth path relies on, not Unsloth's
kernels: FastModel.from_pretrained returns a Gemma4ForCausalLM whose `.model` is the text decoder
(loaded like openjev.prism.gemma_text_backbone, so the weights equal the hf path's), and
FastModel.get_peft_model wraps the OUTER model with PEFT (adapter keys get the extra `model.`)
after reseeding the RNG, as unsloth's transformers_set_seed(random_state) does."""
import torch

__version__ = "fake"
CALLS = []           # (name, kwargs) of every call, for assertions


class FastModel:
    @staticmethod
    def from_pretrained(model_name, max_seq_length=2048, dtype=None, load_in_4bit=False,
                        full_finetuning=False, text_only=False, **kw):
        from transformers import Gemma4ForCausalLM

        from openjev.prism import gemma_text_backbone
        CALLS.append(("from_pretrained", {"model_name": model_name, "max_seq_length": max_seq_length,
                                          "dtype": dtype, "load_in_4bit": load_in_4bit,
                                          "text_only": text_only, **kw}))
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            # Like Unsloth's loader (distributed_function: rank 0 broadcasts its compiled-cache
            # decision): a collective, so every rank must load at the same time.
            box = [("cache", dist.get_rank())]
            dist.broadcast_object_list(box, src=0)
            if box[0] != ("cache", 0):
                raise ValueError(f"rank {dist.get_rank()}: broadcast desync {box[0]}")
            dist.barrier()
        text = gemma_text_backbone(model_name, dtype=dtype or torch.float32, convert=True)
        outer = Gemma4ForCausalLM(text.config)
        outer.model = text
        outer.to(dtype or torch.float32)
        return outer, None

    @staticmethod
    def get_peft_model(model, r=16, target_modules=None, lora_alpha=16, lora_dropout=0.0,
                       bias="none", use_gradient_checkpointing="unsloth", random_state=3407, **kw):
        from peft import LoraConfig, get_peft_model
        CALLS.append(("get_peft_model", {"r": r, "lora_alpha": lora_alpha, "target_modules": target_modules,
                                         "use_gradient_checkpointing": use_gradient_checkpointing,
                                         "random_state": random_state, **kw}))
        torch.manual_seed(random_state)
        peft = get_peft_model(model, LoraConfig(r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                                                target_modules=target_modules, bias=bias))
        if use_gradient_checkpointing:
            model.model.gradient_checkpointing_enable()
        return peft
