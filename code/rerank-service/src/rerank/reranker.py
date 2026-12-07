import os

import torch
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)
from typing import List
from .schemas import RerankRequest, RerankedItem 
import time


def load_reranker(model_path_or_name: str) -> "RerankerWrapper":
    """The reranker for this model, with the scoring protocol it speaks.

    Two protocols exist and they are not interchangeable. Qwen3-Reranker is a
    causal LM asked a yes/no question, scored from the logits of the "yes" and
    "no" tokens at the last position. Every other reranker worth having here --
    bge-reranker-v2-m3, jina-reranker-v2, mxbai-rerank -- is a cross-encoder:
    one (query, document) pair through an encoder with a classification head,
    one logit out. Loading one with the other's code does not fail cleanly; it
    produces numbers.

    Chosen from the checkpoint's own architecture rather than from a list of
    names, so a reranker nobody wrote down here still loads correctly if it is
    one of these two shapes. ``architectures`` is what a checkpoint says it is.
    """
    config = AutoConfig.from_pretrained(model_path_or_name)
    architectures = list(getattr(config, "architectures", None) or [])
    if any(a.endswith("ForSequenceClassification") for a in architectures):
        return CrossEncoderReranker(model_path_or_name)
    if any(a.endswith("ForCausalLM") for a in architectures):
        return QwenYesNoReranker(model_path_or_name)
    raise RuntimeError(
        f"{model_path_or_name} declares architectures {architectures or '(none)'}, which is "
        "neither a sequence-classification cross-encoder nor a causal LM. rerank-service "
        "has no scoring protocol for it; scoring it with either one would return numbers "
        "that mean nothing."
    )


class RerankerWrapper:
    """What every reranker here shares: the card, the batching, the ordering.

    A subclass supplies the protocol -- which AutoModel class loads it, how a
    (query, document) pair becomes a tensor, and how that tensor becomes a
    score. Everything about WHERE it runs and how much of it runs at once is
    the same either way, because that is a property of the 1080 Ti and of
    sharing the card with the embedding workers, not of the model.

    Construct through ``load_reranker``, which picks the subclass.
    """

    #: The AutoModel class this protocol loads through.
    AUTO_MODEL = AutoModel
    #: Which side the tokenizer pads on. A causal LM reads the LAST position,
    #: so its padding must go on the left or the score is read off a pad token.
    #: An encoder pools over the attention mask and does not care; right is the
    #: tokenizer's own default and the one its training used.
    PADDING_SIDE = "right"

    def __init__(self, model_path_or_name: str):

        # Check: CUDA verfügbar?
        # The first visible card, whole. `device_map="auto"` spread even the
        # 0.6B model over every card the job holds (seen on stage: 1.9 GB on
        # cuda:0 and 0.6 GB on cuda:1), which costs a CUDA context per card and
        # a device hop per batch, and contradicts placement.py, which reserves
        # the reranker on the first card only. CUDA_VISIBLE_DEVICES decides
        # which physical card "cuda:0" is.
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        self.model_name = model_path_or_name

        # Lädt das Modell aus Hugging Face Hub oder lokalem Verzeichnis
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path_or_name, padding_side=self.PADDING_SIDE
        )
        # fp32, not the checkpoint's bf16 or the fp16 it was loaded as until
        # 2026-09-16. Every card this runs on is a GTX 1080 Ti (Pascal, sm_61:
        # no tensor cores, fp16 at 1/64 rate), and there fp16 is the SLOW path.
        # Measured with this class on that card, 100 candidates of ~30 tokens,
        # RERANK_BATCH 16: fp16 38.7 ms/pair, fp32 22.5 ms/pair, fp32 with
        # logits_to_keep=1 (below) 18.0 ms/pair -- the "~31 ms/item" stage
        # reported was the fp16 number. Scores move by at most 3.7e-4 and the
        # order not at all. The price is the weights: 2.2 GiB on the card
        # instead of 1.1, which main.py's reserve and /gpus account for.
        # flash_attention_2 (the old TODO here) needs sm_80 and is not an option.
        #
        # The card, not the checkpoint, is the reason -- so it holds for a
        # cross-encoder too, and both subclasses load fp32.
        self.model = self._load(model_path_or_name)

        # The inputs are a query and a terminology term wrapped in a fixed
        # instruction: a few dozen tokens. 8192 was the model card's ceiling,
        # and with every pair of a request padded into ONE batch it let a
        # rerank of 100 candidates ask for 3.5 GiB of activations on a card
        # that had 750 MiB left (stage, 2026-09-06). Pairs are scored in
        # small batches and the sequence capped; a term longer than this is
        # truncated, which changes nothing for a code system's display text.
        self.max_length = int(os.environ.get("RERANK_MAX_TOKENS", "512"))
        self.batch_size = int(os.environ.get("RERANK_BATCH", "16"))

        self.task = 'Given a medical german or english term, identifiy semantic similar concepts that match the term in either of the languages'

    def _load(self, model_path_or_name: str, attempts: int = 4):
        """The model on the card, retried past accelerate's meta-device failure.

        `device_map={"": cuda:0}` loads through accelerate, which materialises
        the model on the meta device and copies the weights in; now and then
        that copy fails with "Cannot copy out of meta tensor; no data!" and
        leaves a model with no weights. core-lib's _load_model retries the same
        failure three times for the embedders and documents why; here it took
        int's job 11684 down (2026-09-16: the reranker loading beside two
        embedders on the first card, one bad load, the startup failed and the
        proxy waited out 1200 s). Retried; from the second attempt without
        accelerate at all -- a plain load into RAM and one .to(device), which
        has no meta tensors to fail on and costs half a second more.

        WITH A BACKOFF, since 2026-09-23. The failure is contention -- another
        thread in this process loading a model at the same time -- and the
        retries used to fire back to back, so all three landed inside the same
        contended window and the job failed every attempt rather than riding it
        out. main.py's _own_load_lock is the actual fix; this is what is left
        for contention the lock does not cover, so it waits before trying again.
        """
        last: Exception | None = None
        for attempt in range(1, attempts + 1):
            try:
                if attempt == 1:
                    model = self.AUTO_MODEL.from_pretrained(
                        model_path_or_name, device_map={"": str(self.device)}, dtype=torch.float32
                    )
                else:
                    model = self.AUTO_MODEL.from_pretrained(
                        model_path_or_name, dtype=torch.float32, low_cpu_mem_usage=False
                    ).to(self.device)
                return model.eval()
            except (NotImplementedError, RuntimeError) as e:
                if "meta tensor" not in str(e) and "meta device" not in str(e):
                    raise
                last = e
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                if attempt < attempts:
                    backoff = 2.0 * attempt
                    print(f"reranker load attempt {attempt} of {attempts} left the model on the "
                          f"meta device; retrying in {backoff:.0f}s")
                    time.sleep(backoff)
        raise RuntimeError(
            f"could not load {model_path_or_name} on {self.device} in {attempts} attempts: "
            f"the loader left it on the meta device every time. Last error: {last}"
        )

    def score_batch(self, query: str, documents: List[str]) -> List[float]:
        """Relevance of each document to the query, higher is better."""
        raise NotImplementedError

    def rerank(self, request: RerankRequest) -> List[RerankedItem]:

        start = time.time()
        
        # Extrahiere aus dem Request
        query = request.term
        documents = request.preliminaryResults

        # Small batches: the working set is bounded by RERANK_BATCH pairs of
        # RERANK_MAX_TOKENS, whatever the request's size, so the memory a
        # rerank needs is known at placement time instead of at request time.
        scores: List[float] = []
        for i in range(0, len(documents), self.batch_size):
            scores.extend(self.score_batch(query, documents[i : i + self.batch_size]))
        if self.device.type == "cuda":
            # Give the activations back: this process shares its card with
            # the embedding workers, and torch's cache would otherwise keep
            # the largest rerank's working set for the life of the job.
            torch.cuda.empty_cache()
        end = time.time()
        print(f"rerank: {len(documents)} pairs in {end - start:.3f}s")

        # Kombiniere Dokumente und Scores, sortiere absteigend nach Score
        reranked = sorted(zip(documents, scores), key=lambda x: x[1], reverse=True)
        
        # Rückgabe vorbereiten
        return [RerankedItem(doc=doc, score=score) for doc, score in reranked]


class QwenYesNoReranker(RerankerWrapper):
    """Qwen3-Reranker: a causal LM asked whether the document meets the query.

    The score is P("yes") against P("no") at the last position. The prompt is
    the model card's, verbatim -- it is part of what the checkpoint was trained
    on, not a knob.
    """

    AUTO_MODEL = AutoModelForCausalLM
    PADDING_SIDE = "left"

    def __init__(self, model_path_or_name: str):
        super().__init__(model_path_or_name)
        self.token_false_id = self.tokenizer.convert_tokens_to_ids("no")
        self.token_true_id = self.tokenizer.convert_tokens_to_ids("yes")
        self.prefix = "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n"
        self.suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        self.prefix_tokens = self.tokenizer.encode(self.prefix, add_special_tokens=False)
        self.suffix_tokens = self.tokenizer.encode(self.suffix, add_special_tokens=False)

    def format_instruction(self, instruction, query, doc):
        if instruction is None:
            instruction = 'Given a medical german or english term, identifiy semantic similar concepts that match the term in either of the languages'
        output = "<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}".format(instruction=instruction,query=query, doc=doc)
        return output
    
    def process_inputs(self, pairs):
        inputs = self.tokenizer(
            pairs, padding=False, truncation='longest_first',
            return_attention_mask=False, max_length=self.max_length - len(self.prefix_tokens) - len(self.suffix_tokens)
        )
        for i, ele in enumerate(inputs['input_ids']):
            inputs['input_ids'][i] = self.prefix_tokens + ele + self.suffix_tokens
        inputs = self.tokenizer.pad(inputs, padding=True, return_tensors="pt", max_length=self.max_length)
        for key in inputs:
            inputs[key] = inputs[key].to(self.model.device)
        return inputs
    
    @torch.no_grad()
    def compute_logits(self, inputs, **kwargs):
        # Only the last position's logits are read, so only they are computed.
        # Without logits_to_keep the forward projects EVERY position onto the
        # 151k-token vocabulary (a quarter of the model's parameters, applied
        # ~30 times more often than needed) and the slice threw the rest away:
        # a fifth of the rerank's time at batch 16, and 6.5 GiB of logits for
        # a batch of 100, which is what made 200 candidates OOM an 11 GB card.
        batch_scores = self.model(**inputs, logits_to_keep=1).logits[:, -1, :]
        true_vector = batch_scores[:, self.token_true_id]
        false_vector = batch_scores[:, self.token_false_id]
        batch_scores = torch.stack([false_vector, true_vector], dim=1)
        batch_scores = torch.nn.functional.log_softmax(batch_scores, dim=1)
        scores = batch_scores[:, 1].exp().tolist()
        return scores

    def score_batch(self, query: str, documents: List[str]) -> List[float]:
        pairs = [self.format_instruction(self.task, query, doc) for doc in documents]
        return self.compute_logits(self.process_inputs(pairs))


class CrossEncoderReranker(RerankerWrapper):
    """A sequence-classification cross-encoder: bge-reranker-v2-m3 and its kind.

    The query and the document are one tokenized pair, the head emits one
    logit, and that logit IS the ranking. Sigmoid only to put it in [0, 1] like
    the yes/no protocol's probability -- it is monotonic, so it changes no
    order, and it keeps /rerank's scores comparable between the two.

    No instruction and no prompt. These models were trained on bare pairs;
    wrapping the query in the task string the Qwen protocol uses would be
    feeding them something they never saw.
    """

    AUTO_MODEL = AutoModelForSequenceClassification

    @torch.no_grad()
    def score_batch(self, query: str, documents: List[str]) -> List[float]:
        inputs = self.tokenizer(
            [query] * len(documents),
            documents,
            padding=True,
            truncation="longest_first",
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.model.device)
        logits = self.model(**inputs).logits
        # One label is the reranker head; more than one would be a classifier
        # that happens to load, and its "score" would be an arbitrary column.
        if logits.shape[-1] != 1:
            raise RuntimeError(
                f"{self.model_name} has a {logits.shape[-1]}-label classification head; a "
                "reranker's is one logit. Refusing to rank on an arbitrary column."
            )
        return torch.sigmoid(logits.view(-1)).float().tolist()
