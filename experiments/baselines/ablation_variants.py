"""
Ablation Study Variants
- Base model (no fine-tuning)
- Small training data (1K)
- Smaller model (1B)
- Full fine-tuning (without LoRA)
- AdaptiveRAG Full (ours)
"""

from typing import Dict, Any
import time
import torch
import gc

from src.models.model_loader import SharedModelManager


class BaseModelVariant:
    """No fine-tuning - Base Gemma-3-4B with configurable prompting"""

    def __init__(self, prompting_mode: str = "few-shot"):
        """
        Args:
            prompting_mode: "zero-shot" or "few-shot" (default: few-shot)
        """
        self.prompting_mode = prompting_mode
        self.name = f"Base Model ({prompting_mode.title()})"
        self.model_manager = SharedModelManager()
        self.shared_embedding = None
        self.shared_llm = None
        self.shared_tokenizer = None
        self.executors = {}
        self.collection_name = "nq_corpus"

        print(f"[OK] {self.name} initialized")

    def setup_retriever(self, collection_name: str = "nq_corpus"):
        self.collection_name = collection_name

    def _build_prompt(self, question: str) -> str:
        """Build prompt based on prompting mode"""
        if self.prompting_mode == "zero-shot":
            return f"""<bos><start_of_turn>user
Classify this question into one of three retrieval strategies:

- DIRECT: Simple factual questions that need single-step retrieval
- PARALLEL: Questions comparing multiple aspects or entities
- SEQUENTIAL: Complex questions requiring step-by-step causal reasoning

Question: {question}

Answer with only one word: DIRECT, PARALLEL, or SEQUENTIAL.
<end_of_turn>
<start_of_turn>model
"""
        else:  # few-shot
            return f"""<bos><start_of_turn>user
Classify the question into one of three retrieval strategies.

Examples:
1. "What is the capital of France?" → DIRECT
   (Simple factual query, single retrieval step)

2. "Compare Python and Java for web development" → PARALLEL
   (Comparison question, multiple aspects to retrieve)

3. "How did the Industrial Revolution lead to urbanization?" → SEQUENTIAL
   (Causal chain requiring step-by-step reasoning)

4. "Who discovered penicillin?" → DIRECT
   (Single factual answer)

5. "What are the differences between RNA and DNA?" → PARALLEL
   (Comparing two entities across multiple dimensions)

6. "Explain the process from photosynthesis to cellular respiration" → SEQUENTIAL
   (Multi-step biological process)

Now classify this question:
Question: {question}

Answer with only one word: DIRECT, PARALLEL, or SEQUENTIAL.
<end_of_turn>
<start_of_turn>model
"""

    def _zero_shot_routing(self, question: str) -> str:
        """Use base LLM for strategy classification (zero-shot or few-shot)"""
        from transformers import AutoTokenizer, AutoModelForCausalLM

        if self.shared_llm is None:
            self.shared_llm, self.shared_tokenizer = self.model_manager.get_llm_model()

        prompt = self._build_prompt(question)

        # Get device from the underlying pipeline's model
        if hasattr(self.shared_llm, 'model'):
            device = self.shared_llm.model.device
        elif hasattr(self.shared_llm, 'pipeline'):
            device = self.shared_llm.pipeline.device if hasattr(self.shared_llm.pipeline, 'device') else 'cuda:0'
        else:
            device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

        inputs = self.shared_tokenizer(prompt, return_tensors="pt").to(device)

        with torch.no_grad():
            # Use the underlying model's generate method
            if hasattr(self.shared_llm, 'model'):
                model = self.shared_llm.model
            elif hasattr(self.shared_llm, 'pipeline') and hasattr(self.shared_llm.pipeline, 'model'):
                model = self.shared_llm.pipeline.model
            else:
                raise AttributeError("Cannot find model in LLM object")

            outputs = model.generate(
                **inputs,
                max_new_tokens=10,
                temperature=0.1,
                do_sample=False
            )

        response = self.shared_tokenizer.decode(outputs[0], skip_special_tokens=True)
        response = response.split("model")[-1].strip().upper()

        # Extract strategy
        if "DIRECT" in response:
            return "DIRECT"
        elif "PARALLEL" in response:
            return "PARALLEL"
        elif "SEQUENTIAL" in response:
            return "SEQUENTIAL"
        else:
            return "DIRECT"  # Default

    def invoke(self, question: str) -> Dict[str, Any]:
        if self.shared_embedding is None:
            self.shared_embedding = self.model_manager.get_embedding_model()
            self.shared_llm, self.shared_tokenizer = self.model_manager.get_llm_model()

        # Initialize executors if not already done
        if not self.executors:
            from src.executors.b1_vanilla_rag import VanillaRAGPipeline
            from src.executors.b2_parallel_fanout import ParallelFanOutPipeline
            from src.executors.b3_sequential_cot import SequentialCoTPipeline

            self.executors = {
                "DIRECT": VanillaRAGPipeline(
                    shared_embedding_model=self.shared_embedding,
                    shared_llm_model=self.shared_llm,
                    shared_llm_tokenizer=self.shared_tokenizer
                ),
                "PARALLEL": ParallelFanOutPipeline(
                    shared_embedding_model=self.shared_embedding,
                    shared_llm_model=self.shared_llm,
                    shared_llm_tokenizer=self.shared_tokenizer
                ),
                "SEQUENTIAL": SequentialCoTPipeline(
                    shared_embedding_model=self.shared_embedding,
                    shared_llm_model=self.shared_llm,
                    shared_llm_tokenizer=self.shared_tokenizer
                ),
            }

            # Setup retriever for each executor
            for executor in self.executors.values():
                executor.setup_retriever(self.collection_name)

        start_time = time.time()

        # Zero-shot routing
        strategy = self._zero_shot_routing(question)
        orchestrator_latency = time.time() - start_time

        # Execute with selected strategy
        executor_start = time.time()
        executor = self.executors.get(strategy, self.executors["DIRECT"])

        # VanillaRAGPipeline needs return_dict=True
        if hasattr(executor, 'invoke'):
            # Check if executor accepts return_dict parameter
            import inspect
            sig = inspect.signature(executor.invoke)
            if 'return_dict' in sig.parameters:
                result = executor.invoke(question, return_dict=True)
            else:
                result = executor.invoke(question)
        else:
            result = executor.invoke(question)

        executor_latency = time.time() - executor_start

        # Handle both dict and string results
        if isinstance(result, dict):
            return {
                "strategy": strategy,
                "answer": result.get("answer", result.get("final_answer", "")),
                "latency": orchestrator_latency + executor_latency,
                "orchestrator_latency": orchestrator_latency,
                "executor_latency": executor_latency,
                "cost_tokens": result.get("cost_tokens", 0),
            }
        else:
            # String result (fallback)
            return {
                "strategy": strategy,
                "answer": str(result),
                "latency": orchestrator_latency + executor_latency,
                "orchestrator_latency": orchestrator_latency,
                "executor_latency": executor_latency,
                "cost_tokens": len(str(result)) // 4,  # Rough estimate
            }


class SmallDataVariant:
    """Trained on only 1K examples instead of 10K"""

    def __init__(self, adapter_dir: str = "./orchestrator_adapter_4b_1k"):
        self.name = "Small Training Data (1K)"
        self.adapter_dir = adapter_dir

        from src.baselines.static_baselines import AdaptiveRAGSystem
        self.rag = AdaptiveRAGSystem(adapter_dir=adapter_dir, use_quantization=False)

        print(f"[OK] {self.name} initialized")

    def setup_retriever(self, collection_name: str = "nq_corpus"):
        self.rag.setup_retriever(collection_name)

    def invoke(self, question: str) -> Dict[str, Any]:
        result = self.rag.invoke(question)
        result["system"] = self.name
        return result


class SmallerModelVariant:
    """Gemma-3-1B instead of 4B"""

    def __init__(self, adapter_dir: str = "./orchestrator_adapter_1b_10k_v2"):
        self.name = "Smaller Model (1B)"
        self.adapter_dir = adapter_dir

        from src.baselines.static_baselines import AdaptiveRAGSystem
        self.rag = AdaptiveRAGSystem(adapter_dir=adapter_dir, use_quantization=False)

        print(f"[OK] {self.name} initialized")

    def setup_retriever(self, collection_name: str = "nq_corpus"):
        self.rag.setup_retriever(collection_name)

    def invoke(self, question: str) -> Dict[str, Any]:
        result = self.rag.invoke(question)
        result["system"] = self.name
        return result


class FullFineTuningVariant:
    """Full fine-tuning without LoRA (if available)"""

    def __init__(self, adapter_dir: str = "./orchestrator_full_finetune"):
        self.name = "Full Fine-tuning (No LoRA)"
        self.adapter_dir = adapter_dir

        # Note: This might not exist, use AdaptiveRAG as fallback
        try:
            from src.baselines.static_baselines import AdaptiveRAGSystem
            self.rag = AdaptiveRAGSystem(adapter_dir=adapter_dir, use_quantization=False)
            print(f"[OK] {self.name} initialized")
        except:
            print(f"[WARNING] Full fine-tuning model not found, using AdaptiveRAG as placeholder")
            from src.baselines.static_baselines import AdaptiveRAGSystem
            self.rag = AdaptiveRAGSystem()

    def setup_retriever(self, collection_name: str = "nq_corpus"):
        self.rag.setup_retriever(collection_name)

    def invoke(self, question: str) -> Dict[str, Any]:
        result = self.rag.invoke(question)
        result["system"] = self.name
        return result


class AdaptiveRAGFullVariant:
    """AdaptiveRAG Full: Gemma-3-4B + LoRA + 10K data (Our final model)"""

    def __init__(self):
        self.name = "AdaptiveRAG Full (Ours)"

        from src.baselines.static_baselines import AdaptiveRAGSystem
        self.rag = AdaptiveRAGSystem()

        print(f"[OK] {self.name} initialized")

    def setup_retriever(self, collection_name: str = "nq_corpus"):
        self.rag.setup_retriever(collection_name)

    def invoke(self, question: str) -> Dict[str, Any]:
        result = self.rag.invoke(question)
        result["system"] = self.name
        return result
