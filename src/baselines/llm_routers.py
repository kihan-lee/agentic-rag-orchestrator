"""
LLM-based Routers for comparison with AdaptiveRAG System
- GPT4Router: Uses OpenAI GPT-4 for few-shot routing
- ReActRouter: Uses LLaMA-3-8B with ReAct prompting
"""

from typing import Dict, Any
import time
import torch
import gc


class GPT4Router:
    """
    GPT-4 based router using few-shot prompting
    Requires OpenAI API key in environment
    """

    def __init__(self):
        self.name = "GPT-4 Router"

        try:
            # Load .env file
            from dotenv import load_dotenv
            import os
            load_dotenv()  # Loads .env.example or .env

            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key or api_key == "your-api-key-here":
                print(f"[WARNING] OPENAI_API_KEY not set properly")
                print(f"[INFO] Please set your API key in .env.example file")
                self.available = False
                self.client = None
                return

            import openai
            self.client = openai.OpenAI(api_key=api_key)
            self.available = True
            print(f"[OK] {self.name} initialized with API key")
        except Exception as e:
            print(f"[WARNING] GPT-4 Router unavailable: {e}")
            self.available = False
            self.client = None

        # Few-shot examples
        self.few_shot_prompt = """You are a query routing assistant for a RAG system. Given a question, classify it into one of three strategies:

- DIRECT: Simple factual questions that can be answered with a single retrieval
- PARALLEL: Questions requiring comparison or multiple perspectives
- SEQUENTIAL: Complex questions needing step-by-step reasoning

Examples:
Q: "What is the capital of France?"
A: DIRECT

Q: "Compare the economies of Japan and Germany"
A: PARALLEL

Q: "Why did the Roman Empire fall and what were the consequences?"
A: SEQUENTIAL

Now classify this question (respond with ONLY the strategy name):
Q: "{question}"
A:"""

        # Initialize executors (lazy loading)
        from src.models.model_loader import SharedModelManager
        from src.executors.b1_vanilla_rag import VanillaRAGPipeline
        from src.executors.b2_parallel_fanout import ParallelFanOutPipeline
        from src.executors.b3_sequential_cot import SequentialCoTPipeline

        model_manager = SharedModelManager()
        embedding_model = model_manager.get_embedding_model()
        llm_model, llm_tokenizer = model_manager.get_llm_model()

        self.executor_direct = VanillaRAGPipeline(
            shared_embedding_model=embedding_model,
            shared_llm_model=llm_model,
            shared_llm_tokenizer=llm_tokenizer
        )

        self.executor_parallel = ParallelFanOutPipeline(
            max_parallel_agents=3,
            shared_embedding_model=embedding_model,
            shared_llm_model=llm_model,
            shared_llm_tokenizer=llm_tokenizer
        )

        self.executor_sequential = SequentialCoTPipeline(
            max_steps=4,
            shared_embedding_model=embedding_model,
            shared_llm_model=llm_model,
            shared_llm_tokenizer=llm_tokenizer
        )

    def setup_retriever(self, collection_name: str = "nq_corpus"):
        """Setup retrievers for all executors"""
        print(f"Vector DB '{collection_name}' 연결 중...")
        self.executor_direct.setup_retriever(collection_name)
        self.executor_parallel.setup_retriever(collection_name)
        self.executor_sequential.setup_retriever(collection_name)
        print(f"[OK] Retriever 준비 완료 (All Executors)")

    def _route(self, question: str) -> tuple[str, float, float]:
        """
        Route using GPT-4
        Returns: (strategy, routing_time, routing_cost)
        """
        if not self.available:
            # Fallback to DIRECT if API unavailable
            return "DIRECT", 0.0, 0.0

        start_time = time.time()

        try:
            response = self.client.chat.completions.create(
                model="gpt-4",
                messages=[
                    {"role": "user", "content": self.few_shot_prompt.format(question=question)}
                ],
                max_tokens=10,
                temperature=0
            )

            strategy = response.choices[0].message.content.strip().upper()
            routing_time = time.time() - start_time

            # GPT-4 cost calculation (approximate)
            # Input: $0.03 per 1K tokens, Output: $0.06 per 1K tokens
            input_tokens = response.usage.prompt_tokens
            output_tokens = response.usage.completion_tokens
            routing_cost = (input_tokens * 0.03 / 1000) + (output_tokens * 0.06 / 1000)

            # Validate strategy
            if strategy not in ["DIRECT", "PARALLEL", "SEQUENTIAL"]:
                strategy = "DIRECT"

            return strategy, routing_time, routing_cost

        except Exception as e:
            print(f"[ERROR] GPT-4 routing failed: {e}")
            return "DIRECT", time.time() - start_time, 0.0

    def invoke(self, question: str) -> Dict[str, Any]:
        """Execute query with GPT-4 routing"""
        start_time = time.time()

        # Route using GPT-4
        strategy, routing_time, routing_cost = self._route(question)

        # Execute with selected executor
        if strategy == "DIRECT":
            result = self.executor_direct.invoke(question, return_dict=True)
        elif strategy == "PARALLEL":
            result = self.executor_parallel.invoke(question)
            result["strategy"] = "PARALLEL"
        else:  # SEQUENTIAL
            result = self.executor_sequential.invoke(question)
            result["strategy"] = "SEQUENTIAL"

        total_latency = time.time() - start_time

        return {
            "system": self.name,
            "strategy": strategy,
            "question": question,
            "answer": result.get("answer", result.get("final_answer", "")),
            "latency": total_latency,
            "orchestrator_latency": routing_time,
            "executor_latency": total_latency - routing_time,
            "cost_tokens": result.get("cost_tokens", 0),
            "orchestrator_cost": routing_cost,
            "metadata": {"router": "GPT-4", "api_available": self.available}
        }


class ReActRouter:
    """
    ReAct-style router using LLaMA-3-8B
    Uses step-by-step reasoning to select strategy
    """

    def __init__(self, model_id: str = "meta-llama/Meta-Llama-3.1-8B-Instruct"):
        self.name = "ReAct Router"
        self.model_id = model_id

        # Load ReAct LLM (temporary for routing only)
        from transformers import AutoTokenizer, AutoModelForCausalLM

        self.react_tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.react_tokenizer.pad_token is None:
            self.react_tokenizer.pad_token = self.react_tokenizer.eos_token

        # Cache loader details so we can lazily recreate the router model when needed
        self._react_model_cls = AutoModelForCausalLM
        self._react_model_kwargs = {
            "device_map": "auto",
            "torch_dtype": torch.bfloat16,
        }
        self.react_model = None
        self._react_model_loaded_once = False

        self._ensure_react_model()
        print(f"[OK] {self.name} initialized")

        # ReAct prompt template
        self.react_prompt = """Thought: I need to classify this question into a RAG strategy.

Question: {question}

Available strategies:
- DIRECT: Simple factual questions (e.g., "What is X?")
- PARALLEL: Comparison or multi-aspect questions (e.g., "Compare X and Y")
- SEQUENTIAL: Complex reasoning questions (e.g., "Why X and what are consequences?")

Thought: Let me analyze this question step by step.
1. Is it asking for a simple fact? → DIRECT
2. Is it comparing or analyzing multiple things? → PARALLEL
3. Does it require causal reasoning or multiple steps? → SEQUENTIAL

Action: SELECT_STRATEGY
Strategy:"""

        # Initialize executors (will be loaded later)
        self.executor_direct = None
        self.executor_parallel = None
        self.executor_sequential = None
        self.executors_loaded = False

    def _ensure_react_model(self):
        """Load or reload the ReAct routing model only when required."""
        if self.react_model is not None:
            return

        action = "Loading" if not self._react_model_loaded_once else "Reloading"
        print(f"[ReAct] {action} {self.model_id}...")

        self.react_model = self._react_model_cls.from_pretrained(
            self.model_id,
            **self._react_model_kwargs,
        )

        self._react_model_loaded_once = True
        print("[OK] ReAct router model ready")

    def _load_executors(self):
        """Lazy load executors (after ReAct model is unloaded)"""
        if self.executors_loaded:
            return

        print("[ReAct] Loading executors...")
        from src.models.model_loader import SharedModelManager
        from src.executors.b1_vanilla_rag import VanillaRAGPipeline
        from src.executors.b2_parallel_fanout import ParallelFanOutPipeline
        from src.executors.b3_sequential_cot import SequentialCoTPipeline

        model_manager = SharedModelManager()
        embedding_model = model_manager.get_embedding_model()
        llm_model, llm_tokenizer = model_manager.get_llm_model()

        self.executor_direct = VanillaRAGPipeline(
            shared_embedding_model=embedding_model,
            shared_llm_model=llm_model,
            shared_llm_tokenizer=llm_tokenizer
        )

        self.executor_parallel = ParallelFanOutPipeline(
            max_parallel_agents=3,
            shared_embedding_model=embedding_model,
            shared_llm_model=llm_model,
            shared_llm_tokenizer=llm_tokenizer
        )

        self.executor_sequential = SequentialCoTPipeline(
            max_steps=4,
            shared_embedding_model=embedding_model,
            shared_llm_model=llm_model,
            shared_llm_tokenizer=llm_tokenizer
        )

        self.executors_loaded = True
        print("[OK] Executors loaded")

    def setup_retriever(self, collection_name: str = "nq_corpus"):
        """Setup retrievers for all executors"""
        self._load_executors()

        print(f"Vector DB '{collection_name}' 연결 중...")
        self.executor_direct.setup_retriever(collection_name)
        self.executor_parallel.setup_retriever(collection_name)
        self.executor_sequential.setup_retriever(collection_name)
        print(f"[OK] Retriever 준비 완료 (All Executors)")

    def _route(self, question: str) -> tuple[str, float]:
        """
        Route using ReAct prompting
        Returns: (strategy, routing_time)
        """
        start_time = time.time()

        self._ensure_react_model()

        # Format prompt
        prompt = self.react_prompt.format(question=question)

        # Generate with ReAct model
        inputs = self.react_tokenizer(prompt, return_tensors="pt").to(self.react_model.device)

        with torch.no_grad():
            outputs = self.react_model.generate(
                **inputs,
                max_new_tokens=20,
                do_sample=False,
                pad_token_id=self.react_tokenizer.pad_token_id
            )

        response = self.react_tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)

        # Extract strategy from response
        response_upper = response.strip().upper()
        if "PARALLEL" in response_upper:
            strategy = "PARALLEL"
        elif "SEQUENTIAL" in response_upper:
            strategy = "SEQUENTIAL"
        else:
            strategy = "DIRECT"

        routing_time = time.time() - start_time

        return strategy, routing_time

    def invoke(self, question: str) -> Dict[str, Any]:
        """Execute query with ReAct routing"""
        start_time = time.time()

        # Route using ReAct
        strategy, routing_time = self._route(question)

        # Unload ReAct model to free memory
        print(f"[ReAct] Unloading router model (Strategy: {strategy})...")
        self.react_model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

        # Load executors
        self._load_executors()

        # Execute with selected executor
        if strategy == "DIRECT":
            result = self.executor_direct.invoke(question, return_dict=True)
        elif strategy == "PARALLEL":
            result = self.executor_parallel.invoke(question)
            result["strategy"] = "PARALLEL"
        else:  # SEQUENTIAL
            result = self.executor_sequential.invoke(question)
            result["strategy"] = "SEQUENTIAL"

        total_latency = time.time() - start_time

        return {
            "system": self.name,
            "strategy": strategy,
            "question": question,
            "answer": result.get("answer", result.get("final_answer", "")),
            "latency": total_latency,
            "orchestrator_latency": routing_time,
            "executor_latency": total_latency - routing_time,
            "cost_tokens": result.get("cost_tokens", 0),
            "orchestrator_cost": 0.0,  # Self-hosted, no API cost
            "metadata": {"router": "ReAct", "model": self.model_id}
        }
