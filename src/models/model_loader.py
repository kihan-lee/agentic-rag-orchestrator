"""
공통 모델 로더
모든 파이프라인에서 사용하는 모델 로딩 로직을 통합 관리합니다.
"""

import torch
from typing import Optional, Tuple
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    pipeline
)
from langchain_huggingface import HuggingFacePipeline, HuggingFaceEmbeddings
from peft import PeftModel

from src.settings import config


class ModelLoader:
    """모델 로딩 로직을 담당하는 유틸리티 클래스"""

    @staticmethod
    def create_quantization_config(
        load_in_4bit: bool = True,
        compute_dtype: str = "float16",
        quant_type: str = "nf4",
        use_double_quant: bool = False
    ) -> BitsAndBytesConfig:
        """
        4-bit 양자화 설정을 생성합니다.

        Args:
            load_in_4bit: 4비트 양자화 사용 여부
            compute_dtype: 연산 dtype ("float16" 또는 "bfloat16")
            quant_type: 양자화 타입 ("nf4" 또는 "fp4")
            use_double_quant: 이중 양자화 사용 여부
        """
        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16
        }

        return BitsAndBytesConfig(
            load_in_4bit=load_in_4bit,
            bnb_4bit_compute_dtype=dtype_map.get(compute_dtype, torch.float16),
            bnb_4bit_quant_type=quant_type,
            bnb_4bit_use_double_quant=use_double_quant
        )

    @staticmethod
    def load_embedding_model(
        model_id: Optional[str] = None,
        device: str = "cuda"
    ) -> HuggingFaceEmbeddings:
        """
        임베딩 모델을 로드합니다.

        Args:
            model_id: 모델 ID (None이면 config에서 가져옴)
            device: 디바이스 ("cuda" 또는 "cpu")
        """
        model_id = model_id or config.settings.model_settings.embedding_model_id
        print(f"임베딩 모델 로드 중: {model_id}...")

        model = HuggingFaceEmbeddings(
            model_name=model_id,
            model_kwargs={"device": device},
            encode_kwargs={"normalize_embeddings": True},
        )

        print("[OK] 임베딩 모델 로드 완료")
        return model

    @staticmethod
    def load_llm_model(
        model_id: Optional[str] = None,
        quantization_config: Optional[BitsAndBytesConfig] = None,
        max_new_tokens: int = 512,
        use_config_quantization: bool = True
    ) -> Tuple[HuggingFacePipeline, AutoTokenizer]:
        """
        LLM 모델을 로드하고 HuggingFacePipeline로 래핑합니다.

        Args:
            model_id: 모델 ID (None이면 config에서 가져옴)
            quantization_config: 양자화 설정 (None이면 config 또는 기본값 사용)
            max_new_tokens: 최대 생성 토큰 수
            use_config_quantization: config.yaml의 quantization 설정 사용 여부
        """
        model_id = model_id or config.settings.model_settings.llm_model_id
        print(f"LLM 로드 중: {model_id}...")

        # Quantization config 설정
        if quantization_config is None:
            if use_config_quantization:
                quantization_params = config.settings.quantization_config.model_dump()
                if quantization_params.get("bnb_4bit_compute_dtype") == "float16":
                    quantization_params["bnb_4bit_compute_dtype"] = torch.float16
                quantization_config = BitsAndBytesConfig(
                    **quantization_params,
                    llm_int8_enable_fp32_cpu_offload=True  # CPU offload 활성화
                )
            else:
                quantization_config = ModelLoader.create_quantization_config()

        # 토크나이저 로드
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        # Gemma 모델은 이미 pad_token(0)이 있으므로 변경하지 않음
        # pad_token=eos_token 설정 시 generation에서 문제 발생 가능
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.unk_token  # eos가 아닌 unk 사용
        tokenizer.padding_side = "right"

        # 모델 로드 with CPU offloading
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            device_map="auto",
            quantization_config=quantization_config,
            max_memory={0: "20GB", "cpu": "30GB"},  # GPU/CPU 메모리 제한
            offload_folder="./offload_cache"  # CPU offload 캐시 폴더
        )

        # Pipeline 생성
        pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            top_k=50,
            repetition_penalty=1.1,
            return_full_text=False
        )

        # HuggingFacePipeline with model_kwargs for better control
        llm = HuggingFacePipeline(
            pipeline=pipe,
            model_kwargs={
                "max_new_tokens": max_new_tokens,
                "do_sample": True,
                "temperature": 0.7
            }
        )

        print("[OK] LLM 로드 완료")
        return llm, tokenizer

    @staticmethod
    def load_judge_model(
        model_id: Optional[str] = None,
        max_new_tokens: int = 256
    ) -> Tuple[HuggingFacePipeline, AutoTokenizer]:
        """
        Judge 모델을 로드합니다 (평가용).

        Args:
            model_id: 모델 ID (None이면 evaluation_settings에서 가져옴)
            max_new_tokens: 최대 생성 토큰 수
        """
        model_id = model_id or config.settings.evaluation_settings.judge_model_id
        print(f"Judge 모델 로드 중: {model_id}...")

        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            llm_int8_enable_fp32_cpu_offload=True  # CPU offload 활성화
        )

        tokenizer = AutoTokenizer.from_pretrained(model_id)
        # Gemma 모델은 이미 pad_token(0)이 있으므로 변경하지 않음
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.unk_token  # eos가 아닌 unk 사용

        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            device_map="auto",
            quantization_config=quantization_config,
            max_memory={0: "20GB", "cpu": "30GB"},
            offload_folder="./offload_cache"
        )

        pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            return_full_text=False
        )

        llm = HuggingFacePipeline(
            pipeline=pipe,
            model_kwargs={
                "max_new_tokens": max_new_tokens,
                "do_sample": True,
                "temperature": 0.7
            }
        )

        print("[OK] Judge 모델 로드 완료")
        return llm, tokenizer

    @staticmethod
    def load_orchestrator_model(
        model_id: Optional[str] = None,
        adapter_dir: Optional[str] = None,
        quantization_config: Optional[BitsAndBytesConfig] = None,
        for_training: bool = False
    ):
        """
        Orchestrator 모델을 로드합니다 (추론 또는 훈련용).

        Args:
            model_id: 기본 모델 ID (None이면 training_settings에서 가져옴)
            adapter_dir: LoRA 어댑터 경로 (추론 시 사용)
            quantization_config: 양자화 설정
            for_training: 훈련용 모델 여부 (False면 추론용)

        Returns:
            for_training=True: (model, tokenizer)
            for_training=False: (peft_model, tokenizer)
        """
        model_id = model_id or config.settings.training_settings.orchestrator_model_id

        if for_training:
            print(f"Orchestrator 모델 로드 중 (훈련용): {model_id}...")
        else:
            print(f"Orchestrator 모델 로드 중 (추론용): {model_id}...")

        # Quantization config
        if quantization_config is None:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
                llm_int8_enable_fp32_cpu_offload=True  # CPU offload 활성화
            )

        # 토크나이저 로드
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        # Gemma-3는 이미 pad_token이 있으므로 변경 불필요
        # 기존 코드(pad_token=eos_token)는 SFTTrainer에서 eos를 loss 계산에서 제외시킴
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.unk_token  # eos가 아닌 unk 사용
        tokenizer.padding_side = "right"

        # 기본 모델 로드 with CPU offloading
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=quantization_config,
            device_map="auto",
            max_memory={0: "20GB", "cpu": "30GB"},
            offload_folder="./offload_cache"
        )

        if for_training:
            model.config.use_cache = False
            print("[OK] Orchestrator 모델 로드 완료 (훈련용)")
            return model, tokenizer
        else:
            # 추론용: LoRA 어댑터 로드
            if adapter_dir is None:
                adapter_dir = config.settings.training_settings.orchestrator_adapter_dir

            print(f"  LoRA 어댑터 로드 중: {adapter_dir}...")
            peft_model = PeftModel.from_pretrained(model, adapter_dir)
            peft_model.eval()

            print("[OK] Orchestrator 모델 로드 완료 (추론용, PEFT 적용)")
            return peft_model, tokenizer


class SharedModelManager:
    """
    싱글톤 패턴으로 모델을 전역에서 공유하는 매니저
    메모리 효율을 위해 LLM과 임베딩 모델을 한 번만 로드합니다.
    """
    _instance = None
    _embedding_model = None
    _llm_model = None
    _llm_tokenizer = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def get_embedding_model(self, model_id: Optional[str] = None, device: str = "cuda"):
        """임베딩 모델을 가져옵니다 (이미 로드되었으면 재사용)"""
        if self._embedding_model is None:
            print("[Shared] 임베딩 모델 최초 로드...")
            self._embedding_model = ModelLoader.load_embedding_model(model_id, device)
        else:
            print("[Shared] 기존 임베딩 모델 재사용")
        return self._embedding_model

    def get_llm_model(
        self,
        model_id: Optional[str] = None,
        quantization_config: Optional[BitsAndBytesConfig] = None,
        max_new_tokens: int = 512
    ):
        """LLM 모델을 가져옵니다 (이미 로드되었으면 재사용)"""
        if self._llm_model is None or self._llm_tokenizer is None:
            print("[Shared] LLM 모델 최초 로드...")
            self._llm_model, self._llm_tokenizer = ModelLoader.load_llm_model(
                model_id, quantization_config, max_new_tokens
            )
        else:
            print("[Shared] 기존 LLM 모델 재사용")
        return self._llm_model, self._llm_tokenizer

    def clear_models(self):
        """로드된 모델들을 메모리에서 해제합니다"""
        print("[Shared] 모델 메모리 해제 중...")
        self._embedding_model = None
        self._llm_model = None
        self._llm_tokenizer = None
        torch.cuda.empty_cache()
        print("[OK] 모델 메모리 해제 완료")


# 편의 함수들
def load_embedding_model(model_id: Optional[str] = None, device: str = "cuda"):
    """임베딩 모델 로드"""
    return ModelLoader.load_embedding_model(model_id, device)


def load_llm_model(
    model_id: Optional[str] = None,
    quantization_config: Optional[BitsAndBytesConfig] = None,
    max_new_tokens: int = 512
):
    """LLM 모델 로드"""
    return ModelLoader.load_llm_model(model_id, quantization_config, max_new_tokens)


def load_judge_model(model_id: Optional[str] = None, max_new_tokens: int = 256):
    """Judge 모델 로드"""
    return ModelLoader.load_judge_model(model_id, max_new_tokens)


def load_orchestrator_model(
    model_id: Optional[str] = None,
    adapter_dir: Optional[str] = None,
    for_training: bool = False
):
    """Orchestrator 모델 로드"""
    return ModelLoader.load_orchestrator_model(model_id, adapter_dir, for_training=for_training)
