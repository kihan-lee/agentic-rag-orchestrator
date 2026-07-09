"""
Gemma3-1B 기반 Orchestrator 훈련 및 추론 모듈
LoRA를 사용한 효율적인 파인튜닝 지원
"""

import pandas as pd
import torch
from pathlib import Path
from typing import Optional, Dict, Any
from datasets import Dataset
from transformers import TrainingArguments, TrainerCallback
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer

from src.settings import config
from src.models.model_loader import ModelLoader

try:
    from mlflow_config import get_tracker
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    print("[WARNING] MLflow not available. Training will proceed without logging.")


class MLflowCallback(TrainerCallback):
    """학습 중 메트릭을 MLflow로 전송하는 콜백"""

    def __init__(self, tracker):
        self.tracker = tracker

    def on_log(self, args, state, control, logs=None, **kwargs):
        """로그 발생 시 MLflow로 전송"""
        if logs:
            # step 정보 추출
            step = state.global_step

            # 메트릭 전송 (loss, learning_rate 등)
            metrics = {}
            for key, value in logs.items():
                if isinstance(value, (int, float)):
                    metrics[key] = value

            if metrics:
                self.tracker.log_metrics(metrics, step=step)


class OrchestratorTrainer:
    """Orchestrator 모델 훈련을 담당하는 클래스"""

    def __init__(self):
        self.config = config.settings.training_settings
        self.model = None
        self.tokenizer = None
        self.trainer = None

    def prepare_dataset(self) -> Dataset:
        """학습 데이터 로드"""
        data_path = Path(self.config.training_data_path)
        if not data_path.exists():
            raise FileNotFoundError(f"학습 데이터를 찾을 수 없습니다: {data_path.resolve()}")

        df = pd.read_csv(data_path)
        print(f"[OK] 학습 데이터 로드 완료: {len(df)}개 샘플")
        print(f"  전략별 분포: {df['label'].value_counts().to_dict()}")
        return Dataset.from_pandas(df)

    @staticmethod
    def formatting_func(example: Dict[str, str]) -> str:
        """
        학습 데이터를 Gemma3 instruction 형식으로 변환
        """
        system_prompt = (
            "Classify the query into ONE word: DIRECT, PARALLEL, or SEQUENTIAL.\n"
            "DIRECT: Simple factual questions.\n"
            "PARALLEL: Compare/analyze multiple aspects.\n"
            "SEQUENTIAL: Multi-step causal reasoning.\n"
            "Answer with ONLY ONE WORD."
        )

        return (
            f"<start_of_turn>user\n"
            f"{system_prompt}\n\n"
            f"Query: \"{example['query']}\"\n\n"
            f"Answer:<end_of_turn>\n"
            f"<start_of_turn>model\n"
            f"{example['label']}<end_of_turn>"
        )

    def setup_model(self):
        """모델 및 토크나이저 로드, LoRA 설정 적용"""
        print("\n[1/3] 모델 및 토크나이저 로드 중...")

        # 공통 모델 로더 사용
        self.model, self.tokenizer = ModelLoader.load_orchestrator_model(
            for_training=True
        )

        print("\n[2/3] LoRA 설정 적용 중...")
        self.model = prepare_model_for_kbit_training(self.model)

        lora_config = LoraConfig(
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            lora_dropout=self.config.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
        )

        self.model = get_peft_model(self.model, lora_config)
        self.model.print_trainable_parameters()

    def train(self, dataset: Dataset, mlflow_tracker=None) -> str:
        """
        모델 훈련 실행

        Args:
            dataset: 학습 데이터셋
            mlflow_tracker: MLflow tracker (optional)

        Returns:
            저장된 어댑터 경로
        """
        print("\n[3/3] 학습 설정 및 시작...")

        training_args = TrainingArguments(
            output_dir=self.config.orchestrator_adapter_dir,
            per_device_train_batch_size=self.config.per_device_train_batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            learning_rate=self.config.learning_rate,
            num_train_epochs=self.config.num_train_epochs,
            logging_steps=self.config.logging_steps,
            warmup_steps=getattr(self.config, 'warmup_steps', 50),
            save_steps=getattr(self.config, 'save_steps', 100),
            bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8,
            fp16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] < 8,
            save_strategy="steps",
            save_total_limit=3,
            report_to="none",
            dataloader_pin_memory=False,
            gradient_checkpointing=True,
            optim="adamw_torch",
            remove_unused_columns=False,
            lr_scheduler_type="cosine",
            weight_decay=getattr(self.config, 'weight_decay', 0.01),  # 정규화
        )

        # MLflow callback 추가
        callbacks = []
        if mlflow_tracker:
            callbacks.append(MLflowCallback(mlflow_tracker))

        self.trainer = SFTTrainer(
            model=self.model,
            args=training_args,
            train_dataset=dataset,
            formatting_func=self.formatting_func,
            processing_class=self.tokenizer,
            callbacks=callbacks,
        )

        print("\n" + "=" * 80)
        print("학습 시작...")
        print("=" * 80)

        self.trainer.train()

        output_dir = self.config.orchestrator_adapter_dir
        self.trainer.save_model(output_dir)

        print("\n" + "=" * 80)
        print(f"[OK] 학습 완료! 모델 저장 위치: {output_dir}")
        print("=" * 80)

        # 학습된 모델을 inference 모드로 재로드하여 테스트
        print("\n학습된 모델 테스트 중 (inference 모드로 재로드)...")

        # 기존 학습 모델 메모리 해제
        del self.model
        del self.tokenizer
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

        # Inference 모드로 로드
        from src.orchestrator.gemma3 import OrchestratorInference
        inference = OrchestratorInference(adapter_dir=output_dir, use_quantization=True)

        test_queries = [
            ("What is the capital of France?", "DIRECT"),
            ("Compare Python and Java", "PARALLEL"),
            ("How did World War I lead to World War II?", "SEQUENTIAL")
        ]

        for query, expected in test_queries:
            predicted = inference.predict(query)
            result = "[OK]" if predicted == expected else "[X]"
            print(f"  {result} {query[:40]}... => {predicted} (expected: {expected})")

        print("\n" + "=" * 80)

        return output_dir


class OrchestratorInference:
    """Orchestrator 모델 추론을 담당하는 클래스"""

    def __init__(self, adapter_dir: Optional[str] = None, use_quantization: bool = True):
        """
        Args:
            adapter_dir: LoRA 어댑터 경로 (None이면 config에서 가져옴)
            use_quantization: 양자화 사용 여부 (False면 bfloat16 사용)
        """
        self.adapter_dir = adapter_dir or config.settings.training_settings.orchestrator_adapter_dir
        self.use_quantization = use_quantization
        self.model = None
        self.tokenizer = None
        self._load_model()

    def _load_model(self):
        """학습된 모델 로드 (PEFT 모델 그대로 사용)"""
        print(f"Orchestrator 추론 모델 로드 중...")

        if not self.use_quantization:
            # 양자화 없이 로드 (더 정확하지만 메모리 많이 사용)
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from peft import PeftModel

            self.tokenizer = AutoTokenizer.from_pretrained(config.settings.training_settings.orchestrator_model_id)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.unk_token
            self.tokenizer.padding_side = "right"

            base_model = AutoModelForCausalLM.from_pretrained(
                config.settings.training_settings.orchestrator_model_id,
                device_map="auto",
                torch_dtype=torch.bfloat16
            )
            self.model = PeftModel.from_pretrained(base_model, self.adapter_dir)
            self.model.eval()
            print("[OK] Orchestrator 모델 로드 완료 (bfloat16, PEFT 모델)")
        else:
            # 기존 양자화 로드
            self.model, self.tokenizer = ModelLoader.load_orchestrator_model(
                adapter_dir=self.adapter_dir,
                for_training=False
            )

    def predict(self, query: str) -> str:
        """
        쿼리에 대한 최적 전략 예측

        Args:
            query: 사용자 질문

        Returns:
            예측된 전략 ("DIRECT", "PARALLEL", "SEQUENTIAL")
        """
        system_prompt = (
            "Classify the query into ONE word: DIRECT, PARALLEL, or SEQUENTIAL.\n"
            "DIRECT: Simple factual questions.\n"
            "PARALLEL: Compare/analyze multiple aspects.\n"
            "SEQUENTIAL: Multi-step causal reasoning.\n"
            "Answer with ONLY ONE WORD."
        )

        prompt = (
            f"<start_of_turn>user\n"
            f"{system_prompt}\n\n"
            f"Query: \"{query}\"\n\n"
            f"Answer:<end_of_turn>\n"
            f"<start_of_turn>model\n"
        )

        inputs = self.tokenizer(prompt, return_tensors="pt", padding=False).to(self.model.device)
        input_length = inputs['input_ids'].shape[1]

        # <end_of_turn> 토큰 ID 가져오기
        end_of_turn_id = self.tokenizer.encode("<end_of_turn>", add_special_tokens=False)[0]

        # ===== 방법 1: Constrained Beam Search (우선 시도) =====
        # 허용된 전략의 첫 토큰 ID 가져오기
        valid_first_tokens = set()
        for strategy in ["DIRECT", "PARALLEL", "SEQUENTIAL"]:
            # 다양한 토큰화 시도 (대소문자, 공백 포함)
            for variant in [strategy, strategy.lower(), " " + strategy, " " + strategy.lower()]:
                tokens = self.tokenizer.encode(variant, add_special_tokens=False)
                if tokens:
                    valid_first_tokens.add(tokens[0])

        # Logits processor: 첫 토큰 생성 시 허용된 전략만 선택
        from transformers import LogitsProcessorList, LogitsProcessor

        class StrategyConstraintLogitsProcessor(LogitsProcessor):
            def __init__(self, valid_token_ids, input_length):
                self.valid_token_ids = list(valid_token_ids)
                self.input_length = input_length
                self.first_call = True

            def __call__(self, input_ids, scores):
                # 첫 번째 생성 토큰에만 제약 적용
                if self.first_call and input_ids.shape[1] == self.input_length:
                    mask = torch.full_like(scores, float('-inf'))
                    mask[:, self.valid_token_ids] = 0
                    scores = scores + mask
                    self.first_call = False
                return scores

        logits_processor = LogitsProcessorList([
            StrategyConstraintLogitsProcessor(valid_first_tokens, input_length)
        ])

        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                max_new_tokens=10,  # 전략 이름만 생성
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=[self.tokenizer.eos_token_id, end_of_turn_id],
                logits_processor=logits_processor,  # 제약 조건 적용
                return_dict_in_generate=False
            )

        # 입력 이후 생성된 토큰만 디코딩
        generated_tokens = outputs[0][input_length:]
        response = self.tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

        # [DEBUG] 원본 응답 출력
        print(f"[DEBUG] Input: {input_length} tokens, Output: {len(outputs[0])} tokens")
        print(f"[DEBUG] Generated IDs: {generated_tokens.tolist()}")
        print(f"[DEBUG] Decoded: '{response}'")

        # 첫 번째 단어만 추출 (DIRECT, PARALLEL, SEQUENTIAL 중 하나)
        if response:
            predicted_strategy = response.split()[0].upper()
        else:
            predicted_strategy = "INVALID"

        print(f"[DEBUG] 파싱된 전략: '{predicted_strategy}'")

        # ===== Fuzzy Matching (오타 허용) =====
        # PARTIAL -> PARALLEL, DATE -> DIRECT 등 자동 매핑
        fuzzy_map = {
            "PARTIAL": "PARALLEL",
            "PARALLE": "PARALLEL",
            "PARALEL": "PARALLEL",
            "DATE": "DIRECT",
            "DIREC": "DIRECT",
            "QUESTION": "DIRECT",  # 질문은 보통 DIRECT
            "SEQUENT": "SEQUENTIAL"
        }

        if predicted_strategy in fuzzy_map:
            original = predicted_strategy
            predicted_strategy = fuzzy_map[predicted_strategy]
            print(f"[FIX] 오타 수정: {original} -> {predicted_strategy}")

        # 유효성 검사
        valid_strategies = {"DIRECT", "PARALLEL", "SEQUENTIAL"}
        if predicted_strategy not in valid_strategies:
            print(f"[WARNING] 예측 결과가 유효하지 않음: {predicted_strategy}, 기본값 DIRECT 반환")
            return "DIRECT"

        return predicted_strategy


def train_orchestrator() -> str:
    """
    Orchestrator 모델 훈련 실행 (메인 진입점)
    MLflow 로깅 포함

    Returns:
        저장된 어댑터 경로
    """
    print("=" * 80)
    print("Gemma3 Orchestrator 훈련 시작")
    print("=" * 80)

    # MLflow 로깅 시작
    if MLFLOW_AVAILABLE:
        tracker = get_tracker()
        run = tracker.start_run(
            run_name=f"Orchestrator_Training_{config.settings.training_settings.orchestrator_model_id.split('/')[-1]}",
            tags={
                "model_type": "orchestrator",
                "base_model": config.settings.training_settings.orchestrator_model_id,
                "task": "query_classification"
            }
        )

        # 하이퍼파라미터 로깅
        tracker.log_params({
            "model_id": config.settings.training_settings.orchestrator_model_id,
            "learning_rate": config.settings.training_settings.learning_rate,
            "num_epochs": config.settings.training_settings.num_train_epochs,
            "batch_size": config.settings.training_settings.per_device_train_batch_size,
            "gradient_accumulation_steps": config.settings.training_settings.gradient_accumulation_steps,
            "lora_r": config.settings.training_settings.lora_r,
            "lora_alpha": config.settings.training_settings.lora_alpha,
            "lora_dropout": config.settings.training_settings.lora_dropout,
        })

    try:
        trainer = OrchestratorTrainer()

        # 데이터 준비
        dataset = trainer.prepare_dataset()

        # 모델 설정
        trainer.setup_model()

        # 훈련 실행 (MLflow tracker 전달)
        output_dir = trainer.train(
            dataset,
            mlflow_tracker=tracker if MLFLOW_AVAILABLE else None
        )

        # 학습 완료 메트릭 로깅
        if MLFLOW_AVAILABLE:
            tracker.log_metrics({
                "training_completed": 1.0,
                "dataset_size": len(dataset)
            })
            tracker.log_dict(
                {"output_dir": str(output_dir)},
                "training_info.json"
            )

    except Exception:
        if MLFLOW_AVAILABLE and run:
            tracker.end_run(status="FAILED")
        raise
    else:
        if MLFLOW_AVAILABLE and run:
            tracker.end_run(status="FINISHED")

    print("\n다음 단계:")
    print("  1. 정확도 테스트: python scripts/test_orchestrator_accuracy.py")
    print("  2. 실험 실행: 노트북에서 AdaptiveRAG System 평가")
    print("  3. MLflow UI: http://localhost:5000")
    print("=" * 80)

    return output_dir


def predict_strategy(query: str, adapter_dir: Optional[str] = None) -> str:
    """
    쿼리에 대한 최적 전략 예측 (편의 함수)

    Args:
        query: 사용자 질문
        adapter_dir: LoRA 어댑터 경로

    Returns:
        예측된 전략
    """
    inference = OrchestratorInference(adapter_dir)
    return inference.predict(query)


if __name__ == "__main__":
    # 훈련 실행
    train_orchestrator()
