import yaml
from pathlib import Path
from pydantic import BaseModel
from typing import Any

class DatasetConfig(BaseModel):
    path: str
    split: str
    streaming: bool
    stream_size: int

class ModelSettings(BaseModel):
    embedding_model_id: str
    llm_model_id: str

class QuantizationConfig(BaseModel):
    load_in_4bit: bool
    bnb_4bit_compute_dtype: str

class TextSplitterConfig(BaseModel):
    chunk_size: int
    chunk_overlap: int

class RetrieverConfig(BaseModel):
    search_kwargs: dict[str, Any]

class OrchestratorSettings(BaseModel):
    classifier_model: str
    adapter_output_dir: str

class TrainingSettings(BaseModel):
    orchestrator_model_id: str
    orchestrator_adapter_dir: str
    training_data_path: str
    per_device_train_batch_size: int
    gradient_accumulation_steps: int
    learning_rate: float
    num_train_epochs: int
    logging_steps: int
    lora_r: int
    lora_alpha: int
    lora_dropout: float

class EvaluationSettings(BaseModel):
    judge_model_id: str

class Settings(BaseModel):
    dataset_config: DatasetConfig
    model_settings: ModelSettings
    quantization_config: QuantizationConfig
    text_splitter_config: TextSplitterConfig
    retriever_config: RetrieverConfig
    rag_prompt_template: str
    orchestrator_settings: OrchestratorSettings
    training_settings: TrainingSettings
    evaluation_settings: EvaluationSettings

class AppConfig:
    """
        프로젝트의 모든 설정을 담는 싱글톤(Singleton) 객체.
        동적 경로와 YAML 설정 모두를 포함.
    """
    def __init__(self):
        self.PROJECT_ROOT: Path = Path(__file__).parent.parent
        self.VECTOR_DB_PATH: Path = self.PROJECT_ROOT / "dataset/vector_db"
        self.CORPUS_PATH: Path = self.PROJECT_ROOT / "dataset/raw/nq_corpus.json"
        self.EMBEDDINGS_SAVE_PATH: Path = self.PROJECT_ROOT / "dataset/embeddings/nq_embeddings.pkl"
        self.CONFIG_PATH: Path = self.PROJECT_ROOT / "config.yaml"

        self.settings: Settings = self._load_pydantic_settings()

    def _load_pydantic_settings(self) -> Settings:
        with open(self.CONFIG_PATH, 'r', encoding='utf-8') as f:
            config_data = yaml.safe_load(f)
        return Settings(**config_data)

config = AppConfig()