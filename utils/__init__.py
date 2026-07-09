import logging
from src.settings import config

def init_log(file_name: str):
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    # 각 파일별로 고유한 로거 이름 생성
    logger_name = f"utils.{file_name.replace('.py', '')}"
    logger_ = logging.getLogger(logger_name)
    
    # 기존 핸들러 제거
    if logger_.handlers:
        logger_.handlers.clear()
    
    logger_.setLevel(logging.INFO)
    
    # 콘솔 핸들러
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter(log_format))
    logger_.addHandler(console_handler)
    
    # 파일 핸들러 (각 파일별 로그 파일 생성)
    log_dir = config.PROJECT_ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    file_handler = logging.FileHandler(
        log_dir / f"{file_name.replace('.py', '')}.log", 
        encoding='utf-8'
    )
    file_handler.setFormatter(logging.Formatter(log_format))
    logger_.addHandler(file_handler)
    
    return logger_