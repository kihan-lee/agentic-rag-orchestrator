"""
Gemma3-1B Orchestrator 빠른 훈련 스크립트
src.orchestrator.gemma3 모듈을 호출합니다.
"""

import sys
from pathlib import Path

# 프로젝트 루트를 Python path에 추가
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.orchestrator.gemma3 import train_orchestrator


def main():
    """메인 진입점"""
    train_orchestrator()

if __name__ == "__main__":
    main()