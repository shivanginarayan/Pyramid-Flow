"""Reuse the existing split and training protocol with a paper-inspired model."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent / '2d_cnn_classifier'))
import classifier

if __name__ == '__main__':
    classifier.main()
