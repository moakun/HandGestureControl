import os
import warnings

# Quiet MediaPipe/TF native startup noise (must be set before mediapipe
# loads) and protobuf's deprecation warning — cosmetic only, but they look
# like errors in the console.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("GLOG_minloglevel", "2")
warnings.filterwarnings("ignore", message=".*SymbolDatabase.GetPrototype.*")
