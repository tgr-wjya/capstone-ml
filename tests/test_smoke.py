def test_core_ml_dependencies_importable() -> None:
    import numpy
    import onnxruntime
    import onnxmltools
    import pandas
    import scipy
    import skl2onnx
    import sklearn
    import xgboost

    assert numpy.__version__
    assert onnxruntime.__version__
    assert onnxmltools.__version__
    assert pandas.__version__
    assert scipy.__version__
    assert skl2onnx.__version__
    assert sklearn.__version__
    assert xgboost.__version__
