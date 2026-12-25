"""Train the model once, in a temporary folder, and open the service with it.

The model.bin of the project is not needed and is never changed.
"""

import pytest
from fastapi.testclient import TestClient

import train


@pytest.fixture(scope="session")
def model_folder(tmp_path_factory):
    folder = tmp_path_factory.mktemp("model")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(train, "MODEL_PATH", folder / "model.bin")
        train.main()
    return folder


@pytest.fixture(scope="session")
def client(model_folder):
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(model_folder)  # predict.py loads the model.bin of the current folder
        import predict
    return TestClient(predict.app, raise_server_exceptions=False)
