import pickle
from pathlib import Path
import pytest
from cft.utils.model_io import load_model_bytes


class Marker:
    def __init__(self,path):self.path=path
    def __reduce__(self):return (Path.write_text,(self.path,'loaded'))


@pytest.mark.parametrize('extension',['pkl','joblib'])
def test_untrusted_executable_model_is_rejected_before_execution(tmp_path,extension):
    marker=tmp_path/'marker';payload=pickle.dumps(Marker(marker))
    with pytest.raises(ValueError,match='execute code'):load_model_bytes(payload,'model.'+extension)
    assert not marker.exists()
    load_model_bytes(payload,'model.'+extension,trusted=True)
    assert marker.read_text()=='loaded'


def test_string_false_does_not_acknowledge_trust(tmp_path):
    marker=tmp_path/'marker';payload=pickle.dumps(Marker(marker))
    with pytest.raises(ValueError,match='execute code'):load_model_bytes(payload,'model.pkl',trusted='false')
    assert not marker.exists()


def test_uploading_a_different_model_requires_fresh_trust():
    pytest.importorskip('streamlit')
    from cft.demo.external_inputs import remember_upload
    settings={'model_file':'first.joblib','trusted_model':True}
    remember_upload(settings,'model_file','first.joblib');assert settings['trusted_model'] is True
    remember_upload(settings,'model_file','second.joblib');assert settings['trusted_model'] is False
