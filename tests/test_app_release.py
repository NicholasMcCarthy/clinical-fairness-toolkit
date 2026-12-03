from pathlib import Path
import copy
import json
import pytest
from cft.demo.run_state import analysis_identity


def test_result_identity_tracks_inputs_and_context_not_output(tmp_path):
    path=tmp_path/'data.csv';path.write_text('x,y\n1,2\n')
    cfg={'dataset':{'csv':str(path)},'reporting':{'project':{'name':'First'},'report':{'output_dir':'first'}}}
    original=analysis_identity(cfg);changed=copy.deepcopy(cfg);changed['reporting']['report']['output_dir']='other'
    assert analysis_identity(changed)==original
    changed['reporting']['project']['name']='Second';assert analysis_identity(changed)!=original
    path.write_text('x,y\n1,3\n');assert analysis_identity(cfg)!=original


def test_sparse_config_merge_keeps_active_analysis_and_honours_context_clear(monkeypatch):
    st=pytest.importorskip('streamlit')
    from streamlit.testing.v1 import AppTest
    import yaml
    monkeypatch.setattr(st,'file_uploader',st.file_uploader)
    script='''import streamlit as st
from io import BytesIO
from cft.demo.task_app import render_task_app
original=st.file_uploader
def upload(label,*args,**kwargs):
    if label.startswith('Load an analysis') and kwargs.get('key')=='load_analysis_regression' and st.session_state.get('fixture_document'):
        result=BytesIO(st.session_state['fixture_document']);result.name='context.yaml';return result
    return original(label,*args,**kwargs)
st.file_uploader=upload
render_task_app()
'''
    app=AppTest.from_string(script,default_timeout=60).run()
    next(w for w in app.selectbox if w.label=='Prediction task').select('regression').run()
    next(w for w in app.selectbox if w.label=='Model').select('hgb_regressor').run()
    next(w for w in app.radio if w.label=='Configuration loading').set_value('Merge supplied fields').run()
    key='task_config_regression_diabetes_progression_hgb_regressor';before=copy.deepcopy(app.session_state[key])
    app.session_state['fixture_document']=yaml.safe_dump({'reporting':{'project':None,'attestations':{'ethics_approval':False}},'extensions':{'unexposed':'preserved'}}).encode()
    app.run()
    assert not app.exception and not app.error
    after=app.session_state[key]
    assert after['model']==before['model'] and after['dataset']==before['dataset']
    assert after['reporting']['project']['name'] is None
    assert after['reporting']['attestations']['ethics_approval'] is False
    assert after['extensions']['unexposed']=='preserved'


def test_app_keeps_model_reports_separate_and_invalidates_edited_context():
    pytest.importorskip('streamlit')
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'src/cft/demo/app.py'),default_timeout=60).run()
    next(w for w in app.selectbox if w.label=='Prediction task').select('regression').run()
    next(b for b in app.button if b.label=='Generate standard clinical report').click().run()
    assert not app.exception
    key='ready_task_config_regression_diabetes_progression_ridge'
    first=app.session_state[key]['directory'];original=(Path(first)/'evidence.json').read_bytes()
    next(w for w in app.selectbox if w.label=='Model').select('hgb_regressor').run()
    next(b for b in app.button if b.label=='Generate standard clinical report').click().run()
    assert not app.exception
    second=app.session_state['ready_task_config_regression_diabetes_progression_hgb_regressor']['directory']
    assert first!=second and (Path(first)/'evidence.json').read_bytes()==original
    next(w for w in app.selectbox if w.label=='Model').select('ridge').run()
    assert app.session_state[key]['directory']==first
    next(w for w in app.text_area if w.label=='Report name').set_value('Edited context').run()
    assert key not in app.session_state


@pytest.mark.parametrize('task',['binary','multiclass','regression'])
def test_app_prediction_workflow_uses_shared_report_service(task,monkeypatch):
    st=pytest.importorskip('streamlit')
    from streamlit.testing.v1 import AppTest
    import numpy as np
    import pandas as pd
    # AppTest does not expose file-upload setters; supply only the uploaded bytes.
    frame=pd.DataFrame({'outcome':np.arange(24)%2,'Sex':['F','M']*12})
    if task=='multiclass':
        frame.outcome=np.array(['a','b','c'])[np.arange(24)%3]
        for c in ['a','b','c']:frame['p_'+c]=np.where(frame.outcome==c,.8,.1)
    elif task=='binary':frame['model_prob']=.1+.8*frame.outcome
    else:frame['prediction']=frame.outcome+.1
    content=frame.to_csv(index=False).encode()
    monkeypatch.setattr(st,'file_uploader',st.file_uploader)
    script="""import streamlit as st
from io import BytesIO
from cft.demo.task_app import render_task_app
original=st.file_uploader
def upload(label,*args,**kwargs):
    if label.startswith('Evaluation CSV'):
        result=BytesIO(CONTENT);result.name='predictions.csv';return result
    return original(label,*args,**kwargs)
st.file_uploader=upload
render_task_app()
""".replace('CONTENT',repr(content))
    app=AppTest.from_string(script,default_timeout=60).run()
    next(w for w in app.selectbox if w.label=='Prediction task').select(task).run()
    next(w for w in app.radio if w.label=='Input workflow').set_value('Audit a prediction CSV').run()
    if task=='multiclass':next(w for w in app.multiselect if w.label=='Probability columns in matching class order').set_value(['p_a','p_b','p_c']).run()
    next(w for w in app.button if w.label=='Generate standard clinical report').click().run()
    assert not app.exception and not app.error
    ready=app.session_state[f'ready_task_config_{task}_custom_external_predictions']
    evidence=json.loads((Path(ready['directory'])/'evidence.json').read_text(encoding='utf-8'))
    assert evidence['task_analysis']['audit_input_contract']['mode']=='predictions'
    assert evidence['data_provenance']['n_test']==24


@pytest.mark.parametrize('task',['binary','multiclass','regression','survival'])
@pytest.mark.parametrize('descriptive',[True,False])
def test_app_partial_and_descriptive_workflows(task,descriptive,tmp_path,monkeypatch):
    st=pytest.importorskip('streamlit')
    from streamlit.testing.v1 import AppTest
    from test_partial_reports import fixture
    cfg,frame,path=fixture(tmp_path,task,outcomes=descriptive)
    monkeypatch.setattr(st,'file_uploader',st.file_uploader)
    script="""import streamlit as st
from io import BytesIO
from cft.demo.task_app import render_task_app
original=st.file_uploader
def upload(label,*args,**kwargs):
    if label.startswith('Evaluation CSV'):
        data=BytesIO(CONTENT);data.name='audit.csv';return data
    return original(label,*args,**kwargs)
st.file_uploader=upload
render_task_app()
""".replace('CONTENT',repr(path.read_bytes()))
    app=AppTest.from_string(script,default_timeout=60).run()
    next(w for w in app.selectbox if w.label=='Prediction task').select(task).run()
    next(w for w in app.radio if w.label=='Input workflow').set_value('Dataset-only descriptive audit' if descriptive else 'Audit a prediction CSV').run()
    next(w for w in app.selectbox if w.label=='Primary sensitive attribute').select('Sex').run()
    if descriptive:
        next(w for w in app.selectbox if w.label==('Observed event (0/1)' if task=='survival' else 'Observed outcome')).select('event' if task=='survival' else 'outcome').run()
        if task=='survival':next(w for w in app.selectbox if w.label=='Observed follow-up duration').select('time').run()
    elif task=='binary':next(w for w in app.selectbox if w.label=='Positive-class probability').select('p').run()
    elif task=='regression':next(w for w in app.selectbox if w.label=='Numeric prediction').select('prediction').run()
    elif task=='multiclass':
        next(w for w in app.text_input if w.label.startswith('Class labels in probability')).set_value('A,B,C').run()
        next(w for w in app.multiselect if w.label=='Probability columns in matching class order').set_value(['p0','p1','p2']).run()
    else:
        next(w for w in app.checkbox if w.label=='Specify an evaluation horizon').check().run()
        next(w for w in app.number_input if w.label=='Primary evaluation horizon').set_value(5.).run()
        next(w for w in app.text_area if w.label.startswith('Survival curve columns')).set_value('5:s5').run()
        next(w for w in app.text_input if w.label=='Duration / horizon units').set_value('days').run()
    next(w for w in app.button if w.label=='Generate standard clinical report').click().run()
    assert not app.exception and not app.error
    key=f'ready_task_config_{task}_custom_'+('descriptive' if descriptive else 'external_predictions')
    state=app.session_state[key];assert state['audit_status']==('descriptive' if descriptive else 'partial')
    evidence=json.loads((Path(state['directory'])/'evidence.json').read_text(encoding='utf-8'))
    assert evidence['task_analysis']['coverage']['predicted_rows']==(0 if descriptive else 60)
