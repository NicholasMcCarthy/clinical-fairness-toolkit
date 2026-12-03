from cft.reporting.evidence import EvidenceBundle,MetricEstimate,SubgroupAnalysis,map_evidence_to_framework


def test_opaque_model_names_do_not_prove_preprocessing_or_validation():
    b=EvidenceBundle(project_name='Audit',dataset_name='data.csv',model_type='Supplied model')
    items={i.item_id:i for i in map_evidence_to_framework(b,"tripod_ai")}
    assert items['1'].evidence_status=='declared'
    assert items['11'].evidence_status=='declared'
    assert items['12'].evidence_status=='not_assessable'
    assert items['13a'].evidence_status=='not_assessable'
    b.attestations={'preprocessing':'Supplied pipeline','evaluation_design':'External evaluation'}
    items={i.item_id:i for i in map_evidence_to_framework(b,"tripod_ai")}
    assert items['13a'].evidence_status=='declared'
    assert 'evaluation split' not in items['13a'].origin


def test_subgroup_points_do_not_satisfy_confidence_interval_requirement():
    b=EvidenceBundle(task_type='regression',subgroup_analyses=[SubgroupAnalysis('sex','primary',groups={'F':{'n':50,'mae':2}},gaps={'mae_gap':1})],
        overall_performance=[MetricEstimate('mae',2,n=50)],disparity_estimates=[MetricEstimate('mae_gap',1,n=50)])
    items={i.item_id:i for i in map_evidence_to_framework(b,"tripod_ai")}
    assert items['16b'].evidence_status=='partial'
    assert 'subgroup_uncertainty' in items['16b'].evidence_summary
